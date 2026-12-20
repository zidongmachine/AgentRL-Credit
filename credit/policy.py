"""CPU training primitives for a low-rank update to an eight-action projection."""

import hashlib
from dataclasses import dataclass, fields

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .files import CFG, MAIN, load

WIDTH = 16
POS = torch.arange(WIDTH)
ALLOWED = torch.arange(8)[None, :] < torch.tensor([8, 4] + [8] * (WIDTH - 2))[:, None]
SFT, RL, POLICY = (CFG[k] for k in ('sft', 'rl', 'policy'))


@dataclass
class Features:
    x: torch.Tensor
    base: torch.Tensor

    @classmethod
    def from_cache(cls):
        meta = load(MAIN / 'cache.json')
        sha = hashlib.sha256((MAIN / 'prompts.json').read_bytes()).hexdigest()
        if meta['mode'] != 'states' or sha != meta['prompt_sha256'] or meta['letters'] != 'ABCDEFGH':
            raise ValueError('Mismatched frozen feature cache')
        for name in ('states.npy', 'head.npy'):
            with (MAIN / name).open('rb') as source:
                if hashlib.file_digest(source, 'sha256').hexdigest() != meta['outputs'][name]:
                    raise ValueError(f'Checksum mismatch for {name}')
        x = torch.from_numpy(np.load(MAIN / 'states.npy'))
        w = torch.from_numpy(np.load(MAIN / 'head.npy'))
        if x.shape != (meta['n'], 2560) or w.shape != (8, x.size(1)):
            raise ValueError('Expected Qwen3-4B final states and eight output rows')
        return cls(x, x @ w.T)


class ActionHead(nn.Module):
    """Frozen h and hW^T are shared by all treatments. Only A and B train."""
    def __init__(self, features, seed, rank=POLICY['rank']):
        super().__init__()
        self.feats = features
        self.A = nn.Parameter(torch.empty(features.x.size(1), rank))
        self.B = nn.Parameter(torch.zeros(rank, 8))
        nn.init.normal_(self.A, std=.005, generator=torch.Generator().manual_seed(seed))

    def forward(self, ids):
        return self.feats.base[ids] + self.feats.x[ids] @ self.A @ self.B

    def logits(self, ids, tau=1.0):
        return (self(ids) / tau).masked_fill(~ALLOWED, -1e8)

    @torch.no_grad()
    def greedy(self, data):
        # Bound the peak temporary allocation during full-test evaluation.
        return torch.cat([self.logits(block).argmax(-1) for block in data.ids.split(96)])

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def restore(self, path):
        self.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))


@dataclass
class Batch:
    ids: torch.Tensor
    target: torch.Tensor
    valid: torch.Tensor
    wins: torch.Tensor
    first: torch.Tensor

    @classmethod
    def pack(cls, rows):
        n = len(rows)
        ids = np.zeros((n, WIDTH), dtype=np.int64)
        target = np.zeros_like(ids)
        valid = np.zeros_like(ids, dtype=bool)
        wins = np.zeros((n, 32), dtype=bool)
        first = np.zeros_like(wins)
        for i, row in enumerate(rows):
            size = len(row['ids'])
            ids[i, :size] = row['ids']
            target[i, :size] = row['target']
            valid[i, :size] = True
            wins[i, row['wins']] = True
            first[i, row['first']] = True
        return cls(*(torch.from_numpy(x) for x in (ids, target, valid, wins, first)))

    def subset(self, index):
        return Batch(*(getattr(self, f.name)[index] for f in fields(self)))

    def __len__(self):
        return self.ids.size(0)


@dataclass
class Outcome:
    strict: torch.Tensor
    sql: torch.Tensor
    single: torch.Tensor
    route: torch.Tensor
    match: torch.Tensor
    active: torch.Tensor


def score(data, actions):
    """Score (batch, trajectories, time). Tool errors end an episode immediately."""
    match = actions == data.target[:, None]
    code = 4 * actions[:, :, 0] + actions[:, :, 1]
    sql, single = data.wins.gather(1, code), data.first.gather(1, code)
    valid = data.valid[:, None]
    active = valid.expand_as(match).clone()
    active[:, :, 3:] &= match[:, :, 2:-1].long().cumprod(-1).bool()
    route = (match | ~valid)[:, :, 2:].all(-1)
    return Outcome(sql & route, sql, single, route, match, active)


def update(model, opt, loss):
    opt.zero_grad(set_to_none=True)
    loss.backward()
    grad = nn.utils.clip_grad_norm_(model.parameters(), POLICY['clip_norm'], error_if_nonfinite=True)
    opt.step()
    return float(loss.detach()), float(grad)


def optimizer(model, lr):
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=POLICY['weight_decay'])


def supervise(model, data, seed, *, budget=None, labels=None):
    """An epoch draws exactly 'budget' distinct valid action positions."""
    targets = data.target if labels is None else labels
    indices, positions = data.valid.nonzero(as_tuple=True)
    ids = data.ids[indices, positions]
    y = targets[indices, positions]
    budget = len(ids) if budget is None else budget
    if budget > len(ids):
        raise ValueError('Insufficient valid actions')
    rng = torch.Generator().manual_seed(seed)
    opt = optimizer(model, SFT['lr'])
    logs = []
    for _ in range(SFT['epochs']):
        order = torch.randperm(len(ids), generator=rng)[:budget]
        for b in order.split(SFT['batch']):
            logits = model(ids[b]) / SFT['temperature']
            loss = F.cross_entropy(logits.masked_fill(~ALLOWED[positions[b]], -1e8), y[b])
            logs.append(update(model, opt, loss))
    return dict(updates=len(logs), actions=budget * SFT['epochs'], available=len(ids),
                logs=logs)


def step_supervision(model, data, seed):
    """Additional oracle-label control matching the RL question/update count."""
    rng = torch.Generator().manual_seed(seed + 30)
    order = torch.randperm(len(data), generator=rng)
    opt = optimizer(model, RL['lr'])
    logs = []
    for b in order.split(RL['groups']):
        sub = data.subset(b)
        for _ in range(RL['epochs']):
            logits = model.logits(sub.ids, SFT['temperature'])
            loss = F.cross_entropy(logits[sub.valid], sub.target[sub.valid])
            logs.append(update(model, opt, loss))
    return dict(updates=len(logs), labels=int(data.valid.sum()), logs=logs)
