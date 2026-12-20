"""Online rollouts, shared-prefix pair advantages and adaptive resampling."""
from collections import Counter

import numpy as np
import torch

from .policy import POS, RL, optimizer, score, update

METHODS = ('grpo', 'process', 'shared', 'branch', 'dynamic')


def normalize(values):
    std, mean = torch.std_mean(values, dim=-1, keepdim=True, unbiased=False)
    return (values - mean) / std.clamp_min(1e-6)


def sample(logits, pivots, paired, rng):
    # Responses depend on the current tool state only. The sole nonterminal
    # tool action is unique, so all reachable states are known in advance.
    draws = torch.multinomial(logits.softmax(-1).flatten(0, 1), RL['samples'],
                              replacement=True, generator=rng)
    a = draws.view(len(logits), logits.size(1), -1).transpose(1, 2).contiguous()
    if paired:
        shared = POS[None, None] < pivots[:, None, None]
        a[:, 1::2] = torch.where(shared, a[:, ::2], a[:, 1::2])
    return a


def returns(out, data, method):
    reward = out.strict.float()
    if method != 'grpo':
        progress = (out.match & out.active).sum(-1) / data.valid.sum(-1)[:, None]
        errors = (~out.match & out.active).sum(-1)
        reward = reward + RL['progress'] * progress + RL['sql'] * out.sql - RL['penalty'] * errors
    return reward


def advantages(reward, actions, pivots, active, method):
    adv = normalize(reward)[:, :, None].expand_as(actions).clone()
    contrasts = 0
    if method in ('branch', 'dynamic'):
        paired = normalize(reward.view(len(reward), -1, 2)).flatten(1)
        pivot = POS[None, None] == pivots[:, None, None]
        distinct = (actions[:, ::2] != actions[:, 1::2]).repeat_interleave(2, dim=1)
        signal = paired[:, :, None] * pivot * active * distinct
        adv += RL['paired'] * signal
        contrasts = int(signal.ne(0).sum()) // 2
    return adv * active, contrasts


def logp(logits, actions):
    return logits.log_softmax(-1).gather(-1, actions.transpose(1, 2)).transpose(1, 2)


def train_rl(model, data, seed, method, trace_path):
    if method not in METHODS:
        raise ValueError(method)
    rng = torch.Generator().manual_seed(seed + 30)
    retry_rng = torch.Generator().manual_seed(seed + 180)
    order = torch.randperm(len(data), generator=rng)
    shared = method in ('shared', 'branch', 'dynamic')
    opt = optimizer(model, RL['lr'])
    stats, logs, trace = Counter(), [], []
    for b in order.split(RL['groups']):
        sub = data.subset(b)
        with torch.no_grad():
            piv = (torch.rand(len(b), generator=rng) * sub.valid.sum(-1)).long()
            tau = torch.full((len(b), 1, 1), RL['temperature'])
            logits = model.logits(sub.ids, tau)
            a = sample(logits, piv, shared, rng)
            out = score(sub, a)
            original_actions = a.masked_fill(~out.active, -1).to(torch.int8)
            original_hits = out.strict
            first_reward = returns(out, sub, method)
            retry = torch.zeros(len(b), dtype=torch.bool)
            if method == 'dynamic':
                retry = out.strict.all(1) | ~out.strict.any(1)
                if retry.any():
                    stats['extras'] += int(retry.sum()) * RL['samples']
                    stats['extra_active'] += int(out.active[retry].sum())
                    tau[retry] = RL['resample_temperature']
                    # Same policy, only a temperature change on groups being redrawn.
                    logits[retry] = model.logits(sub.ids[retry], tau[retry])
                    a[retry] = sample(logits[retry], piv[retry], shared, retry_rng)
                    out = score(sub, a)
            old = logp(logits, a)
            reward = returns(out, sub, method)
            adv, contrasts = advantages(reward, a, piv, out.active, method)
            stats.update(groups=len(b), retained=reward.numel(), wins=int(out.strict.sum()),
                         active=int(out.active.sum()), contrasts=contrasts,
                         mixed=int((out.strict.any(1) & ~out.strict.all(1)).sum()),
                         informative=int((reward.max(1).values > reward.min(1).values).sum()))
            values = dict(index=b, actions=a.masked_fill(~out.active, -1).to(torch.int8), strict=out.strict,
                          reward=reward, pivot=piv, temperature=tau.flatten(), advantage=adv,
                          old_logp=old.masked_fill(~out.active, 0))
            if method == 'dynamic':
                values.update(original=original_actions, initial_strict=original_hits,
                              initial_reward=first_reward, retry=retry)
            trace.append({k: v.numpy() for k, v in values.items()})
        for _ in range(RL['epochs']):
            lp = logp(model.logits(sub.ids, tau), a)
            ratio = (lp - old).exp()
            clipped = ratio.clamp(1 - RL['clip'], 1 + RL['clip'])
            loss = -torch.minimum(ratio * adv, clipped * adv).sum() / out.active.sum()
            logs.append(update(model, opt, loss))
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(trace_path, **{k: np.concatenate([d[k] for d in trace]) for k in trace[0]})
    return {**stats, 'updates': len(logs), 'logs': logs}
