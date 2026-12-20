"""Run the fixed-budget policy experiment and the dose and data-quality controls."""

import argparse
import random
import time
from collections import defaultdict

import numpy as np
import torch

from .credit import METHODS, train_rl
from .environment import CANDIDATES
from .files import CFG, WORK, dump, load, records, write_records
from .policy import ActionHead, Batch, Features, SFT, score, step_supervision, supervise
from .verify import verified

ROOT = WORK / 'training'
MIX = ('normal', 'balanced', 'recovery')
QUALITY = ('rule', 'expert', 'verified', 'hard')
DOSE_RL = ('grpo', 'process', 'branch')
MAIN_ARMS = ('base', *MIX, 'sft', *METHODS)


def mix_weights(name):
    base, remainder = divmod(SFT['fixed_rows'], 16)
    if remainder or base % 8:
        raise ValueError('The factorial allocation requires a multiple of 128')
    weights = [1] * 5 + [0] * 6 + [-1] * 5
    sign = {'normal': 1, 'balanced': 0, 'recovery': -1}[name]
    return [base + w * sign * (base // 2) for w in weights]


def mix_index(rows, seed, name):
    rng = random.Random(seed + 201)
    groups = defaultdict(list)
    for i, t in enumerate(rows):
        groups[t['r'], t['hard']].append(i)
    selected = []
    for r, count in enumerate(mix_weights(name)):
        for hard, n in ((False, 3 * count // 4), (True, count // 4)):
            pool = groups[r, hard][:]
            rng.shuffle(pool)
            if len(pool) < n:
                raise ValueError((name, r, hard))
            selected.extend(pool[:n])
    return selected


def quality_index(rows, seed):
    """For each (metric, zone, workflow) use six cases in every condition."""
    rng = random.Random(seed + 391)
    groups = defaultdict(list)
    for i, t in enumerate(rows):
        groups[(t['m'], t['z'], t['r']), t['hard']].append(i)
    ordinary, replaced = [], []
    for key in sorted(set(key for key, _ in groups)):
        normal = rng.sample(groups[key, False], 6)
        difficult = rng.sample(groups[key, True], 3)
        ordinary.extend(normal)
        replaced.extend(normal[:3] + difficult)
    return {'rule': ordinary, 'expert': ordinary, 'verified': ordinary, 'hard': replaced}


def read_labels(rows):
    labels = list(records(WORK / 'labels.jsonl'))
    if [r['id'] for r in labels] != [r['id'] for r in rows]:
        raise ValueError('Teacher data do not match the task order')
    result = {}
    for key in ('rule', 'expert', 'verified'):
        y = np.zeros((len(rows), 16), dtype=np.int64)
        for i, row in enumerate(labels):
            seq = row[key]
            y[i, :len(seq)] = seq
        result[key] = torch.from_numpy(y)
    return result


@torch.no_grad()
def evaluate(model, batch):
    a = model.greedy(batch)
    out = score(batch, a[:, None, :])
    return (dict(n=len(batch), correct=int(out.strict.sum()), sql=int(out.sql.sum()),
                 single=int(out.single.sum()), route=int(out.route.sum())), a, out)


def prediction_rows(rows, a, out, seed, arm):
    for i, row in enumerate(rows):
        k = int(out.active[i, 0].sum())
        seq = a[i, :k].tolist()
        code = 4 * seq[0] + seq[1]
        yield dict(id=row['id'], seed=seed, arm=arm, split=row['split'], db_seed=row['seed'],
                   m=row['m'], z=row['z'], fault=row['r'], question=row['q'], actions=seq,
                   sql=CANDIDATES[code], values=row['values'][code], gold=row['gold'],
                   ok=bool(out.strict[i, 0]), sql_ok=bool(out.sql[i, 0]),
                   single_ok=bool(out.single[i, 0]), route=bool(out.route[i, 0]),
                   length=k, target_length=len(row['target']), bucket=row['bucket'])


def output_path(seed, arm, split):
    subdir = 'predictions' if split == 'test' else 'stress_predictions'
    return WORK / subdir / str(seed) / (arm + '.jsonl')


class Experiment:
    def __init__(self, features):
        self.features = features
        self.rows = {s: list(verified(s)) for s in [*CFG['blocks'], 'stress']}
        self.data = {s: Batch.pack(rows) for s, rows in self.rows.items()}
        self.labels = read_labels(self.rows['pre'])
        self.seed = None

    def begin(self, seed):
        self.seed = seed
        self.folder = ROOT / str(seed)
        self.folder.mkdir(exist_ok=True, parents=True)
        self.model = ActionHead(self.features, seed)
        self.model.save(self.path('base'))

    def path(self, arm):
        return self.folder / f'{arm}.pt'

    def commit(self, arm, stats):
        self.model.save(self.path(arm))
        logs = stats.pop('logs')
        np.save(self.folder / f'{arm}_loss_and_grad.npy', np.array(logs))
        dump(self.folder / f'{arm}_train.json', stats)
        return stats

    def sft(self, arm, indices, *, budget=None, source='verified'):
        self.model.restore(self.path('base'))
        idx = torch.tensor(indices, dtype=torch.long)
        stats = supervise(self.model, self.data['pre'].subset(idx), self.seed, budget=budget,
                          labels=self.labels[source][idx])
        dump(self.folder / f'{arm}_cases.json', [self.rows['pre'][i]['id'] for i in indices])
        return self.commit(arm, dict(stats, source=source, rows=len(indices)))

    def online(self, arm, method, start):
        self.model.restore(self.path(start))
        if method == 'steps':
            stats = step_supervision(self.model, self.data['online'], self.seed)
        else:
            trace_path = self.folder / f'{arm}_traces.npz'
            stats = train_rl(self.model, self.data['online'], self.seed, method, trace_path)
        return self.commit(arm, dict(stats, method=method, start=start))

    def test(self, arms, result, name):
        # Evaluate on the held-out tasks only after the family is locked.
        dump(self.folder / f'{name}_locked.json', result, pretty=True)
        for split in ('test', 'stress'):
            scores = {}
            for arm in arms:
                self.model.restore(self.path(arm))
                scores[arm], a, out = evaluate(self.model, self.data[split])
                write_records(output_path(self.seed, arm, split),
                              prediction_rows(self.rows[split], a, out, self.seed, arm))
            result[split] = scores
        dump(self.folder / f'{name}.json', result, pretty=True)
        print(self.seed, name, {k: v['correct'] for k, v in result['test'].items()}, flush=True)

    def fixed(self):
        indices = {m: mix_index(self.rows['pre'], self.seed, m) for m in MIX}
        cap = min(int(self.data['pre'].valid[idx].sum()) for idx in indices.values())
        budget = cap // SFT['batch'] * SFT['batch']
        train, dev = {}, {}
        for name, idx in indices.items():
            train[name] = self.sft(name, idx, budget=budget)
            dev[name] = evaluate(self.model, self.data['dev'])[0]
        chosen = max(MIX, key=lambda n: dev[n]['correct'])
        self.model.restore(self.path(chosen))
        self.model.save(self.path('sft'))
        for method in METHODS:
            train[method] = self.online(method, method, 'sft')
            dev[method] = evaluate(self.model, self.data['dev'])[0]
        self.test(MAIN_ARMS, dict(chosen=chosen, dev=dev, train=train), 'fixed')

    def dose(self, n):
        order = list(range(len(self.data['pre'])))
        random.Random(self.seed + 115).shuffle(order)
        prefix = f'dose_{n}'
        start = f'{prefix}_sft'
        train = {}
        if n:
            train[start] = self.sft(start, order[:n])
        else:
            self.model.restore(self.path('base'))
            self.model.save(self.path(start))
        arms = [start]
        for method in (*DOSE_RL, 'steps'):
            arm = f'{prefix}_{method}'
            train[arm] = self.online(arm, method, start)
            arms.append(arm)
        self.test(arms, dict(n=n, train=train), prefix)

    def quality(self):
        train = {}
        for key, idx in quality_index(self.rows['pre'], self.seed).items():
            arm = f'quality_{key}'
            src = 'verified' if key == 'hard' else key
            train[arm] = self.sft(arm, idx, source=src)
            train[arm + '_branch'] = self.online(arm + '_branch', 'branch', arm)
        self.test(list(train), dict(train=train), 'quality')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seeds', type=int, nargs='+', default=CFG['seeds'])
    ap.add_argument('--threads', default=2, type=int)
    ap.add_argument('--families', nargs='+', choices=['fixed', 'dose', 'quality'],
                    default=['fixed', 'quality', 'dose'])
    ap.add_argument('--resume', action='store_true', help='Skip families with finished metrics')
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    features = Features.from_cache()
    run = Experiment(features)
    start = time.monotonic()
    for family in args.families:
        for seed in args.seeds:
            run.begin(seed)
            names = ([f'dose_{n}' for n in CFG['doses']] if family == 'dose' else [family])
            for name in names:
                if args.resume and (run.folder / f'{name}.json').is_file():
                    continue
                print('train', seed, name, round(time.monotonic() - start, 2), flush=True)
                if family == 'dose':
                    run.dose(int(name.split('_')[-1]))
                else:
                    getattr(run, family)()
    print('CPU seconds', round(time.monotonic() - start, 2), flush=True)


if __name__ == '__main__':
    main()
