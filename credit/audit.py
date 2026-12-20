"""Verify saved actions by replaying SQLite or re-scoring the full rollout archive."""
import argparse

from .environment import hit, hits, query, replay
from .files import CFG, RESULT, WORK, load, records
from .tasks import task_stream


def replay_predictions(limit=64):
    tasks = {t['id']: t for t in task_stream() if t['split'] == 'test'}
    n = 0
    expected_rows = len(tasks) * len(CFG['seeds']) * 5
    # Sample evenly across seeds and treatments for a quick default check.
    stride = max(1, expected_rows // limit) if limit else 1
    keys = set()
    executed = set()
    for i, row in enumerate(records(RESULT / 'test_predictions.jsonl.gz')):
        t = tasks[row['id']]
        key = row['seed'], row['arm'], t['id']
        assert key not in keys
        keys.add(key)
        assert (row['db_seed'], row['question']) == (t['seed'], t['q'])
        assert row['sql'] == query(row['actions'][0], row['actions'][1] + 1)
        assert row['single_ok'] == hit(row['values'][0], row['gold'][0])
        assert row['sql_ok'] == hits(row['values'], row['gold'])
        assert row['route'] == (row['actions'][2:] == t['target'][2:])
        assert row['ok'] == (row['sql_ok'] and row['route'])
        if i % stride == 0 and (not limit or n < limit):
            predicted = replay(t, row['actions'])
            for name, value in predicted.items():
                if row[name] != value:
                    raise AssertionError((key, name, row[name], value))
            n += 1
            executed.add((row['seed'], row['arm']))
    assert len(keys) == expected_rows
    print('checked', len(keys), 'predictions;', n, 'three-database replays;',
          len(executed), 'seed-treatment combinations')


def trace_check(seed, training, batch):
    import numpy as np
    import torch
    from .credit import advantages, returns
    from .policy import RL, POS, score

    summary = dict(retained=0, extras=0, active=0, extra_active=0)
    for arm, meta in training.items():
        if 'retained' not in meta:
            continue
        path = WORK / 'training' / str(seed) / (arm + '_traces.npz')
        with np.load(path, allow_pickle=False) as data:
            tensors = {name: torch.from_numpy(data[name]) for name in data.files}
        index = tensors['index']
        assert torch.equal(index.sort().values, torch.arange(len(batch)))
        sub = batch.subset(index)
        packed = tensors['actions']
        # The original padded draws are unavailable. Future actions after a
        # failure cannot change the score, so any valid filler is sufficient.
        actions = packed.long().clamp_min(0)
        outcome = score(sub, actions)
        method = meta['method']
        assert torch.equal(outcome.active, packed.ne(-1))
        assert torch.equal(outcome.strict, tensors['strict'])
        reward = returns(outcome, sub, method)
        assert torch.allclose(reward, tensors['reward'])
        pivots = tensors['pivot']
        if method in ('shared', 'branch', 'dynamic'):
            equal = packed[:, ::2] == packed[:, 1::2]
            assert (equal | (POS >= pivots[:, None])[:, None]).all()
        adv, contrasts = advantages(reward, actions, pivots, outcome.active, method)
        assert torch.allclose(adv, tensors['advantage'], atol=1e-5)
        assert contrasts == meta['contrasts']
        assert int(outcome.strict.sum()) == meta['wins']
        assert int(outcome.active.sum()) == meta['active']
        assert reward.numel() == meta['retained']
        assert int(torch.any(outcome.strict, 1).logical_and(~torch.all(outcome.strict, 1)).sum()) == meta['mixed']
        assert int((reward.max(1).values > reward.min(1).values).sum()) == meta['informative']
        if method == 'dynamic':
            first = score(sub, tensors['original'].long().clamp_min(0))
            retry = first.strict.all(1) | ~first.strict.any(1)
            assert torch.equal(retry, tensors['retry'])
            assert torch.equal(first.strict, tensors['initial_strict'])
            assert torch.allclose(returns(first, sub, method), tensors['initial_reward'])
            assert int(retry.sum()) * RL['samples'] == meta['extras']
            assert int(first.active[retry].sum()) == meta['extra_active']
            assert torch.equal(packed[~retry], tensors['original'][~retry])
            assert (tensors['temperature'][retry] == RL['resample_temperature']).all()
        for key in summary:
            summary[key] += meta.get(key, 0)
    return summary


def all_traces():
    from collections import Counter
    import torch
    from .policy import Batch
    from .verify import verified

    torch.set_num_threads(2)
    batch = Batch.pack(list(verified('online')))
    totals = Counter()
    for seed in CFG['seeds']:
        for name in ('fixed', 'quality', *(f'dose_{n}' for n in CFG['doses'])):
            meta = load(WORK / 'training' / str(seed) / f'{name}.json')
            totals.update(trace_check(seed, meta['train'], batch))
        print(seed, dict(totals), flush=True)
    return totals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--limit', type=int, default=64, help='0 replays every published action sequence')
    parser.add_argument('--traces', action='store_true', help='Verify local training traces')
    opts = parser.parse_args()
    if opts.traces:
        all_traces()
    else:
        replay_predictions(opts.limit)
