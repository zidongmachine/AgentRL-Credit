"""Aggregate five seeds with paired item resampling and publish compact data."""

import csv
import os
from collections import Counter

os.environ['OPENBLAS_NUM_THREADS'] = '2'

import numpy as np

from .files import CFG, MAIN, RESULT, WORK, dump, load, records, write_records
from .train import DOSE_RL, MAIN_ARMS, MIX, QUALITY, ROOT, mix_weights, output_path
from .verify import TABLE

SEEDS = CFG['seeds']
DOSES = CFG['doses']
SPLITS = ['test', 'stress']
DOSE_ARMS = [f'dose_{n}_{m}' for n in DOSES for m in ('sft', *DOSE_RL, 'steps')]
QUALITY_ARMS = [f'quality_{q}{tag}' for q in QUALITY for tag in ('', '_branch')]
ARMS = [*MAIN_ARMS, *DOSE_ARMS, *QUALITY_ARMS]
PUBLISH_ARMS = ('sft', 'grpo', 'process', 'branch', 'dynamic')
BITS = {'ok': 0, 'sql_ok': 1, 'single_ok': 2, 'route': 3}


def csv_file(name, rows):
    data = list(rows)
    if not data:
        raise ValueError(name)
    with (RESULT / name).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def pct(x):
    return round(100 * float(x), 4)


def aggregate(seed, arm, split, masks, lengths, ids):
    expected = load(ROOT / str(seed) / (
        'quality.json' if arm.startswith('quality_') else
        '_'.join(arm.split('_')[:2]) + '.json' if arm.startswith('dose_') else 'fixed.json'
    ))[split][arm]
    for j, (item, key) in enumerate(zip(records(output_path(seed, arm, split)), ids, strict=True)):
        assert (item['seed'], item['arm'], item['split'], item['id']) == (seed, arm, split, key)
        assert item['ok'] == (item['route'] and item['sql_ok'])
        assert not item['sql_ok'] or item['single_ok']
        masks[j] = sum(int(item[k]) << b for k, b in BITS.items())
        lengths[j] = item['length']
    counts = {name: int(((masks >> bit) & 1).sum()) for name, bit in BITS.items()}
    assert (counts['ok'], counts['sql_ok'], counts['single_ok'], counts['route']) == (
        expected['correct'], expected['sql'], expected['single'], expected['route'])
    return dict(split=split, seed=seed, arm=arm, n=len(masks), **counts)


def load_matrix():
    tests = list(records(MAIN / 'test.jsonl'))
    ids = [x['id'] for x in tests]
    lengths = np.array([len(x['target']) for x in tests], dtype=np.uint8)
    shape = (len(SPLITS), len(SEEDS), len(ARMS), len(ids))
    mask = np.empty(shape, dtype=np.uint8)
    active = np.empty_like(mask)
    scores = []
    for i, split in enumerate(SPLITS):
        for j, seed in enumerate(SEEDS):
            for k, arm in enumerate(ARMS):
                scores.append(aggregate(seed, arm, split, mask[i, j, k], active[i, j, k], ids))
    csv_file('seed_scores.csv', scores)
    np.savez_compressed(RESULT / 'items.npz', ids=ids, target_length=lengths, status=mask, active=active,
                        seeds=SEEDS, arms=ARMS, splits=SPLITS)
    write_records(RESULT / 'test_predictions.jsonl.gz',
                  (row for seed in SEEDS for arm in PUBLISH_ARMS for row in records(output_path(seed, arm, 'test'))))
    return mask, active, lengths


def summarize(mask, active, lengths):
    tables = []
    buckets = {'all': np.ones_like(lengths, dtype=bool), 'short': lengths <= 5,
               'medium': (lengths >= 6) & (lengths <= 9), 'long': lengths >= 10}
    for i, split in enumerate(SPLITS):
        for k, arm in enumerate(ARMS):
            for bucket, pick in buckets.items():
                subset = mask[i, :, k][:, pick]
                strict = (subset & 1).mean(1)
                sql = ((subset >> 1) & 1).mean()
                single = ((subset >> 2) & 1).mean()
                route = ((subset >> 3) & 1).mean()
                tables.append(dict(split=split, arm=arm, bucket=bucket, n=int(pick.sum()),
                                   strict=pct(strict.mean()), sd=pct(strict.std(ddof=1)),
                                   sql=pct(sql), single=pct(single), single_only=pct(single - sql),
                                   route=pct(route), mean_length=round(float(active[i, :, k][:, pick].mean()), 4)))
    csv_file('summary.csv', [x for x in tables if x['bucket'] == 'all' and x['arm'] in MAIN_ARMS])
    csv_file('lengths.csv', [x for x in tables if x['bucket'] != 'all'])
    csv_file('quality.csv', [x for x in tables if x['bucket'] == 'all' and x['arm'] in QUALITY_ARMS])
    csv_file('dose.csv', [x for x in tables if x['bucket'] == 'all' and x['arm'] in DOSE_ARMS])


def comparison_pairs():
    yield from [('sft', 'base'), ('grpo', 'sft'), ('process', 'grpo'), ('shared', 'process'),
                ('branch', 'sft'), ('branch', 'process'), ('branch', 'shared'), ('dynamic', 'branch')]
    for n in DOSES:
        for method in (*DOSE_RL, 'steps'):
            yield f'dose_{n}_{method}', f'dose_{n}_sft'
    for suffix in ('', '_branch'):
        for before, after in zip(QUALITY, QUALITY[1:]):
            yield f'quality_{after}{suffix}', f'quality_{before}{suffix}'


def paired_stats(mask):
    """Keep all five seed outcomes together when sampling a test item."""
    correct = (mask & 1).mean(axis=1)
    comparisons = []
    for i, split in enumerate(SPLITS):
        for after, before in comparison_pairs():
            delta = correct[i, ARMS.index(after)] - correct[i, ARMS.index(before)]
            comparisons.append((after, before, split, delta))
    for arm in MAIN_ARMS:
        k = ARMS.index(arm)
        comparisons.append((arm, arm, 'stress-test', correct[1, k] - correct[0, k]))
    deltas = np.array([d[-1] for d in comparisons])
    n = deltas.shape[1]
    opts = CFG['bootstrap']
    # Multinomial counts equal a bootstrap sample of n test items.
    rng = np.random.default_rng(opts['seed'])
    batch = rng.multinomial(n, np.full(n, 1 / n), size=opts['draws']).astype('float32')
    distribution = (batch @ deltas.T.astype('float32')) / n
    lo, hi = np.percentile(distribution, [2.5, 97.5], axis=0)
    return [dict(split=split, after=a, before=b, delta_pp=pct(d.mean()), lo=pct(lo[j]), hi=pct(hi[j]),
                 improved=int((d > 0).sum()), worsened=int((d < 0).sum()), tied=int((d == 0).sum()))
            for j, (a, b, split, d) in enumerate(comparisons)]


def sampling():
    totals, counts, fixed, chosen, dose_stats = Counter(), Counter(), [], {}, []
    for seed in SEEDS:
        folder = ROOT / str(seed)
        for family in ['fixed', 'quality', *(f'dose_{n}' for n in DOSES)]:
            meta = load(folder / f'{family}.json')
            if family == 'fixed':
                chosen[str(seed)] = dict(selected=meta['chosen'], dev=meta['dev'])
            for arm, stats in meta['train'].items():
                if 'retained' not in stats:
                    if 'actions' in stats:
                        dose_stats.append(dict(seed=seed, family=family, arm=arm, rows=stats['rows'],
                                               source=stats['source'], actions=stats['actions'], updates=stats['updates']))
                    continue
                counts[family] += 1
                for key in ('groups', 'retained', 'extras', 'active', 'extra_active', 'updates'):
                    totals[key] += stats.get(key, 0)
                if family == 'fixed':
                    fixed.append(dict(seed=seed, arm=arm,
                                      **{k: stats.get(k, 0) for k in (
                                          'groups', 'retained', 'extras', 'active', 'extra_active', 'mixed',
                                          'informative', 'wins', 'contrasts', 'updates')}))
    totals['sampled'] = totals['retained'] + totals['extras']
    totals['executed_actions'] = totals['active'] + totals['extra_active']
    csv_file('sampling.csv', fixed)
    csv_file('sft_budgets.csv', dose_stats)
    return dict(totals=totals, runs=counts, selected=chosen)


def group_example():
    online = list(records(MAIN / 'online.jsonl'))
    seed = SEEDS[0]
    with np.load(ROOT / str(seed) / 'branch_traces.npz') as trace:
        for j, idx in enumerate(trace['index']):
            t = online[int(idx)]
            if not 0 < trace['strict'][j].sum() < 8:
                continue
            pivot = int(trace['pivot'][j])
            if pivot < 2 or pivot >= len(t['target']) - 1:
                continue
            actions = trace['actions'][j]
            winners = trace['strict'][j]
            pair = next((i for i in range(0, 8, 2)
                         if winners[i] != winners[i + 1] and actions[i, pivot] != actions[i + 1, pivot]
                         and min(actions[i, pivot], actions[i + 1, pivot]) >= 0), None)
            if pair is None:
                continue
            return dict(seed=seed, method='branch', id=t['id'], question=t['q'], events=t['events'],
                        target=t['target'], pivot=pivot, pair=[pair, pair + 1], actions=actions.tolist(),
                        strict=winners.tolist(), reward=trace['reward'][j].tolist(),
                        advantage=trace['advantage'][j, :, pivot].tolist())
    raise ValueError('No branching example found')


def main():
    RESULT.mkdir(parents=True, exist_ok=True)
    mask, active, lengths = load_matrix()
    summarize(mask, active, lengths)
    csv_file('paired.csv', paired_stats(mask))
    meta = sampling()
    meta['data'] = load(MAIN / 'manifest.json')
    meta['cache'] = load(MAIN / 'cache.json')
    meta['sqlite'] = {s: load(TABLE / f'{s}.json') for s in CFG['blocks']}
    meta['mix'] = {m: mix_weights(m) for m in MIX}
    meta['bits'] = BITS
    meta['originals'] = 16
    meta['trainable'] = (2560 + 8) * CFG['policy']['rank']
    dump(RESULT / 'protocol.json', meta, pretty=True)
    dump(RESULT / 'group.json', group_example(), pretty=True)
    print(meta['totals'])


if __name__ == '__main__':
    main()

