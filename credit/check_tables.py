"""Audit all released summary tables against the portable per-item arrays."""
import csv

import numpy as np

from .files import CFG, RESULT, load


def rows(name):
    with (RESULT / name).open(encoding='utf-8', newline='') as stream:
        yield from csv.DictReader(stream)


def close(row, key, computed):
    if abs(float(row[key]) - computed) > .000051:
        raise AssertionError((row, key, computed))


def main():
    with np.load(RESULT / 'items.npz', allow_pickle=False) as archive:
        status = archive['status']
        active = archive['active']
        lengths = archive['target_length']
        seeds = archive['seeds'].tolist()
        arms = archive['arms'].tolist()
        splits = archive['splits'].tolist()
        ids = archive['ids'].tolist()
    assert seeds == CFG['seeds']
    assert status.shape == (len(splits), len(seeds), len(arms), len(ids))
    assert len(ids) == len(set(ids)) == 1536
    assert np.all((3 <= active) & (active <= lengths))
    strict = (status & 1).astype(bool)
    sql = (status & 2).astype(bool)
    single = (status & 4).astype(bool)
    route = (status & 8).astype(bool)
    assert np.all(strict == (sql & route))
    assert np.all(~sql | single)
    assert np.all(~route | (active == lengths))
    metrics = (strict, sql, single, route)
    seen = set()
    for row in rows('seed_scores.csv'):
        idx = splits.index(row['split']), seeds.index(int(row['seed'])), arms.index(row['arm'])
        assert idx not in seen
        seen.add(idx)
        assert int(row['n']) == len(ids)
        for name, array in zip(('ok', 'sql_ok', 'single_ok', 'route'), metrics, strict=True):
            assert int(row[name]) == int(array[idx].sum())
    assert len(seen) == np.prod(status.shape[:3])
    buckets = {'all': np.ones_like(lengths, dtype=bool), 'short': lengths <= 5,
               'medium': (lengths >= 6) & (lengths <= 9), 'long': lengths >= 10}
    tables = set()
    for path in ['summary.csv', 'dose.csv', 'quality.csv', 'lengths.csv']:
        for row in rows(path):
            i, j = splits.index(row['split']), arms.index(row['arm'])
            subset = buckets[row['bucket']]
            key = i, j, row['bucket']
            assert key not in tables
            tables.add(key)
            assert int(row['n']) == subset.sum()
            for name, array in zip(('strict', 'sql', 'single', 'route'), metrics, strict=True):
                close(row, name, 100 * array[i, :, j][:, subset].mean())
            close(row, 'sd', 100 * strict[i, :, j][:, subset].mean(1).std(ddof=1))
            close(row, 'single_only', 100 * (single[i, :, j] & ~sql[i, :, j])[:, subset].mean())
            close(row, 'mean_length', active[i, :, j][:, subset].mean())
    assert len(tables) == len(splits) * len(arms) * len(buckets)
    comparisons = 0
    for row in rows('paired.csv'):
        a, b = arms.index(row['after']), arms.index(row['before'])
        if row['split'] == 'stress-test':
            i, j = splits.index('stress'), splits.index('test')
        else:
            i = j = splits.index(row['split'])
        delta = strict[i, :, a].mean(0) - strict[j, :, b].mean(0)
        close(row, 'delta_pp', 100 * delta.mean())
        assert int(row['improved']) == (delta > 0).sum()
        assert int(row['worsened']) == (delta < 0).sum()
        assert int(row['tied']) == (delta == 0).sum()
        comparisons += 1
    meta = load(RESULT / 'protocol.json')
    expected = sum(meta['runs'].values()) * meta['data']['online']['tasks'] * CFG['rl']['samples']
    assert meta['totals']['retained'] == expected
    assert meta['totals']['sampled'] == expected + sum(int(r['extras']) for r in rows('sampling.csv'))
    print(f'Validated {status.size:,} predictions, {len(tables)} summary rows and {comparisons} paired differences.')


if __name__ == '__main__':
    main()
