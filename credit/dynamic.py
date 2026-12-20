"""Measure both draws of each dynamic policy batch at identical model parameters."""
import csv
from collections import Counter

import numpy as np

from .files import CFG, RESULT, WORK, load


def measure(seed):
    folder = WORK / 'training' / str(seed)
    summary = load(folder / 'fixed.json')
    with np.load(folder / 'dynamic_traces.npz', allow_pickle=False) as trace:
        redraw = trace['retry']
        original, retained = trace['original'], trace['actions']
        first = trace['initial_strict']
        last = trace['strict']
        before = np.ptp(trace['initial_reward'], axis=1) > 0
        after = np.ptp(trace['reward'], axis=1) > 0
        first_mixed = first.any(1) & ~first.all(1)
        last_mixed = last.any(1) & ~last.all(1)
        assert np.array_equal(redraw, ~first_mixed)
        assert np.array_equal(before[~redraw], after[~redraw])
        assert np.array_equal(original[~redraw], retained[~redraw])
        assert np.array_equal(first[~redraw], last[~redraw])
        values = dict(groups=len(redraw), redrawn=redraw.sum(), episodes_initial=len(first.ravel()),
                      episodes_added=redraw.sum() * first.shape[1], actions_initial=(original >= 0).sum(),
                      actions_added=(retained[redraw] >= 0).sum(),
                      actions_discarded=(original[redraw] >= 0).sum(),
                      actions_retained=(retained >= 0).sum(), mixed_before=first_mixed.sum(),
                      mixed_after=last_mixed.sum(), informative_before=before.sum(),
                      informative_after=after.sum(), gained=(~before & after).sum(),
                      lost=(before & ~after).sum(), test_n=summary['test']['dynamic']['n'])
        for split in ('test', 'stress'):
            for method in ('branch', 'dynamic'):
                values[f'{split}_{method}'] = summary[split][method]['correct']
    logged = summary['train']['dynamic']
    assert values['episodes_added'] == logged['extras']
    assert values['informative_after'] == logged['informative']
    assert values['actions_discarded'] == logged['extra_active']
    assert values['actions_initial'] + values['actions_added'] == values['actions_retained'] + values['actions_discarded']
    return {k: int(v) for k, v in values.items()}


def main():
    rows = []
    total = Counter()
    for seed in CFG['seeds']:
        values = measure(seed)
        total.update(values)
        rows.append(dict(seed=seed, **values))
    rows.append(dict(seed='all', **total))
    with (RESULT / 'dynamic.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(dict(total))
    for name, denominator in [('mixed_before', 'groups'), ('mixed_after', 'groups'),
                              ('informative_before', 'groups'), ('informative_after', 'groups'),
                              ('episodes_added', 'episodes_initial'), ('actions_added', 'actions_initial'),
                              ('test_branch', 'test_n'), ('test_dynamic', 'test_n'),
                              ('stress_branch', 'test_n'), ('stress_dynamic', 'test_n')]:
        print(name, round(100 * total[name] / total[denominator], 4))


if __name__ == '__main__':
    main()
