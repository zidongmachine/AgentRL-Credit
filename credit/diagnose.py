"""Separate terminal submission mistakes from SQL and earlier tool decisions."""

import csv
from collections import Counter

import numpy as np
import torch

from .files import CFG, MAIN, RESULT, WORK, records
from .policy import ActionHead, Features
from .tasks import ACTIONS
from .train import MAIN_ARMS, ROOT, output_path


def diagnose(model, rows, outputs):
    target = np.array([t['ids'][-1] for t in rows])
    with torch.no_grad():
        final = model(torch.from_numpy(target)).argmax(-1).tolist()
    counts, final_choices, first_bad = Counter(), Counter(final), Counter()
    for t, out, final_choice in zip(rows, outputs, final, strict=True):
        assert t['id'] == out['id'] and t['target'][-1] == 0
        acts = out['actions']
        at_final = len(acts) == len(t['target'])
        if at_final:
            # Previously failed histories end early. A full prefix reaches the
            # final submission decision even if that last decision is wrong.
            assert acts[2:-1] == t['target'][2:-1] and acts[-1] == final_choice
        else:
            assert acts[-1] != t['target'][len(acts) - 1]
        counts.update(n=1, strict=int(out['ok']), sql=int(out['sql_ok']),
                      reached_final=int(at_final),
                      force_submit=int(at_final and out['sql_ok']))
        if not out['route']:
            first_bad[t['target'][len(acts) - 1]] += 1
    return dict(counts, **{f'final_pred_{i}': final_choices[i] for i in range(8)},
                **{f'first_error_target_{i}': first_bad[i] for i in range(8)})


def main():
    torch.set_num_threads(2)
    features = Features.from_cache()
    profiles = []
    for split in ['test', 'stress']:
        rows = list(records(MAIN / f'{split}.jsonl'))
        for seed in CFG['seeds']:
            model = ActionHead(features, seed)
            for arm in MAIN_ARMS:
                model.restore(ROOT / str(seed) / (arm + '.pt'))
                counts = diagnose(model, rows, records(output_path(seed, arm, split)))
                profiles.append(dict(split=split, seed=seed, arm=arm, **counts))
                if seed == CFG['seeds'][0] and arm == 'base':
                    print(split, counts)
    with (RESULT / 'error_profile.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(profiles[0]))
        writer.writeheader()
        writer.writerows(profiles)


if __name__ == '__main__':
    main()
