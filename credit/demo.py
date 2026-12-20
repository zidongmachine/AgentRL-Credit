"""Inspect one original worked example and a single-DB false positive."""
import argparse

from .environment import replay
from .expert import originals
from .seeds import EXAMPLES


def demo(index=0):
    example = list(originals())[index]
    q, m, z, _, _ = EXAMPLES[index]
    t = dict(seed=872431 + index, m=m, z=z, target=example['actions'])
    result = replay(t, t['target'])
    print(q)
    print(example['reasoning'])
    print(result['sql'])
    for step in example['trace']:
        print('  ', step['observation'], '→', step['decision'])
    print('SQLite', result['values'], 'Python', result['gold'], 'strict', result['ok'])
    alt = dict(seed=872431, m=0, z=1, target=[0, 0, 0])
    misleading = replay(alt, [3, 0, 0])
    print('对照题 • 第 1 区去重订单量，误用 COUNT(*)')
    print('SQLite', misleading['values'], 'Python', misleading['gold'],
          'single', misleading['single_ok'], 'triple', misleading['sql_ok'])
    assert result['ok'] and misleading['single_ok'] and not misleading['sql_ok']


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--example', type=int, choices=range(len(EXAMPLES)), default=0)
    demo(parser.parse_args().example)
