"""Generate paired workloads and deduplicated model input text offline."""

import hashlib
import itertools
import json
import random
from collections import Counter

from .files import CFG, MAIN, WORK, dump, load, write_records
from .seeds import EXAMPLES, FRAMES, METRICS, NOISE, STATES, TEAMS


EXPR = (
    'count(distinct oid)', 'count(distinct uid)', 'sum(qty)', 'count(*)',
    'sum(qty*price)', '1.0*sum(qty*price)/count(distinct oid)',
    '1.0*sum(qty)/count(distinct uid)', '1.0*sum(qty*price)/sum(qty)',
)
ACTIONS = ('提交数值', '原样重试', '切换只读副本', '刷新表映射', '核验结果', '询问业务口径', '等待限流解除', '刷新会话')
ACTION_BY_STATE = dict(zip('FTXMCQWS', range(8), strict=True))
SCHEMA = ('sales(oid 订单号,uid 顾客号,sid 门店号,qty 件数,price 单价)，每行一项明细。'
          'shops(sid 主键,zone 区域号)。金额为件数乘单价。')
PREFIXES = {
    'train': ['服务回执', '本次调用', '告警', '分析后台', '监控消息', '数据台反馈', '工单状态', '查询进度'],
    'dev': ['审计台', '当前响应', '进展汇总', '查询反馈'],
    'test': ['后台刚回报', '执行器日志', '状态更新', '服务台转述', '新通知', '工作台提示'],
}
ARCHIVE = ('已关闭的旧告警', '上一次记录', '已处理的历史消息')


def bucket(n):
    if not 3 <= n <= 16:
        raise ValueError(n)
    return 'short' if n <= 5 else 'medium' if n <= 9 else 'long'


def workload(split, block, rng):
    """Each block is factorial in metric, zone and workflow, shuffled once."""
    factorial = list(itertools.product(range(8), range(1, 5), range(len(EXAMPLES))))
    rng.shuffle(factorial)
    for i, (m, z, r) in enumerate(factorial, block * len(factorial)):
        yield {
            'id': f'{split}_{i:05d}', 'split': split, 'block': block, 'm': m, 'z': z, 'r': r,
            'seed': (list(CFG['blocks']).index(split) + 1) * 100_000 + i,
            'hard': block in CFG['hard_blocks'][split],
        }


def phrase(m, style, rng):
    ph = METRICS[m]
    return rng.choice({'train': ph[:6], 'dev': ph[6:7], 'test': ph[7:]}[style])


def distract(q, m, z, style, rng):
    neg_m = (m + rng.randrange(1, 8)) % 8
    neg_z = (z - 1 + rng.randrange(1, 4)) % 4 + 1
    return rng.choice(NOISE[style]).format(q=q, z=neg_z, m=phrase(neg_m, style, rng))


def render(c, style, hard, rng):
    state = STATES[c]
    text = rng.choice({'train': state[1:4], 'dev': state[4:5], 'test': state[5:7]}[style])
    prefix = rng.choice(PREFIXES[style])
    if not hard:
        return f'{prefix}：{text}。字段 [{state[0]}]'
    old = rng.choice(sorted(set(STATES) - {c}))
    # Old fields are stale. The current state is supplied only as prose.
    archived = rng.choice(ARCHIVE if style == 'train' else ('旧工单已结束', '上期故障已排除'))
    return f'{archived} [{STATES[old][0]}]。{prefix}，当前：{text}。'


def task_stream():
    seen = set()
    for p, (split, blocks) in enumerate(CFG['blocks'].items()):
        rng = random.Random(CFG['data_seed'] + p)
        style = split if split in ('dev', 'test') else 'train'
        for b in range(blocks):
            for task in workload(split, b, rng):
                m, z, r = task['m'], task['z'], task['r']
                for _ in range(500):
                    question = rng.choice(FRAMES[style]).format(
                        team=rng.choice(TEAMS), m=phrase(m, style, rng), z=z)
                    if question not in seen:
                        seen.add(question)
                        break
                else:
                    raise RuntimeError('Increase the number of wording variants')
                task['q'] = distract(question, m, z, style, rng) if task['hard'] else question
                path = EXAMPLES[r][3]
                task['events'] = [render(c, style, task['hard'], rng) for c in path]
                task['target'] = [m, z - 1] + [ACTION_BY_STATE[c] for c in path]
                task['bucket'] = bucket(len(task['target']))
                yield task
                if split == 'test':
                    # Pair by item ID, keeping the exact same DB, intent and workflow.
                    edited = dict(task, split='stress', hard=True)
                    edited['q'] = distract(question, m, z, style, rng)
                    edited['events'] = [render(c, style, True, rng) for c in path]
                    yield edited


def choices(text, opts):
    return text + '\n' + ' '.join(f'{chr(i + 65)}.{o}' for i, o in enumerate(opts))


def prompts(task):
    q = task['q']
    yield choices(q + ' 选SQL聚合式。oid订单,uid买家,qty件数,price单价。', EXPR)
    yield choices(q + ' 选区域编号。', ['1', '2', '3', '4'])
    for msg in task['events']:
        yield choices(msg + ' 下一步？', ACTIONS)


def free_prompt(task):
    return SCHEMA + '\n' + task['q'] + ' 用 SQLite 查询，只返回一个数值。'


def main():
    index, groups, owners = {}, {}, {}
    for task in task_stream():
        text = list(prompts(task))
        ids = [index.setdefault(s, len(index)) for s in text]
        task['ids'] = ids
        split = task['split']
        groups.setdefault(split, []).append(task)
        for k in ids:
            owners.setdefault(k, set()).add(split)
    assert all(not (s & {'test', 'dev', 'stress'} and len(s) > 1) for s in owners.values())
    assert len(set(t['q'] for rows in groups.values() for t in rows)) == sum(map(len, groups.values()))
    if (MAIN / 'cache.json').exists() and list(index) != load(MAIN / 'prompts.json'):
        raise ValueError('Existing feature cache differs from the new prompt queue')
    manifest = {}
    for split, rows in groups.items():
        write_records(MAIN / f'{split}.jsonl', rows)
        manifest[split] = {'tasks': len(rows), 'hard': sum(t['hard'] for t in rows),
                           'lengths': Counter(len(t['target']) for t in rows),
                           'buckets': Counter(t['bucket'] for t in rows)}
    dump(WORK / 'free/prompts.json', [free_prompt(t) for t in groups['test']])
    dump(MAIN / 'prompts.json', list(index))
    manifest['prompt_count'] = len(index)
    manifest['prompt_sha256'] = hashlib.sha256((MAIN / 'prompts.json').read_bytes()).hexdigest()
    dump(MAIN / 'manifest.json', manifest, pretty=True)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
