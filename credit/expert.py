"""Author the proposals separately from the oracle.

The two proposers accept only question text and tool observations. Filtering
is a distinct operation applied to the ranked SQL candidates after execution.
"""
import re
from collections import Counter

from .environment import query
from .files import RESULT, WORK, dump, write_records
from .seeds import EXAMPLES, STATES
from .tasks import ACTIONS
from .verify import verified

# Explicit worked tool decisions for the 16 seed examples in seeds.py.
# A=submit B=retry C=replica D=refresh mapping E=verify F=clarify G=wait H=renew
WORKED_ACTIONS = (
    'A', 'BA', 'DA', 'BCA', 'HEA', 'FDEA', 'HBCEA', 'DGBCEA',
    'FHDGBCA', 'HDGBCGEA', 'FHDGBCGEA', 'FHGBCDHGEA',
    'FHGDBCHGBEA', 'FHGDBCDHGBEA', 'FHGDBGCDHGBEA', 'FHGDBGCDHGBGEA',
)

# The baseline uses generic metric keywords and the first region mentioned.
BASIC = [
    (5, r'平均每单|订单平均|每笔订单平均'), (6, r'人均|顾客平均'),
    (7, r'均价|平均售价|平均单价'), (3, r'行数|条数|多少行'),
    (2, r'件数|销量|数量|多少件'), (4, r'销售额|金额|收入|总额|多少钱'),
    (1, r'买家|顾客|人数|客户'), (0, r'订单|单量'),
]
# The expert interprets the denominator before the numerator. It considers
# multiple SQL readings when a phrase combines a total with a population.
EXPERT = [
    (7, r'加权|每件[商货品]*平均|均价|额除以总件数|平均每件'),
    (6, r'人均|件数除以.*顾客|每位买家平均|顾客平均购买|平摊给每个购买者'),
    (5, r'每单金额|单均|除以.*订单|订单平均|平均一单|一单平均|每笔订单平均'),
    (3, r'行数|条数|多少行|流水记录|明细记录'),
    (4, r'销售额|金额|收入|总额|多少钱|货款'),
    (1, r'买家|顾客|人数|客户|客人'),
    (2, r'件数|销量|销售数量|多少件'),
    (0, r'订单|单量|多少单'),
]

# Read current evidence only. Hard cases have an expired field in the history.
SERVICE = [
    (2, r'attempts_left=0|无重试|用尽|耗尽|额度为零|无尝试|配额用光'),
    (1, r'attempts_left=1|超时|未按时|等候超限|没有等到'),
    (3, r'relation_moved|迁移|换名|改名|迁表|表名变更'),
    (4, r'provisional|暂存|校验和|临时值|核对|核查|待验'),
    (5, r'scopes=2|两套|两个有效口径|两种'),
    (6, r'retry_after|频率|速率|窗口|频控|请求太多'),
    (7, r'session_expired|会话|凭证|票据|登录态'),
    (0, r'published|最终|生效|签发|定稿|过审'),
]


def current_request(q):
    current = re.split(r'当前需求：|本次：|以下为准。|以新工单为准：', q)[-1]
    return re.split(r'备注：|别沿用', current)[0]


def region(text):
    # Zone numbers also occur before the word 区域 in spoken Chinese.
    found = re.search(r'[1-4]', text)
    if not found:
        raise ValueError('No region in request')
    return int(found[0]) - 1


def service_action(text, *, expert):
    current = text.rsplit('当前：', 1)[-1] if expert else text
    if not expert:
        for code, act in [(504, 1), (404, 3), (429, 6), (401, 7), (409, 5), (200, 0)]:
            if str(code) in current:
                if code == 504 and 'attempts_left=0' in current:
                    return 2
                if code == 200 and 'provisional' in current:
                    return 4
                return act
    for act, pattern in SERVICE:
        if re.search(pattern, current):
            return act
    raise ValueError(current)


def proposal(q, events, *, expert):
    focus = current_request(q) if expert else q
    patterns = EXPERT if expert else BASIC
    readings = [m for m, pattern in patterns if re.search(pattern, focus)]
    # A broad sales report defaults to revenue in the absence of a cue.
    ranked = list(dict.fromkeys([*readings, 4 if expert else 0, *range(8)]))
    return ranked, region(focus), [service_action(s, expert=expert) for s in events]


def propose_and_check(item):
    simple, sz, simple_ops = proposal(item['q'], item['events'], expert=False)
    ranked, z, ops = proposal(item['q'], item['events'], expert=True)
    # The verifier accepts/rejects complete SQLs against Python outputs. It
    # never substitutes the task's metric or region directly as a training label.
    verified_choices = [m for m in ranked if 4 * m + z in item['wins']]
    if not verified_choices or ops != item['target'][2:]:
        raise ValueError(f"Failed verification {item['id']}")
    return {'id': item['id'], 'rule': [simple[0], sz, *simple_ops],
            'expert': [ranked[0], z, *ops], 'verified': [verified_choices[0], z, *ops],
            'rank': ranked.index(verified_choices[0]) + 1}


def originals():
    for example, actions in zip(EXAMPLES, WORKED_ACTIONS, strict=True):
        q, m, z, path, why = example
        steps = [ord(s) - ord('A') for s in actions]
        if len(steps) != len(path):
            raise ValueError(q)
        yield dict(question=q, sql=query(m, z), actions=[m, z - 1, *steps], reasoning=why,
                   trace=[dict(observation=STATES[c][1], decision=ACTIONS[a])
                          for c, a in zip(path, steps, strict=True)])


def main():
    write_records(RESULT / 'expert_seeds.jsonl', originals())
    labels = []
    counts = {k: Counter() for k in ('ordinary', 'distractor')}
    for row in verified('pre'):
        item = propose_and_check(row)
        labels.append(item)
        tally = counts['distractor' if row['hard'] else 'ordinary']
        tally['tasks'] += 1
        for name in ['rule', 'expert', 'verified']:
            seq = item[name]
            sql = 4 * seq[0] + seq[1]
            route_ok = seq[2:] == row['target'][2:]
            tally[f'{name}_sql'] += int(sql in row['wins'])
            tally[f'{name}_route'] += int(route_ok)
            tally[f'{name}_strict'] += int(sql in row['wins'] and route_ok)
        tally['reselected'] += int(item['rank'] > 1)
    write_records(WORK / 'labels.jsonl', labels)
    dump(RESULT / 'proposals.json', counts, pretty=True)
    print(counts)


if __name__ == '__main__':
    main()
