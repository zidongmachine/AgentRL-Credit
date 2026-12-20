"""Replay free-form SQL completions in isolated read-only SQLite instances."""
import argparse
import re

from .environment import execute, gold, hit, hits
from .files import MAIN, RESULT, WORK, dump, load, records, write_records
from .tasks import free_prompt, task_stream


def unfence(text):
    ticks = chr(96) * 3
    pattern = rf'\s*{ticks}(?:sql|sqlite)?\s*(.*?){ticks}\s*'
    fenced = re.fullmatch(pattern, text, re.IGNORECASE | re.DOTALL)
    return (fenced[1] if fenced else text).strip()


def check(row, text):
    sql = unfence(text)
    actual, = execute(row, [sql])
    expected = gold(row)
    return dict(id=row['id'], db_seed=row['seed'], m=row['m'], z=row['z'],
                sql=sql, values=actual, gold=expected, valid=all(x is not None for x in actual),
                first=hit(actual[0], expected[0]), triple=hits(actual, expected))


def summary(outputs):
    return dict(n=len(outputs), valid=sum(x['valid'] for x in outputs),
                first=sum(x['first'] for x in outputs), triple=sum(x['triple'] for x in outputs),
                false_positives=sum(x['first'] and not x['triple'] for x in outputs))


def main(recheck):
    if recheck:
        saved = list(records(RESULT / 'free_sql.jsonl.gz'))
        tests = (t for t in task_stream() if t['split'] == 'test')
        rows = [check(t, row['sql']) for t, row in zip(tests, saved, strict=True)]
        if rows != saved:
            raise AssertionError('SQLite replay differs from the stored observations')
    else:
        data = list(records(MAIN / 'test.jsonl'))
        if [free_prompt(t) for t in data] != load(WORK / 'free/prompts.json'):
            raise ValueError('Free-form answers are not aligned with the test split')
        answers = load(WORK / 'free/answers.json')
        rows = [check(t, text) for t, text in zip(data, answers, strict=True)]
        write_records(RESULT / 'free_sql.jsonl.gz', rows)
        dump(RESULT / 'free_summary.json', summary(rows), pretty=True)
        dump(RESULT / 'free_protocol.json', load(WORK / 'free/cache.json'), pretty=True)
    print(summary(rows))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--replay', action='store_true', help='Re-execute the published free-form queries')
    main(ap.parse_args().replay)
