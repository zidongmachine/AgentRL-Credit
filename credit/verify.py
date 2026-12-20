"""Enumerate and execute all 32 SQL candidates for each original task."""
import argparse
import hashlib
import time
from concurrent.futures import ProcessPoolExecutor

from .environment import verify_item
from .files import CFG, MAIN, WORK, dump, load, records, write_records

TABLE = WORK / 'sqlite'


def digest(path):
    with path.open('rb') as source:
        return hashlib.file_digest(source, 'sha256').hexdigest()


def verified(split):
    actual = 'test' if split == 'stress' else split
    meta = load(TABLE / f'{actual}.json')
    if digest(MAIN / f'{actual}.jsonl') != meta['source_sha256']:
        raise ValueError('Task data changed. Run credit.verify again.')
    if digest(TABLE / f'{actual}.jsonl') != meta['table_sha256']:
        raise ValueError('Execution table changed. Run credit.verify again.')
    for t, values in zip(records(MAIN / f'{split}.jsonl'), records(TABLE / f'{actual}.jsonl'), strict=True):
        if t['id'] != values['id']:
            raise ValueError('Item order mismatch')
        yield {**t, **values}


def build_table(pool, split):
    start = time.perf_counter()
    rows = list(records(MAIN / f'{split}.jsonl'))
    output = TABLE / f'{split}.jsonl'
    meta = dict(tasks=len(rows), sqlite_statements=len(rows) * 32 * 3, single_matches=0,
                triple_matches=0, ambiguous=0, source_sha256=digest(MAIN / f'{split}.jsonl'))

    def stream():
        for i, values in enumerate(pool.map(verify_item, rows, chunksize=24), 1):
            meta['single_matches'] += len(values['first'])
            meta['triple_matches'] += len(values['wins'])
            meta['ambiguous'] += int(len(values['wins']) != 1)
            if i % 512 == 0:
                print(split, i, '/', len(rows), flush=True)
            yield values

    write_records(output, stream())
    meta['seconds'] = round(time.perf_counter() - start, 2)
    meta['table_sha256'] = digest(output)
    dump(TABLE / f'{split}.json', meta, pretty=True)
    print(split, meta, flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--jobs', default=2, type=int, choices=range(1, 5))
    options = ap.parse_args()
    with ProcessPoolExecutor(options.jobs) as pool:
        for name in CFG['blocks']:
            build_table(pool, name)
