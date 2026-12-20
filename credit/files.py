"""Small JSON files are written by replacement so interrupted runs are resumable."""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / 'work'
MAIN = WORK / 'main'
RESULT = ROOT / 'results'
MODEL = 'Qwen3-4B-Instruct-2507'


def read(path):
    return Path(path).read_text(encoding='utf-8')


def load(path):
    return json.loads(read(path))


def dump(path, obj, *, pretty=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    data = json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2 if pretty else None)
    tmp.write_text(data + '\n', encoding='utf-8')
    tmp.replace(path)


def records(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as stream:
        yield from map(json.loads, stream)


def write_records(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(tmp, 'wt', encoding='utf-8', newline='\n') as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n')
    tmp.replace(path)


CFG = load(ROOT / 'configs' / 'experiment.json')
