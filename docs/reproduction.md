# Reproducing the experiment

[README](../README.en.md) · [Protocol](protocol.md) · [Experiment settings](../configs/experiment.json)

All commands start at the repository root. The demo and published SQL replays use the Python standard library. Training uses NumPy and PyTorch. Feature extraction uses a local Hugging Face model directory with the tokenizer, configuration and safetensors files for Qwen3-4B-Instruct-2507. The commands below use PowerShell.

## Run the small checks

```powershell
python -m credit.demo --example 15
python -m credit.audit --limit 64
python -m credit.check_tables
python -m credit.free_sql --replay
python -m credit.smoke
python -m unittest discover -s tests -v
```

For interactive decisions, run python -m credit.rollout --id test_00000. The demo follows a 16-decision workflow from request to numeric answer. It also shows a query that matches the first database and fails on the remaining two. The CPU smoke test exercises policy updates on a random 64-dimensional fixture. Full published action replay uses `python -m credit.audit --limit 0`.

## Rebuild the inputs

```powershell
python -m credit.tasks
python -m credit.verify --jobs 2
python -m credit.expert
```

The first command builds the synthetic questions, tool messages, split indices and deduplicated prompts. The second executes all candidate statements in SQLite and verifies the reference SQL against separate Python arithmetic. The third builds training labels and counts how often a different candidate passed verification.

## Extract frozen features and free-form SQL

```powershell
$model = 'D:\models\Qwen3-4B-Instruct-2507'
python offline_gpu.py --folder work/main --model $model --mode states --batch-tokens 2700
python offline_gpu.py --folder work/free --model $model --mode generate --max-new 110 --system '你是 SQLite 分析师。只输出一条返回单个数值的 SELECT 语句，不要解释，不要代码围栏。'
python -m credit.free_sql
```

The GPU runner reads local files only. Each folder receives its own completion manifest in cache.json. The SQL run uses the plain model's greedy text output. The states run stores the final hidden state per prompt and the eight output projection rows for A through H.

## Train and audit

```powershell
python -m credit.train --threads 2
python -m credit.audit --traces
python -m credit.diagnose
python -m credit.dynamic
python -m credit.summarize
python -m credit.check_tables
python -m credit.figures
python -m credit.audit --limit 0
```

For one seed of the fixed-budget study use `python -m credit.train --threads 2 --families fixed --seeds 101`. Continue with `python -m credit.train --threads 2 --resume` to finish the full set. A completed family is identified by its metrics JSON file. Metric tables cover the fixed-budget, quality and dose studies on standard and paired stress questions.

## Local outputs

| Path | Contents |
|---|---|
| work/main/*.jsonl | Split tasks, prompt IDs, reference actions and workflow metadata |
| work/sqlite/*.jsonl | Three measured values per candidate and the Python reference |
| work/labels.jsonl | Rule, expert and execution-verified proposals |
| work/training/101/branch.pt | The learned A and B matrices |
| work/training/101/branch_traces.npz | Online question order, actions, scores, advantages, pivots and behavior log-probabilities |
| work/predictions/101/branch.jsonl | Greedy action prefixes, predicted SQL and values for every standard test item |
| work/stress_predictions/101/branch.jsonl | Paired predictions for inputs with distractors |
| results/ | Compact tables, per-item status arrays, sampled group and public prediction records |

Use the independent environment interface to execute a prediction again.

```python
from credit.environment import replay
from credit.files import MAIN, WORK, records

item = next(records(MAIN / 'test.jsonl'))
row = next(records(WORK / 'predictions/101/branch.jsonl'))
assert item['id'] == row['id']
fresh = replay(item, row['actions'])
assert fresh['values'] == row['values']
print(fresh)
```

A compact item-level audit is available with NumPy.

```python
import numpy as np

with np.load('results/items.npz', allow_pickle=False) as file:
    test = list(file['splits']).index('test')
    branch = list(file['arms']).index('branch')
    strict = file['status'][test, :, branch] & 1
    print('five seed means', strict.mean(axis=1))
    print('mean over all five runs', strict.mean())
```
