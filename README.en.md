# AgentRL-Credit

[中文](README.md) · [Reproduce the runs](docs/reproduction.md) · [Experiment settings](configs/experiment.json) · [Results](results/) · [Scope and caveats](说明.md)

A SQL query can return the right number by accident. A policy can also write the right query and then make a costly mistake while handling a service response. This repository studies how each kind of failure affects reinforcement learning.

The policy chooses an aggregate and a region, then acts on one tool response at a time. **Strict success** requires agreement with an independent Python reference in three SQLite databases and a correct tool sequence through submission. A frozen Qwen3-4B-Instruct-2507 provides the features. A rank-4 update to eight output rows trains 10,272 parameters.

![From a request to an executable decision](figures/architecture.svg)

## Try an episode

```bash
python -m credit.demo --example 15
python -m credit.rollout --id test_00000
```

Both commands use only the Python 3.11+ standard library. The first walks through a 16-decision example and a false positive. Counting sales lines instead of distinct orders produces the expected 6 in the first database. In the next two databases the query returns 31 and 48, while the reference returns 14 and 13. The second command lets you choose actions interactively.

## Does stronger verification change learning?

The [reward ablation](verifier/README.md) uses the same 64-demonstration starting checkpoint per seed and terminal GRPO. It compares all seven combinations of three database instances and a balanced random single instance per task. Of 71,369 rollouts rewarded as successful on the single-line order instance, 11,877 failed the three-database check. Mean strict success was **63.65% for the single-line instance, 70.72% for a randomly selected instance and 72.81% for all three**. Instances B and C together already eliminated all ambiguous choices on the 3,072 online tasks.

We also asked the original Qwen model to generate SQL text directly. Of 1,536 completions, 1,510 produced a scalar on all three databases. Single-database accuracy was 94.92% (1,458), three-database accuracy was 72.40% (1,112), and 346 of the first-database passes failed on another database. [Free-form SQL replay records](results/free_sql.jsonl.gz) · [Spider and BIRD evaluation](public_sql/README.md)

## How much demonstration data helps?

The test set has 1,536 questions. Every row averages five training seeds. For each seed the demonstrations form nested subsets. Each nonempty subset receives three full passes. The extra step-supervision control uses gold actions for the same 3,072 online questions and the same 384 update steps as the RL arms.

| Demonstrations | Starting policy | Terminal GRPO | Process reward | Paired branch | Extra step supervision |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.00% | 68.63% | 68.24% | 63.93% | 72.71% |
| 64 | 34.19% | 72.81% | 72.64% | 71.32% | 77.81% |
| 256 | 70.89% | 79.79% | 81.69% | 77.70% | 82.20% |
| 1,024 | 87.02% | 92.02% | 90.26% | 88.24% | 94.47% |
| 3,072 | 91.07% | 94.01% | 95.90% | 93.70% | 97.36% |
| 6,144 | 86.71% | 95.83% | 95.85% | 96.18% | 96.72% |
| 8,192 | 89.87% | 96.76% | 97.70% | **97.77%** | 96.56% |

At 64 demonstrations, terminal GRPO added **38.62 percentage points** to the starting policy, with a 95% paired interval of [36.50, 40.83]. At 8,192 demonstrations the gain was **6.89 points** [6.02, 7.77]. The intermediate gains fluctuated. For each of 5,000 bootstrap draws we resampled items, keeping the five seed outcomes together. [Dose study](results/dose.csv) · [Paired differences](results/paired.csv)

![Strict success and differences from the initial policy](figures/dose.svg)

The zero-demonstration initial policy passed all three SQL checks on 1,221 questions. It reached the final response on 785 questions and consistently chose to verify an already published result. Forcing submission only at that last step gives 630 strict passes, or 41.02%, in a separate diagnostic. [Error breakdown](results/error_profile.csv)

## Where does credit assignment matter?

The fixed-budget study gives each of three demonstration mixtures 3,072 cases and 67,584 supervised actions. Their mean standard-test scores were 89.32% for routine-heavy sampling, 90.34% for balanced sampling and 95.65% for recovery-heavy sampling. The starting checkpoint for each training seed was selected on the 512-item development split.

The paired stress set keeps the database, metric, region and workflow fixed. Each request includes an obsolete task and a conflicting region. Each tool observation includes a stale field and describes the current state in prose.

| Fixed-budget arm | Standard strict | Standard SQL | Stress strict |
|---|---:|---:|---:|
| Development-selected SFT | 92.64% | 97.30% | 69.06% |
| Terminal GRPO | 92.81% | 97.54% | 71.08% |
| Process reward | **94.54%** | 97.42% | 70.94% |
| Shared prefix only | 90.46% | 97.08% | 70.76% |
| Paired branch | 91.55% | 97.28% | **71.82%** |
| Dynamic redraw | 92.57% | 97.19% | 68.87% |

For each question, four pairs of trajectories share actions up to a random fork. Independent continuations contribute a within-pair advantage at the fork only when both branches reach it and choose different actions. This extra term improved the shared-prefix control by 1.09 points on standard items and 1.07 points on stress items. Compared with the selected SFT checkpoint, the paired policy lost 1.09 points on standard items and gained 2.76 points on stress items.

In [one recorded group](results/group.json), two trajectories shared six actions. The current connection timed out with a retry remaining. Retrying succeeded with return 1.500. Switching replicas ended the episode at step seven with return 0.275. The resulting advantages at this decision were +3.125 and −1.012.

![Strict success by target trajectory length](figures/length.svg)

[Five-seed means and standard deviations](results/summary.csv) · [Length buckets](results/lengths.csv) · [Per-seed results](results/seed_scores.csv)

## The cost of one extra draw

When all eight trajectories in a group had the same terminal outcome, the dynamic policy redrew the entire group once at a higher temperature. Comparing first and retained draws within the same 15,360 groups, the fraction with variable total rewards rose from 23.14% to 61.38%. This required 95,608 additional samples on top of the initial 122,880. The separately trained dynamic policy gained 1.02 points on standard items and lost 2.96 points on stress items relative to paired branching. [Per-seed accounting](results/dynamic.csv)

![Resampling outcomes and costs](figures/dynamic.svg)

## Data provenance and controls

Codex authored [16 worked examples](results/expert_seeds.jsonl), Chinese wording banks, observation templates and [proposal logic](credit/expert.py). The [generator](credit/tasks.py) expanded these into 13,312 original tasks with independent database seeds. The splits contain 8,192 demonstrations, 3,072 online items, 512 development questions and 1,536 test questions. Stress rewrites add 1,536 paired variants. The expert's first proposal passed on 8,012 demonstrations. Execution selected another candidate on 180.

Each supervision-source comparison used 3,072 examples and 81,792 supervised actions. The first three conditions shared exactly the same questions. The last replaced half of the questions with distractors within each metric, region and workflow combination. This raised stress-set SFT performance from 28.18% to 56.90%, a paired gain of 28.72 points [26.94, 30.52]. [Quality results](results/quality.csv) · [Comparison chart](figures/quality.svg) · [Separate 64-example authorship study](lesson/README.md)

## Verify the release

The main experiment ran 150 RL training jobs and sampled 3,782,008 trajectories, including 95,608 replaced draws. The execution lookup tables come from 1,277,952 SQLite statements. The verification and authorship studies keep their training counts separate. GPU extraction cached 35,334 unique prompts with a BF16 backbone. The low-rank policy trained on CPU using FP32 features.

```bash
python -m credit.audit --limit 64
python -m credit.free_sql --replay
python -m credit.check_tables
python -m credit.smoke
python -m unittest discover -s tests -v
```

The [38,400 published predictions](results/test_predictions.jsonl.gz) include actions, SQL, measured values, reference values and stopping positions. Use `--limit 0` to re-execute them all. The table audit recomputes 424 summaries and 94 paired differences from [814,080 individual evaluation outcomes](results/items.npz). See the [reproduction guide](docs/reproduction.md) for the full training and audit commands.
