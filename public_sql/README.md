# 本地 Qwen3-4B 自由生成 SQL

[分组计数](summary.json) · [逐题执行记录](execution.csv) · [执行程序](evaluate.py)

在 [Spider](https://yale-lily.github.io/spider) 和 [BIRD](https://bird-bench.github.io/) 的 SQLite 开发集上，原生 Qwen3-4B-Instruct-2507 读取表结构、主外键、题面和随题证据，以贪心方式生成单条查询。执行器使用只读连接、SQL 授权回调、行数和时间预算。反馈只有执行状态，首稿执行出错或超时时再生成一次。判分时另执行参考 SQL。

| 数据 | 题数 | 初稿命中 | 触发修订 | 最终命中 | 本地执行匹配率 |
|---|---:|---:|---:|---:|---:|
| Spider | 1,034 | 719 | 39 | 725 | 70.12% |
| BIRD | 1,534 | 733 | 145 | 765 | 49.87% |

Spider 按结果行的多重集合比较，参考查询指定 ORDER BY 时比较序列。BIRD 比较结果元组集合。保留原始分母，按只读执行匹配独立报告。公开集自由生成使用原生模型。低秩动作策略在合成三库环境中独立测试。

## 复现

从仓库根目录运行。数据目录分别放置 `spider/dev.json` 和 `bird/dev.json`，每个数据库按 `数据集名/库名/库名.sqlite` 排列。

```bash
python public_sql/evaluate.py --verify
python public_sql/evaluate.py --data /path/to/data --model /path/to/Qwen3-4B-Instruct-2507
```

## English

This is a base-model diagnostic on the full two development sets. Greedy SQL generation is followed by one repair attempt for errors or timeouts only. Scoring uses local SQLite execution and the original denominators. The table reports questions, initial matches, repair attempts, final matches, then the final match rate. The commands above verify the included records or run generation from local weights.
