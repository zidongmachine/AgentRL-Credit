# 64 条直接编写的示范能带来什么？

[专家原稿](examples.json) · [逐条配对](matched.json) · [结果和区间](outcome.json)

C 表示由 Codex 逐题编写的问题及配套决策，工具回执文本来自 16 句单独编写的表达。P 表示原有程序合成示范。每条 C 都在训练池中找到一个完全相同的指标、区域和恢复序列。分别替换问法和回执，得到四个同动作、同预算的 SFT 起点，每组再接相同的 3,072 道在线题进行终局 GRPO。每个起点有 64 条轨迹，三轮共训练 1,704 个动作位置。

| 问题 | 回执 | SFT | GRPO | GRPO 相对 P/P，百分点 |
|---|---|---:|---:|---:|
| P | P | 40.85% | 66.63% | +0.00 |
| C | P | 41.56% | 65.31% | -1.32 |
| P | C | 20.34% | 67.89% | +1.26 |
| C | C | 11.94% | 67.77% | +1.15 |

分母是 1,536 道独立测试题。先对每道题的五个训练种子取平均，再做 2,000 次按题配对重采样。每轮 3,072 题 × 8 条采样，四组、五种子另产生 491,520 条用于更新的轨迹。文件 `hits.npz` 记录每种配置的逐题命中。

C 使用 16 种自然语言回执，P 使用 165 种含结构化字段的回执。这里考察整套表达对训练的影响。程序对照专门按 64 条原稿的动作序列匹配，示范量曲线则从训练池按种子随机取样。

在仓库根目录执行下面的命令。第一条使用随仓库提供的命中记录和本地 SQLite。第二、三条在完成主实验特征缓存和执行表构建后重训。

```bash
python lesson/compare.py --verify
python lesson/teach64.py --model /path/to/Qwen3-4B-Instruct-2507
python lesson/compare.py
```

## English

Each directly authored example has a synthetic counterpart with identical intent, region and action sequence. The table crosses the sources of question wording and tool observations. Each of the four conditions uses 64 examples, the same 3,072 online questions and five seeds. C denotes Codex-authored wording and P denotes procedural wording. The last column measures the paired difference after terminal-reward training, in percentage points relative to P/P.
