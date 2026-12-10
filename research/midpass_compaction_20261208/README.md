# Pruning tree rows part-way through the target pass: the ceiling (2026-12-08, card H24)

**Question.** Every one of a tree's rows runs all 32 target layers, though most are rejected. If the tree
entered with 64 rows and a probe cut it to the likely rows after a few layers, how much faster could a round be?

**Answer.** Not enough to chase today. With a perfect probe, free row moves, and the 64-row DDTree's yield, the
proposed schedule (64 rows for 8 layers, 24 for 8, 12 for 16) gives **+6.28% tokens/s** over DDTree at 24 rows;
cutting to 12 rows before the first layer, the most any probe could do, gives +13.85%. A probe at layer 8
would also have to beat DFlash's own scores, and A15 found the target's choice settles at median layer 27
of 32 on accepted edges. The prize grows only if wide trees commit more tokens (card H06).

| Schedule | Round ms | Tokens per round | Tokens/s | Gain over DDTree at 24 rows |
|---|---:|---:|---:|---:|
| 24 rows throughout (baseline) | 194.798 | 4.3428 | 22.294 | 0 |
| 64 rows throughout | 229.43 | 4.705 | 20.507 | -8.01% |
| 64 for 8 layers, 24 for 8, 12 for 16 (proposal) | 198.582 | 4.705 | 23.693 | +6.28% |
| 64 for 8 layers, 16 for 8, 8 for 16 (proposal) | 195.452 | 4.705 | 24.072 | +7.98% |
| 64 for 8 layers, then 24 | 203.357 | 4.705 | 23.137 | +3.78% |
| cut to 12 before the first layer (perfect foresight) | 185.366 | 4.705 | 25.382 | +13.85% |

<!-- checks
+6.28% = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 8, 24 for 8, 12 for 16 (proposal)" -> gain_vs_ddtree24_pct
198.582 = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 8, 24 for 8, 12 for 16 (proposal)" -> round_ms
23.693 = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 8, 24 for 8, 12 for 16 (proposal)" -> tokens_per_s
+7.98% = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 8, 16 for 8, 8 for 16 (proposal)" -> gain_vs_ddtree24_pct
195.452 = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 8, 16 for 8, 8 for 16 (proposal)" -> round_ms
24.072 = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 8, 16 for 8, 8 for 16 (proposal)" -> tokens_per_s
+13.85% = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 0 layers, then 12" -> gain_vs_ddtree24_pct
185.366 = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 0 layers, then 12" -> round_ms
25.382 = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 0 layers, then 12" -> tokens_per_s
+3.78% = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 8 layers, then 24" -> gain_vs_ddtree24_pct
203.357 = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 8 layers, then 24" -> round_ms
23.137 = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 8 layers, then 24" -> tokens_per_s
-8.01% = research/midpass_compaction_20261208/bound.csv :: where schedule="64 rows throughout" -> gain_vs_ddtree24_pct
229.43 = research/midpass_compaction_20261208/bound.csv :: where schedule="64 rows throughout" -> round_ms
20.507 = research/midpass_compaction_20261208/bound.csv :: where schedule="64 rows throughout" -> tokens_per_s
194.798 = research/midpass_compaction_20261208/bound.csv :: where schedule="24 rows throughout" -> round_ms
22.294 = research/midpass_compaction_20261208/bound.csv :: where schedule="24 rows throughout" -> tokens_per_s
4.3428 = research/midpass_compaction_20261208/bound.csv :: where schedule="24 rows throughout" -> tokens_per_round
4.705 = research/midpass_compaction_20261208/bound.csv :: where schedule="64 rows throughout" -> tokens_per_round
-->

**Basis.** Llama-3.1-8B-Instruct, NF4 weights with 16-level linear inputs, DFlash + DDTree yields on 80 MT-Bench
first turns (research/conditional_blocks_20261201/ceiling.csv, oracle replay). Prices from
[lab/price.py](../../lab/price.py) `partial_pass_ms`: NF4, 32 GB/s, 64x64 array, Voyager `db08440`, 1,024-token
prefix, one compiled layer scaled to each stage, the output head charged once; plus one 31.48 ms DFlash pass.
Tier: hypothetical (no probe exists) on a projection.

**Limits.**

- Arithmetic only: the probe is perfect and free, so a pruned row is never one that would have been accepted,
  and row moves, mask rebuilds and cache gathers cost nothing. A real probe loses tokens and adds time.
- Layer cost is taken as uniform across layers (one compiled layer scaled), as the rest of the repo does.
- The idea's earlier form, row compaction with advance knowledge of the committed path, was priced on 5
  prompts in research/layer_contribution_20261130 (+13.3% from the first layer); this table repeats it on 80
  prompts with the proposal's checkpoints.

**Reproduce.** `OMP_NUM_THREADS=1 python research/midpass_compaction_20261208/bound.py` (under a second).
