# A second drafter pass on unsure rounds, conditioned on fork tokens: the upper bound (2026-12-08, card H23)

**Question.** DFlash scores a block's slots independently, so after an early fork the later slots blur both
branches. If a second, serial drafter pass ran only on rounds where one of the first slots is unsure, with one
block per top fork token, would the sharper branch lists pay for the second pass?

**Answer.** No, even granted the best a conditioned block could do. The best setting chosen on four folds and
scored on the fifth gains **+1.16% tokens/s** over DDTree at 24 rows (95% interval -0.09% to +2.54%); the kill
bar was +5%. Tokens per round rise +17.42% at 24 rows, but the settings that win trigger on 87.3% of rounds,
so the second pass (35.85 ms with three fork blocks, 18% of a 194.80 ms round) is paid almost every round. At
64 rows the best out-of-fold setting gives -3.43%. The gate does not help, because the gain is spread over all
rounds that are not near certain, not concentrated in a few very unsure ones.

| Verifier rows | Tokens per round | Gain over DDTree, same rows | Rounds triggered | Tokens/s | Gain over DDTree at 24 rows (95% interval) |
|---:|---:|---:|---:|---:|---:|
| 24 | 5.0992 | +17.42% | 87.3% | 22.553 | +1.16% (-0.09% to +2.54%) |
| 64 | 5.636 | +19.79% | 85.92% | 21.53 | -3.43% |
| best width and setting, chosen out of fold | 5.1768 | | 84.6% | 22.461 | +0.75% |

The proposer's own kill rule (under +0.40 accepted tokens per triggered round at 48 rows) is passed at this
bound: the most favourable setting adds +1.0447 tokens on the rounds it triggers. Tokens are not the binding
term; the second serial pass is.

<!-- checks
+1.16% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> gain_vs_ddtree24_pct
-0.09% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> gain_lo95
+2.54% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> gain_hi95
+17.42% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> tokens_per_round_gain_vs_ddtree_same_rows_pct
87.3% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> triggered_share_pct
35.85 = research/fork_redraft_20261208/summary.json :: second_pass_ms["3"] ~ 0.005
-3.43 = research/fork_redraft_20261208/out_of_fold.csv :: where rows=64 -> gain_vs_ddtree24_pct
5.0992 = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> tokens_per_round
22.553 = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> tokens_per_s
5.636 = research/fork_redraft_20261208/out_of_fold.csv :: where rows=64 -> tokens_per_round
+19.79% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=64 -> tokens_per_round_gain_vs_ddtree_same_rows_pct
85.92% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=64 -> triggered_share_pct
21.53 = research/fork_redraft_20261208/out_of_fold.csv :: where rows=64 -> tokens_per_s
5.1768 = research/fork_redraft_20261208/out_of_fold.csv :: where rows=joint -> tokens_per_round
84.6% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=joint -> triggered_share_pct
22.461 = research/fork_redraft_20261208/out_of_fold.csv :: where rows=joint -> tokens_per_s
+0.75% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=joint -> gain_vs_ddtree24_pct
+1.0447 = research/fork_redraft_20261208/summary.json :: proposer_rule_48_rows.added_tokens_per_triggered_round
-->

**Basis.** Llama-3.1-8B-Instruct, NF4 weights with 16-level linear inputs, DFlash drafter, the saved top-32
lists of 80 MT-Bench first turns (`run_logs/dflash_topk_sphinx_20261113/topk.pt`). Prices from
[lab/price.py](../../lab/price.py): NF4, 32 GB/s, 64x64 array, Voyager `db08440`, 1,024-token prefix. DDTree
is replayed in the same script. Grid: trigger threshold 0.5 to 0.9 on the top-1 probability; 2, 3 or 4 fork
tokens; fork at slot 1 only or at the earliest unsure slot among the first three; 24, 32, 48 and 64 rows.
Selection on four folds (fold = (id % 10) // 2), scored on the fifth; paired bootstrap over prompts. Tier:
oracle replay upper bound on a projection.

**Limits.**

- Upper bound. A conditioned block is granted the lists DFlash produced when anchored at the fork on the true
  path, which also had fresh target features; a frozen drafter given only the fork tokens would do worse.
  Under a wrong trunk or fork token the ordinary lists are used, and wrong branches keep ordinary scores.
- The second pass of B x 13 drafter rows is priced from the compiled 13- and 17-row passes, extrapolated
  past 17 rows. Tree building and the trigger are free here.
- The second pass is serial: it starts after the first pass's lists exist. Overlapping it with the target
  pass is not possible because the target pass needs the tree.

**Reproduce.** `OMP_NUM_THREADS=1 python research/fork_redraft_20261208/bound.py` (about ten seconds on one CPU
thread; writes `out_of_fold.csv`, `grid.csv`, `summary.json`).
