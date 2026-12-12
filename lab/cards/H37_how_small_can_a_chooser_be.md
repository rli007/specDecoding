---
id: H37
title: How far can a model be compressed if it only has to choose?
idea: Crush the 1B model: fewer bits, fewer layers, shorter memory, since a bad pick only costs time
proposed_by: claude
so_far: At its compiled price a 1B that only ranks gains +10.1%, less than the tiny judge alone (+11.0%). It pays only when it also suggests tokens (card H39)
cost: Free to write, about $5 to train
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: framed
rank: 1
updated: 2026-12-09
owner:
ceiling: If the 1B kept all of its help and cost no time, +31.1% tokens/s; at its estimated full price, +3.91%.
prediction: Written before any run. Share of the 1B's 21.67 extra points (over the three-evidence judge, 24 rows) that survives: 4 bits, 90% or more; 3 bits, 70% or more; 2 bits, under 30%; memory of the last 128 words, 90% or more; 12 of 16 layers, under 40%; 8 layers, none. I give 25% that some version beats the tiny judge in tokens/s at its estimated time.
kill_if: No version tested beats the tiny judge's +9.49% tokens/s at its estimated time. Then squeezing a ready-made model is not the way to a chooser, and one has to be trained (cards H35, H36).
next: The owner's choice: train a chooser small enough to ask every round (cards H35 and H36; writing the code is free, about $5 to run). Asking the 1B only sometimes was tried and dropped.
prior_art: ml-specqd, bitnest, speq, trispec-ternary-speculative-decoding-via, weaver
evidence: research/branch_judge_20261209
---

## Mechanism

A chooser can be wrong at no cost but time, because the 4-bit target decides every word. So it should survive far more
compression than a model that writes. Draft ms should fall faster than tokens per round. Binding resource: memory traffic.
What shrinks: the bits of each number, the layers, and how many past words it looks at, since on this hardware every row of a
pass pays for every past word.

## Ceiling

Card H34: the full 1B, +31.44% tokens per round and 21.67 points over the three-evidence judge; +3.91% tokens/s at its
estimated price.

<!-- checks
+31.44% = research/branch_judge_20261209/small_lm_judge.json :: arms.llama32_1b_24.gain_vs_ddtree_pct
21.67 = research/branch_judge_20261209/small_lm_judge.json :: arms.llama32_1b_24.points_over_three
+3.91% = research/branch_judge_20261209/small_lm_price.json :: best.tokens_per_s_gain_pct
-->

## Prior art

`ml-specqd` (read), `bitnest` (abstract) and `speq` (read) run low-bit models as drafters, which write. `weaver` (read) trains a
small chooser. `trispec-ternary-speculative-decoding-via` (read) uses a smaller model in the middle at full precision. No paper
found (one search, 2026-12-09) that measures how far a model that only chooses can be compressed.

## Plan

1. One Modal A10 run, under $1, at most 30 minutes: Llama 3.2 1B Instruct, no training, scoring the saved 63 guesses as before.
   Bits 4, 3 and 2 by simple rounding in groups of 32 (output head kept at 4); memory of the last 128, 64 and 32 words plus
   the first; 14, 12 and 8 layers, dropping from the middle; and combinations.
2. Free replay: 24 rows, judge with each version's scores, five folds. Then price each by its bytes, past words and rows.

Limits known beforehand: the rounding is crude, so better methods would keep more; nothing is retrained after layers go; the
prompts are short (answers of at most 160 words), so the memory test is mild; the price is an estimate from one compile.

## Log

- 2026-12-09: framed and approved ("Yes, run it"). Prediction and rule above written before the run.
- 2026-12-09: run (13 versions, about 13 minutes of an A10, my estimate $0.30). The kill rule is not met. Best: 4 bits with a
  memory of the last 128 words, 5.6059 tokens per round, an estimated 28.08 ms, **+12.57% tokens/s** (+10.92 to +14.13) against
  the tiny judge's +9.49%. The 25% chance came in. Share of the 1B's extra help kept: 4 bits 91.2% (predicted 90% or more);
  3 bits 46.6% (predicted 70% or more, wrong); 2 bits none; 12 layers 17.1% and 8 layers none (as predicted); at 4 bits, memory of
  128 words 88.3%, 64 words 81.3%, 32 words 65.8%. What I had wrong: the saving is not in the bits. Four bits with full memory is
  only +4.35%. It is in the memory: on this hardware every row of a pass pays for every past word.
  The memory test is mild: the texts average about 170 words. The price is still an estimate.

<!-- checks
+12.57% = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m128.best.tokens_per_s_gain_pct
+10.92 = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m128.best.lo95
+14.13 = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m128.best.hi95
5.6059 = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m128.tokens_per_round
28.08 = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m128.best.chooser_ms
91.2% = research/branch_judge_20261209/chooser_judge.json :: versions.b4.share_of_help_kept_pct
46.6% = research/branch_judge_20261209/chooser_judge.json :: versions.b3.share_of_help_kept_pct
88.3% = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m128.share_of_help_kept_pct
81.3% = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m64.share_of_help_kept_pct
65.8% = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m32.share_of_help_kept_pct
17.1% = research/branch_judge_20261209/chooser_judge.json :: versions.b4_l12.share_of_help_kept_pct
+4.35% = research/branch_judge_20261209/chooser_judge.json :: versions.b4.best.tokens_per_s_gain_pct
+9.49% = research/branch_judge_20261209/context.json :: arms.all_24.tokens_per_s_gain_vs_ddtree24_pct
-->
- 2026-12-09: the owner approved the free replay ("Yes, run it"). Written before it ran. **The gate:** before each call, a
  small model guesses from the tiny judge's own scores how many more words the chooser (4 bits, 128 words, 63 guesses) would
  win this round. Call it only if that is worth more than its 28.08 ms at the decoder's own speed; the threshold is that
  price, so nothing is tuned. Five folds. **Prediction:** +1 to +2 points of tokens/s over always calling (+12.57%); a
  gate that knew the answer, +5 to +8. **Drop rule:** under 1 point, or a paired 95% interval that reaches zero.
- 2026-12-09: the gate was run and is dropped: +12.16% tokens/s against +12.76% for always calling, -0.61 points (paired -1.4% to
  +0.32%; predicted +1 to +2). No cutoff, chosen after the fact, beats always calling. 49.3% of calls win nothing, and a gate
  that knew which would reach +21.12%, but the tiny judge's scores barely hint at it (correlation 0.177). What I had wrong:
  the tiny judge does not know when it is wrong. (Always calling reads +12.76% here and not +12.57% because the last
  word of an answer needs no call.)

<!-- checks
+12.16% = research/branch_judge_20261209/gate.json :: arms.gate.tokens_per_s_gain_pct
+12.76% = research/branch_judge_20261209/gate.json :: arms.always.tokens_per_s_gain_pct
+21.12% = research/branch_judge_20261209/gate.json :: arms.knows.tokens_per_s_gain_pct
49.3% = research/branch_judge_20261209/gate.json :: calls_that_win_nothing_pct
-0.61 = research/branch_judge_20261209/gate.json :: arms.gate.points_over_always
-1.4% = research/branch_judge_20261209/gate.json :: arms.gate.over_always_ci[0]
+0.32% = research/branch_judge_20261209/gate.json :: arms.gate.over_always_ci[1]
0.177 = research/branch_judge_20261209/gate.json :: guess_against_truth_correlation
-->

- 2026-12-11: the price this card rested on was a formula, and it was too low. Compiled on 2026-12-10, the squeezed 1B's
  64-row pass costs 33.2 ms at a short cache plus its log-softmax, where the formula charged 28.1 (card H39's Log). Scored
  again on the old 80 prompts with that price, a 1B that only ranks gains +10.14% (+8.51 to +11.61) against +10.98% for the
  tiny judge alone, so squeezing a ready-made model does not by itself beat the judge. What still holds from this card: 4
  bits keeps the 1B's help, and a short memory is what makes its pass affordable (53.7 ms with the usual cache). The 1B
  earns its time only when its own guesses join the tree, which is card H39.

<!-- checks
33.2 = research/tree_picker_20261209/h39_price.json :: helper_ms_compiled_64_rows_256_slots
28.1 = research/tree_picker_20261209/h39_price.json :: helper_ms_charged_128_slots
+10.14% = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.gain_pct
+8.51 = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.lo95
+11.61 = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.hi95
+10.98% = research/tree_picker_20261209/rescore.json :: pickers.judge_look.gain_pct
53.7 = research/tree_picker_20261209/h39_price.json :: helper_ms_compiled_64_rows_2048_slots
-->
