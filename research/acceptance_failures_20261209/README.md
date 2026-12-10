# Why drafts fail, unquantized against 4-bit, and what can be predicted (2026-12-09, cards H30 and H32)

The readable version with charts is [report.html](report.html).

**Question.** What makes an accepted path stop, how often, does 4-bit change that, can the failures or the accuracy
loss be predicted, and does predicting them help?

**Answer.**

1. **Same failures, slightly more of them.** 21.23 failures per 100 tokens unquantized and 22.27 at 4 bits, a difference
   of +1.04 (+0.38 to +1.68). The mix barely moves: the right token was ranked 1st (2.46 and 2.41 per 100), 2nd or 3rd
   (5.40 and 5.65), 4th to 10th (6.72 and 6.66), 11th to 32nd (4.04 and 4.62), or unlisted (2.62 and 2.92).
2. **Flips are predictable.** The 4-bit target differs from the unquantized one at 10.39% of tokens. Its own top-two margin
   predicts this with an area under the curve of 0.9167; the drafter's confidence alone gives 0.833. Flagging a fifth
   of tokens catches 79.32% of flips. 65.6% of tokens have a margin of 2 or more, and 0.47% of those flip.
3. **Prediction alone buys nothing.** Sizing each tree by confidence changes tokens/s by -0.57%. A 4-bit decoder with the
   unquantized model checking at high risk gives -11.55% against the unquantized DFlash decoder.
4. **Fewer flips make it pay (exploratory).** With 6-bit inputs (7.98% flips) and a draft tree riding in the check pass, the
   replay gives +14.57% (+8.55 to +20.82) with the unquantized model's output; with today's inputs +3.16%. If flips
   are 2 points more frequent on corrected text, it falls to +2.25%.

<!-- checks
21.23 = research/acceptance_failures_20261209/classify.json :: bf16.all_failures_per_100_words
22.27 = research/acceptance_failures_20261209/classify.json :: nf4.all_failures_per_100_words
+1.04 = research/acceptance_failures_20261209/classify.json :: four_bit_minus_original_failures_per_100_words.all.diff
+0.38 = research/acceptance_failures_20261209/classify.json :: four_bit_minus_original_failures_per_100_words.all.lo95
+1.68 = research/acceptance_failures_20261209/classify.json :: four_bit_minus_original_failures_per_100_words.all.hi95
10.39% = research/acceptance_failures_20261209/predict.json :: flip_pct
0.9167 = research/acceptance_failures_20261209/predict.json :: flip_prediction["4-bit margin only"].auc
0.833 = research/acceptance_failures_20261209/predict.json :: flip_prediction["drafter only (before the 4-bit model runs)"].auc
79.32% = research/acceptance_failures_20261209/predict.json :: flip_prediction["4-bit margin only"].caught_pct_flagging_20
65.6% = research/acceptance_failures_20261209/report.json :: words_with_margin_over_2_pct
0.47% = research/acceptance_failures_20261209/report.json :: flip_pct_with_margin_over_2
-0.57% = research/acceptance_failures_20261209/predict.json :: tree_by_confidence["tree sized by confidence"].gain_pct
-11.55% = research/acceptance_failures_20261209/checker.json :: arms.T0.gain_pct
7.98% = research/acceptance_failures_20261209/extra.json :: checker_by_target.T1_48_prompts.flip_pct
+3.16% = research/acceptance_failures_20261209/checker.json :: arms.T0_tree.gain_pct
+2.25% = research/acceptance_failures_20261209/checker.json :: T1_tree_if_2_points_more_flips_gain_pct
+14.57% = research/acceptance_failures_20261209/checker.json :: arms.T1_tree.gain_pct
+8.55 = research/acceptance_failures_20261209/checker.json :: arms.T1_tree.lo95
+20.82 = research/acceptance_failures_20261209/checker.json :: arms.T1_tree.hi95
-->

**Basis.** Llama-3.1-8B-Instruct, DFlash + DDTree at 24 rows, oracle replay. Point 1: 80 MT-Bench first turns, each
target's own answer. Points 2 to 4: the 48 prompts of research/target_input_bits_20261201. Prices: lab/price.py, 32 GB/s,
db08440.

**Limits.** The two targets wrote different answers, so point 1 compares texts as well as targets. Flips are recorded on
the 4-bit target's own text. Point 4 was designed after seeing the data (settings chosen on held-out folds); it ignores
the memory for two models; the rival gets the 4-bit drafter at no loss of acceptance. `predict.json` prices its
checker against a weaker rival (an unquantized drafter); use `checker.json`.

**Reproduce.** `OMP_NUM_THREADS=1 python research/acceptance_failures_20261209/classify.py`, then `predict.py`, `checker.py`, `extra.py`, `report.py` (under a
minute in all).
