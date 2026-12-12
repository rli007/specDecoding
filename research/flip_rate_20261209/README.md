# How often 4-bit changes the original model's word, and what checking it buys (2026-12-09, card H32)

**Question.** Along the unquantized model's own answers, how often does the 4-bit target (6-bit inputs) choose a different
word, and does "4-bit writes, the original checks at high risk" still beat the unquantized DFlash decoder?

**Answer.** It flips 7.8% of words (6.83 to 8.86). The replay gains +11.36% tokens/s (+7.70 to +15.34) at 32 GB/s with
the unquantized model's output: above the card's +8% kill line, with an interval that reaches just below it. It loses
at 64 GB/s, -6.9%. **The run covers 65 of 80 prompts**: its time limit cut off all the humanities and half the science.

Exploratory: at 47.05% of flips the unquantized model's own choice is within half a logit of the 4-bit word. If the check
lets those words stand (3.67% of all words), the replay gains +30.98% over the exact rival and +26.43% over a rival
allowed the same leniency. At 64 GB/s that is +2.31%. That output is no longer the unquantized model's, and its quality
is unmeasured.

<!-- checks
+11.36% = research/flip_rate_20261209/rescore.json :: main.gain_pct
+7.70 = research/flip_rate_20261209/rescore.json :: main.lo95
+15.34 = research/flip_rate_20261209/rescore.json :: main.hi95
7.8% = research/flip_rate_20261209/rescore.json :: flip_pct
6.83 = research/flip_rate_20261209/rescore.json :: flip_lo95
8.86 = research/flip_rate_20261209/rescore.json :: flip_hi95
-6.9% = research/flip_rate_20261209/rescore.json :: main_64_gb_s.gain_pct
47.05% = research/flip_rate_20261209/rescore.json :: flips_where_original_nearly_tied_pct
+26.43% = research/flip_rate_20261209/tolerant.json :: ["0.5"]["32"].against_lenient_rival.gain_pct
3.67% = research/flip_rate_20261209/tolerant.json :: ["0.5"].words_let_through_pct
+30.98% = research/flip_rate_20261209/tolerant.json :: ["0.5"]["32"].gain_pct
+2.31% = research/flip_rate_20261209/tolerant.json :: ["0.5"]["64"].against_lenient_rival.gain_pct
-->

**Against TriSpec's rule (same day, `trispec_rule.py`).** Near ties do not earn their place. With our check passing words
within half a logit, 2.93% of words differ and the replay gives 11.289 tokens/s. The 4-bit copy under TriSpec's rule
(call the original only at low-margin words, never go back) is as fast at that share: ours is -2.03% (-7.55 to +3.58),
so card H32's drop rule fired. Two ordinary decoders with no checker, 4-bit DFlash for some words and unquantized DFlash
for the rest, reach 11.22. Measured instead by the logits the original gives up on those words, ours leads by +29.12%
over TriSpec's rule and +10.31% over alternating the exact check with plain 4-bit, but that is the quantity our rule is
set by. The 3.67% above counts every near-tie flip; 2.93% counts only those the 4-bit copy actually wrote. TriSpec's
threshold was picked after the fact, on logit margins instead of its probability margins, which favours it.

<!-- checks
-2.03% = research/flip_rate_20261209/trispec_rule.json :: main.our_gain_pct["0.5"].trispec_at_equal_changed.gain
-7.55 = research/flip_rate_20261209/trispec_rule.json :: main.our_gain_pct["0.5"].trispec_at_equal_changed.lo95
+3.58 = research/flip_rate_20261209/trispec_rule.json :: main.our_gain_pct["0.5"].trispec_at_equal_changed.hi95
+29.12% = research/flip_rate_20261209/trispec_rule.json :: main.our_gain_pct["0.5"].trispec_at_equal_harm.gain
+10.31% = research/flip_rate_20261209/trispec_rule.json :: main.our_gain_pct["0.5"].alternate_at_equal_harm.gain
2.93% = research/flip_rate_20261209/trispec_rule.json :: main.ours["0.5"].changed_pct
11.289 = research/flip_rate_20261209/trispec_rule.json :: main.ours["0.5"].tokens_per_s
11.22 = research/flip_rate_20261209/trispec_rule.json :: main.no_checker_mix_tokens_per_s_at_equal_changed["0.5"]
-->

**Basis.** Llama-3.1-8B-Instruct, MT-Bench first turns 81 to 145, 9,123 words. Measured on one A100: the 4-bit choice one
word at a time, DFlash lists from the 4-bit features, and the unquantized model's scores. Prices: lab/price.py, NF4 and
BF16, db08440. Rival: unquantized DFlash + DDTree with the same 4-bit drafter. Cost: about $1.50 with the smoke test.

**Limits.** A replay, not a decoder. Memory for both models is not charged. After a flip the length of the unchecked
window uses margins on the unquantized text. Counted against the unquantized model's own re-evaluation of its answers,
which disagrees with itself at 1.3% of words, the gain is +8.69% (+5.68 to +11.81). The lenient rival's text after a
passed word is assumed unchanged, which probably understates it: live EAGLE-3 runs gained more from loose acceptance
(CLAIMS.md A12).

<!-- checks
1.3% = research/flip_rate_20261209/rescore.json :: full_model_disagrees_with_its_saved_answer_pct
+8.69% = research/flip_rate_20261209/rescore.json :: main_against_reevaluation.gain_pct
+5.68 = research/flip_rate_20261209/rescore.json :: main_against_reevaluation.lo95
+11.81 = research/flip_rate_20261209/rescore.json :: main_against_reevaluation.hi95
-->

**Reproduce.** `MODAL_PROFILE=ryan10035869 modal run --env main research/flip_rate_20261209/modal_flips.py` (about $1.40), then
`modal volume get --env main specdecoding-results flip_rate_20261209/lists run_logs/flip_rate_20261209/`, then
`OMP_NUM_THREADS=1 python research/flip_rate_20261209/rescore.py` and `tolerant.py` (a minute each), and `trispec_rule.py`.
