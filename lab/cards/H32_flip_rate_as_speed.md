---
id: H32
title: Choose the 4-bit recipe by how rarely it changes the original model's word, because each flip costs a check
idea: The 4-bit model writes, the original model checks
proposed_by: claude
so_far: +11% exact but already published; the looser version lost. You want 4-bit as the final judge
cost: None left
kind: hypothesis
thread: 3 cheaper verification
serves: lossless-gain
status: closed
rank: 3
updated: 2026-12-09
owner:
ceiling: Replay on saved data, 48 prompts, 32 GB/s: +14.57% tokens/s (+8.55 to +20.82) over the unquantized DFlash decoder with the unquantized model's output, using 6-bit inputs; +3.16% with today's inputs. Exploratory, and +2.25% if flips are 2 points more frequent on corrected text.
prediction: Written before any run. On the unquantized model's own answers to the 80 prompts, the 4-bit target with 6-bit inputs picks a different word at 7% to 10% of positions, and the replay with those measured flips gives +3% to +15% over the unquantized DFlash decoder with a 4-bit drafter.
kill_if: The replay with flips measured on the unquantized model's own answers gains under +8% tokens/s. Then close: the saving does not survive its own corrections.
next: Nothing.
prior_art: ml-specqd, trispec-ternary-speculative-decoding-via, hispec-hierarchical-speculative-decoding, qspec, speq
blocked_on:
outcome: no gain
result: The exact checker gains +11.36% at 32 GB/s, but its structure is published (ML-SpecQD). The near-tie version is -2.03% (-7.55 to +3.58) against TriSpec's rule with a 4-bit proxy at the same share of differing words, predicted +5% to +20%, and loses to plain alternation.
learned: Letting near ties through removes the easy half of the fixes but few of the checks' costs, so it buys about the speed of simply using 4-bit for part of the text. Compare any lossy dial with that alternation first.
evidence: research/acceptance_failures_20261209, research/flip_rate_20261209
claims:
---

## Mechanism

The 4-bit target with DFlash writes ahead. When the summed chance of a flip is high, one unquantized pass checks every
unchecked word, fixes the first flip, and verifies a fresh draft tree in the same pass. The output is the unquantized
model's. A check costs about three times a 4-bit pass, so speed is set by how many words survive between flips. That
makes the flip rate of a quantization recipe a speed number. Binding resource: memory traffic of the unquantized pass.
It should fade as bandwidth grows, because the 4-bit passes stop getting faster first.

## Ceiling

research/acceptance_failures_20261209/checker.json: +14.57% (+8.55 to +20.82) with 6-bit inputs, +3.16% with today's
inputs, and +2.25% with 6-bit inputs if flips are 2 points more frequent on corrected text.

<!-- checks
+14.57% = research/acceptance_failures_20261209/checker.json :: arms.T1_tree.gain_pct
+8.55 = research/acceptance_failures_20261209/checker.json :: arms.T1_tree.lo95
+20.82 = research/acceptance_failures_20261209/checker.json :: arms.T1_tree.hi95
+3.16% = research/acceptance_failures_20261209/checker.json :: arms.T0_tree.gain_pct
+2.25% = research/acceptance_failures_20261209/checker.json :: T1_tree_if_2_points_more_flips_gain_pct
-->

## Prior art

Both closest papers are now read (2026-12-09). The exact checker is not new as a structure.

- `ml-specqd` has the same three levels: a small drafter, a 4-bit copy, and the BF16 target checking the copy, argued
  from memory bandwidth, with the same output claimed.
- `trispec-ternary-speculative-decoding-via` has the margin signal, and a target pass over earlier words plus the
  current drafts. It is lossy: in its default form words its proxy accepted are never revised.
- `hispec-hierarchical-speculative-decoding` (still depth abstract; its method section was opened, no second reader)
  already delays an exact check until several provisional words have built up.
- `qspec` and `speq` (read) draft with the target's own low-precision form.

What could still be ours, none of it found in those papers: adding flip risk up across words to time the check, judging
earlier words and rolling back while the same pass verifies a fresh draft tree, comparing 4-bit recipes by measured
flips, and letting a 4-bit word stand only if the original model nearly chose it, which bounds every word. The last
rule is itself known for small drafters (the SpecCascade token rule, seen only as TriSpec's baseline; the paper is not
in the ledger yet). So the claim left is the combination and its price on a memory-bound array, not a new mechanism.

## Plan

1. The flip rate on the unquantized model's own answers (about $1, owner's yes), then the same replay (free).
2. Read the two abstract-only papers (done). 3. The 4-bit copy under TriSpec's rule as a rival (free replay, owner's yes).
4. If ours still wins: compare recipes by flips per millisecond, then a live decoder with a quality score.

## Log

- 2026-12-09: framed from card H30's follow-ups. The first replay overstated the gain by giving the rival an
  unquantized drafter; corrected before recording.
- 2026-12-09: the owner approved the run ("Yes, run it"). Claimed; harness in research/flip_rate_20261209.
- 2026-12-09: run, on 65 of the 80 prompts (the time limit cut the rest, all science and humanities; about $1.50 spent).
  Flips 7.8% of words, inside the predicted 7% to 10%. Gain +11.36% (+7.70 to +15.34), inside the predicted +3% to +15%
  and above the +8% kill line. Not closed, but the interval reaches below the line and 15 prompts are missing.
  Exploratory: letting a word stand when the original model is within half a logit of it passes 3.67% of words and gives
  +26.43% over an equally lenient rival. That is loose acceptance used at the check, see card H09.
- 2026-12-09: ml-specqd and trispec read in full, every kept number confirmed by a second reader. The exact checker's
  structure, the margin trigger and the delayed check are all published. Novelty narrowed to the combination above.
- 2026-12-09: the owner approved the free replay ("Yes, run it"). Written before it ran. **Compared:** our check passing
  near ties within half a logit, against the 4-bit copy under TriSpec's rule, at 32 GB/s, same prompts, drafter and
  prices. TriSpec's rule gets its best margin threshold after the fact, and its ablation that re-checks the current
  round. Words that differ are counted only where the 4-bit copy wrote the word that stayed. **Prediction:** at the same
  share of differing words ours gives +5% to +20% tokens/s. **Drop rule:** drop the near-tie check if the 95% interval of
  that gain reaches zero. **Second test:** plain alternation (the exact check on some words, plain 4-bit on the rest) is
  a floor. The numbers already saved say it beats ours per differing word, so ours must beat it per unit of harm, the
  logits the original model gives up on the words that stay. If it does not, drop.
- 2026-12-09: run, and the drop rule fired. At the same share of differing words (2.93%) ours is -2.03% (-7.55 to +3.58)
  against the 4-bit copy under TriSpec's rule; the prediction of +5% to +20% failed. Plain alternation is ahead of ours
  by more, -7.74%, and so costs nothing to match: running 4-bit DFlash on some words and unquantized DFlash on the rest,
  with no checker, gives 11.22 tokens/s at that share against our 11.289. The second test passed, per logit given up:
  +29.12% over TriSpec's rule and +10.31% over alternation. It does not rescue the idea, because our rule is set by
  that same logit, so the test is not independent. Closed by the rule.

<!-- checks
+11.36% = research/flip_rate_20261209/rescore.json :: main.gain_pct
+7.70 = research/flip_rate_20261209/rescore.json :: main.lo95
+15.34 = research/flip_rate_20261209/rescore.json :: main.hi95
7.8% = research/flip_rate_20261209/rescore.json :: flip_pct
+26.43% = research/flip_rate_20261209/tolerant.json :: ["0.5"]["32"].against_lenient_rival.gain_pct
3.67% = research/flip_rate_20261209/tolerant.json :: ["0.5"].words_let_through_pct
-2.03% = research/flip_rate_20261209/trispec_rule.json :: main.our_gain_pct["0.5"].trispec_at_equal_changed.gain
-7.55 = research/flip_rate_20261209/trispec_rule.json :: main.our_gain_pct["0.5"].trispec_at_equal_changed.lo95
+3.58 = research/flip_rate_20261209/trispec_rule.json :: main.our_gain_pct["0.5"].trispec_at_equal_changed.hi95
-7.74% = research/flip_rate_20261209/trispec_rule.json :: main.our_gain_pct["0.5"].alternate_at_equal_changed.gain
+29.12% = research/flip_rate_20261209/trispec_rule.json :: main.our_gain_pct["0.5"].trispec_at_equal_harm.gain
+10.31% = research/flip_rate_20261209/trispec_rule.json :: main.our_gain_pct["0.5"].alternate_at_equal_harm.gain
2.93% = research/flip_rate_20261209/trispec_rule.json :: main.ours["0.5"].changed_pct
11.289 = research/flip_rate_20261209/trispec_rule.json :: main.ours["0.5"].tokens_per_s
11.22 = research/flip_rate_20261209/trispec_rule.json :: main.no_checker_mix_tokens_per_s_at_equal_changed["0.5"]
-->
