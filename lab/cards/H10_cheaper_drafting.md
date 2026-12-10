---
id: H10
title: Cheaper drafting: the 16% of a round that is not verification
idea: Make the drafter cheaper with smaller parts and reuse
proposed_by: claude
so_far: +4.4% at best, too uncertain to keep
cost: None left
kind: hypothesis
thread: drafting
serves: lossless-gain
status: closed
rank: 5
updated: 2026-12-01
owner:
ceiling: Free drafting would give 4.01x from 3.36x, +19.3% (CLAIMS.md section F). The drafter pass is 31.48 ms; in its compile the 128k-entry output head is 8.73 ms and the five layers' FFN streams 12.88 ms. A 16k-token head shortlist plus half the FFN neurons would save about 13.9 ms, +7.7% at unchanged acceptance (research/draft_economy_20261201/anatomy.json).
prediction: Written before any run, NF4, 24 rows, the 80 saved prompts with five folds. (a) Forecast rows, 3 preselected (end node, correction) pairs chosen by draft probability, cover under 20% of rounds, and no version reaches +5% because 40 extra rows cost more than a drafter pass. (b) Reusing the previous block's remaining positions instead of redrafting commits 1.5 to 2.2 tokens in the reused round against the 3.71 it needs; a confidence-gated version gains under +2%. (c) A 16k-token head shortlist built from frequent draft candidates on other prompts plus the tokens already seen in this answer's lists loses under 1.5% of tokens per round and is worth +2.5% to +3.5% tokens/s. (d) Half the drafter's FFN neurons, gate-chosen, lose under 3% of tokens per round, worth +1% to +3%.
kill_if: Each mechanism closes on its own number: (a) coverage under 30% of rounds at 3 pairs; (b) under 3.0 tokens in the reused round with no gate that reaches +3%; (c) more than 3% of tokens per round lost at 16k tokens; (d) more than 5% lost at half the neurons. The card closes with no gain if what survives adds up to under +5% tokens/s on held-out folds.
next: Nothing. Reopen if the two fetch features exist on a member of the hardware family, or if a source of the correction token appears before verification ends.
prior_art: fr-spec, token-recycling, tidar, in-call-kv-repair, glimpse, dflash, pearl, cats-contextually-aware-thresholding, deja-vu-contextual-sparsity
outcome: no gain
result: What survives adds up to +4.43% tokens/s (+3.09 to +5.95) on the 16 test prompts, but that is a second look after a change (validation tier), the interval crosses the +5% the kill rule needs, and choosing neurons and tokens is not charged; the card closes on the point estimate and on the two fetch features the chip lacks. By mechanism: (a) 5.6% of rounds covered by 3 pairs (under 20% predicted); (b) 1.693 tokens in a reused round, each block reused until its slots run out, against 3.641 needed (1.5 to 2.2 predicted); (c) -9.42% of tokens per round at 16k tokens (under 1.5% lost predicted: wrong); (d) half the drafter FFN neurons: +0.00% and -1.64% tokens per round in two runs, priced +2.25% and +0.58% (under 3% lost and +1% to +3% predicted); (e) the head previewed through 512 directions with 1,024 exact tokens per slot: -0.21% and +3.39% (run 1), -0.41% and +3.51% (run 2).
learned: A tree built from an old block's leftover slots, reused until the block runs out, commits 1.7 tokens a round against 4.3 for a fresh pass, which counts against preparing the next draft before the correction token is known (overlapped drafting itself was not tested). The drafter keeps most of its acceptance when half of each FFN is chosen from the current block (the CATS rule), but the drafter pass is too small a share of the round for its savings to clear 5% with confidence.
evidence: research/draft_economy_20261201
claims: CLAIMS.md C
---

On the reference system drafting is 31.5 ms of a 194.8 ms round; free drafting would give 4.01x from 3.36x
(CLAIMS.md section F). A 32k draft vocabulary was tried and lost more acceptance than it saved
(CLAIMS.md section C).

## Can some verifier rows supply the next draft?

One candidate would preselect a few possible next roots before the current target call. Forecast rows would
see their guessed prefix through an ancestor mask and share the verifier's frozen target matrices. A small
trained readout would propose the next block from each forecast. Reuse a forecast only when its parent
path **and** correction token match the actual commit. Otherwise pay for DFlash. The forecast is a proposal
and subsequent tokens still require normal target verification. TiDAR already co-schedules forecasting and
verification with a jointly trained model. This variant must justify the restriction to a frozen target.
The earlier [spare-row](../../research2/specmquant_20260929/experiments/spare_rows/README.md) and
[future-feature](../../research2/specmquant_20260929/experiments/future_features/README.md) failures are controls.

### What the extra rows must earn

Llama-3.1-8B-Instruct, NF4/INT6, 32 GB/s, 64×64, 1K prefix, Voyager `db08440`. The original
16-prompt development replay yielded 4.4247 tokens/round, or 22.714 tokens/s with 24 rows.
For +20% the target rate on these prompts is **27.26 tokens/s**. The full-depth width includes the
root, checks and any forecast rows. Each column grants the indicated share of DFlash cost saved, with
zero cost for the forecast readout or movement. Values are the required committed tokens per round.

| Full-depth rows | Pay for every draft | Avoid half the draft cost | Avoid all draft cost |
|---:|---:|---:|---:|
| 32 | 5.48 | 5.06 | 4.63 |
| 64 | 6.25 | 5.82 | 5.40 |

At 64 rows the target alone costs **197.95 ms**, exceeding today's **194.80 ms** complete 24-row round.
Filling the array and making drafting free would still require a larger yield. A useful first screen
would grant a perfect forecast **only after a correctly guessed root**, using a tree chosen without future
tokens. Compute its optimistic throughput including fallback and lost ordinary branches. Compare tuned
24 rows, ordinary trees at equal width, and repurposed rows at that width. Stop if even this bound misses
the target. If it passes, vary memory bandwidth with the same accepted paths to expose the hardware effect.
The coverage, learned forecast quality and extra work are all unknown.

<!-- checks
hg_y: 4.4247 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> tokens_per_step
22.714 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> tok_s
hg_base: 194.80 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> step_ms
hg_d: _ = research/fig2_sphinx_calibrated_20261103/runs_bw32/dflash_block_nf4_b13_c5/summary.json :: latency_ms
hg_v32: _ = research/fig2_sphinx_calibrated_20261103/runs_bw32/target_nf4_n32_r256/summary.json :: extrapolated_full_model_ms
hg_v64: 197.95 = research/fig2_sphinx_calibrated_20261103/runs_bw32/target_nf4_n64_r256/summary.json :: extrapolated_full_model_ms
hg_goal: 27.26 = calc :: 1200 * hg_y / hg_base
5.48 = calc :: hg_goal * (hg_v32 + hg_d) / 1000
5.06 = calc :: hg_goal * (hg_v32 + hg_d / 2) / 1000
4.63 = calc :: hg_goal * hg_v32 / 1000
6.25 = calc :: hg_goal * (hg_v64 + hg_d) / 1000
5.82 = calc :: hg_goal * (hg_v64 + hg_d / 2) / 1000
5.40 = calc :: hg_goal * hg_v64 / 1000
-->

## Mechanism

Four ways to pay less for drafting; each moves the `draft ms` term or removes whole drafter passes.

- **(a) Forecast rows** (above): spare verifier rows supply the next draft for preselected outcomes.
- **(b) Reuse instead of redraft**: after a correction, build the next tree from the previous block's
  remaining positions and skip the 31.48 ms drafter pass for that round. The drafter scores positions
  independently, so those positions never depended on the path; they only lack the correction token.
- **(c) Head shortlist**: the drafter does not need exact logits. Its pass over the 128k-entry output
  head is 8.73 ms, 27.7% of the pass. Score a shortlist instead: tokens frequent in draft lists on other
  prompts, plus tokens already seen in this answer's candidate lists and prompt. A crude shortlist (lowest
  token ids) lost 11 to 14% of acceptance at 32k (CLAIMS.md section C); a context-aware one is untested.
- **(d) Thin drafter FFN**: the five drafter layers' FFN projections stream 12.88 ms, 40.9% of the pass.
  Keep only the neurons with a large gate activation. Drafter errors cost acceptance, never correctness.

Binding resource: weight traffic of the drafter pass (841 MB per round). (c) and (d) relieve it directly;
(a) and (b) remove passes. (c) needs the head stored so that a token subset can be fetched; (d) needs a
per-neuron fetch, as card H13 does: both are hypothetical controller features.

## Ceiling

`research/draft_economy_20261201/anatomy.py` reads the saved drafter compile's kernel list
(`runs_bw32/dflash_block_nf4_b13_c5/operations.json`) and groups the weight-streaming kernels by size.

## Prior art

- `fr-spec` (abstract): a frequency-ranked draft vocabulary. `token-recycling` (abstract): drafts built
  from candidate tokens of earlier steps, with no training. Neither is read in full yet.
- `tidar`, `in-call-kv-repair`, `glimpse`, `pearl`: second roles for rows and overlapped drafting, covered in
  CLAIMS.md under "What a second row role buys on Sphinx".
- `dflash` (read): the drafter itself.

## Plan

1. Free: the anatomy and the three offline replays, five folds, baseline scored in the same script.
2. One Modal run for (d): the drafter re-run with thinned FFNs along the replay path on validation prompts,
   and the prompt token ids for (c).
3. Only what survives: a combined replay on the test folds, scored once.

## Log

- 2026-12-01: forecast-row arithmetic added (earlier session).
- 2026-12-01: framed with four mechanisms and a prediction for each, before the offline replays.
- 2026-12-01: rung 1 ran (free, CPU, 80 prompts, NF4, 24 rows, oracle replay; `research/draft_economy_20261201/replays.py`).
  (a) Forecast rows. Predicted under 20% coverage at 3 pairs; observed 5.6% (and 31.3% at 24 pairs). Even
  granting a covered round a free, full-quality draft, every row count priced is a loss. Killed by its rule.
  (b) Reuse instead of redraft. Predicted 1.5 to 2.2 tokens in a reused round; observed 1.693 against the
  3.641 it needs. The best confidence gate chosen out of fold reuses almost nothing and gains -0.00%
  (interval -0.11 to +0.09). Killed by its rule.
  (c) Head shortlist from a frequency table. Predicted under 1.5% of tokens per round lost at 16k tokens;
  observed -9.42%, and -4.00% at 32k, so the saved head time does not pay (-5.72% and -0.65% tokens/s).
  Killed by its rule, and my prediction was wrong by a wide margin: a missing token anywhere on the accepted
  path ends the round, so a few percent of missing tokens cost as much as the head saves. Caveats: the table
  was counted on 64 prompts' saved lists, and prompt tokens were not added.
  Still open: (d) thin drafter FFN, and a new variant of (c) that cannot drop a likely token by
  construction, written next.
- 2026-12-01: new mechanism (e), prediction written before any run. **Low-rank preview of the head.** Stream a
  rank-r factor of the output head for all 128k tokens (r = 256 is 6.3% of the head's weights), take each
  slot's best N tokens under that preview, and fetch exact head rows only for those. Unlike a frequency
  table, the preview is computed from this slot's own hidden state. Prediction: with r = 256 and N = 1024 the
  exact top-10 candidates are inside the preview's top N for 97% or more of slots on validation prompts, and
  the replay loses under 1% of tokens per round; priced, the drafter head falls to about a fifth and the
  round gains +3% to +4%. Kill rule: under 90% of exact top-10 candidates recovered at r = 256, N = 1024, or
  more than 2% of tokens per round lost. Needs the head matrix and drafter states, so it rides in the Modal
  run for (d).

<!-- checks
5.6% = research/draft_economy_20261201/forecast.csv :: where pairs=3, rows_per_forecast=4 -> coverage_of_rounds * 100
31.3% = research/draft_economy_20261201/forecast.csv :: where pairs=24, rows_per_forecast=4 -> coverage_of_rounds * 100
1.693 = research/draft_economy_20261201/reuse.csv :: where gate_expected_drafts=0.0 -> tokens_per_reused_round
3.641 = research/draft_economy_20261201/replays.json :: reuse.break_even_tokens_in_a_reused_round
-0.00% = research/draft_economy_20261201/replays.json :: reuse.out_of_fold_gain_pct
-0.11 = research/draft_economy_20261201/replays.json :: reuse.out_of_fold_lo95
+0.09 = research/draft_economy_20261201/replays.json :: reuse.out_of_fold_hi95
-9.42% = research/draft_economy_20261201/shortlist.csv :: where frequent_tokens=16000 -> tokens_per_round_change_pct
-4.00% = research/draft_economy_20261201/shortlist.csv :: where frequent_tokens=32000 -> tokens_per_round_change_pct
-5.72% = research/draft_economy_20261201/shortlist.csv :: where frequent_tokens=16000 -> gain_pct
-0.65% = research/draft_economy_20261201/shortlist.csv :: where frequent_tokens=32000 -> gain_pct
-->
- 2026-12-01: one Modal run for (d) and (e) on 8 validation and 16 test prompts, then a second for the two
  together. (d) Predicted under 3% of tokens per round lost at half the neurons and +1% to +3%; observed on
  validation -0.34% and +1.91%, on test +0.00% and +2.25%. Every single drafter layer matters: removing any one
  FFN or attention output changes tokens per round by -9.68% or worse. (e) Predicted 97% of the exact
  top 10 kept at 256 directions and 1,024 tokens, under 1% of tokens lost, +3% to +4%; observed on validation
  93.94% kept, -1.34% and +2.52%, so the kill rule (under 90% kept or over 2% lost) is not met but my
  prediction was optimistic. With 512 directions: 97.83% kept, -0.34%, +3.25% on validation and +3.39% on
  test. Together, with the head rows measured: +4.57% on validation, +4.43% on test (+3.09 to +5.95).
  That is under the +5% this card needs. Closed, no gain; the +4.43% stays here and does not go to CLAIMS.md A.

<!-- checks
+1.91% = research/draft_economy_20261201/drafter.csv :: where split=validation, variant=gate@0.5 -> gain_pct
+2.25% = research/draft_economy_20261201/drafter.csv :: where split=test, variant=gate@0.5 -> gain_pct
-9.68% = research/draft_economy_20261201/drafter.csv :: where split=test, variant=noattn 4 -> tokens_per_round_change_pct
93.94% = research/draft_economy_20261201/drafter.csv :: where split=validation, variant=preview inputs/256/1024 -> exact_top10_kept_pct
+2.52% = research/draft_economy_20261201/drafter.csv :: where split=validation, variant=preview inputs/256/1024 -> gain_pct
97.83% = research/draft_economy_20261201/drafter.csv :: where split=validation, variant=preview inputs/512/1024 -> exact_top10_kept_pct
+3.25% = research/draft_economy_20261201/drafter.csv :: where split=validation, variant=preview inputs/512/1024 -> gain_pct
+3.39% = research/draft_economy_20261201/drafter.csv :: where split=test, variant=preview inputs/512/1024 -> gain_pct
+4.57% = research/draft_economy_20261201/drafter_combo.csv :: where split=validation, variant=gate@0.5 + preview inputs/512/1024 -> gain_pct
+4.43% = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> gain_pct
+3.09 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> gain_lo95
+5.95 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> gain_hi95
-->
- 2026-12-01: independent audit (six lenses; 22 objections upheld, all about wording, labels and what was
  charged). Fixed in the README, in the result and learned lines above and in CLAIMS.md section C: the
  combined +4.43% is a second look at the test prompts (validation tier) and does not resolve the 5% line;
  (d) is quoted from both runs; the prices charge no selection work; the reuse number describes blocks
  reused until they run out and does not rule out overlapped drafting. Prediction and kill rule unchanged.
- 2026-12-01: one more CPU replay after the audit (`reuse_depth.py`): the first reuse after a fresh pass, one
  correction token missing, commits 1.969 tokens per round, the second 1.711, later ones 1.567; reusing once
  after every pass prices at -19.04%. The learned line's "1.7 tokens" is the mix of all depths.

<!-- checks
1.969 = research/draft_economy_20261201/reuse_depth.json :: policies.reuse_once.tokens_per_reused_round_by_depth["1"].tokens_per_round
1.711 = research/draft_economy_20261201/reuse_depth.json :: policies.reuse_until_empty.tokens_per_reused_round_by_depth["2"].tokens_per_round
1.567 = research/draft_economy_20261201/reuse_depth.json :: policies.reuse_until_empty.tokens_per_reused_round_by_depth["3"].tokens_per_round
-19.04% = research/draft_economy_20261201/reuse_depth.json :: policies.reuse_once.gain_pct
-->
- 2026-12-08: recorded from the 2026-12-01 idea panel. "Choose the drafter's FFN neurons before fetching any FFN weights" (a preview of gate and up) is worth at most about +1 to +2 points over the measured gate-chosen half, by both critics' arithmetic on drafter_per_prompt.csv; not run. Forecast rows and stale reuse (panel ideas I17, I18) were judged dead by the critics, as this card found.
