---
id: H18
title: Give the target's linear layers 6-bit inputs instead of 16 levels
idea: Give the 4-bit model finer (6-bit) inputs
proposed_by: claude
so_far: Steadier answers, no clear speed gain
cost: A few GPU-hours, after a question
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: parked
rank: 3
updated: 2026-12-01
owner:
ceiling: Closing the whole acceptance gap between the quantized pair and the BF16 pair would be +4.6% tokens per round at 24 rows and +5.6% at 64 rows (80 prompts, oracle replay). That gap has three sources nobody has separated (NF4 weights, the target's 16-level linear inputs, the drafter's own quantization); this card touches only the second.
prediction: Written before any compile or run. (1) Cost: with the compiler's config for 6-bit inputs everywhere (`mxlut4_int6_e5m3_a_int6`) the 24-row pass grows by 0.2 to 0.8 ms on 163.32 ms and the plain step by under 0.1 ms. (2) Acceptance: on the 40 test prompts, paired, oracle replay at 24 rows with the unchanged drafter, tokens per round rise +1.0% to +3.5%. (3) Noise: the share of repeated decode steps whose choice changes when the step is evaluated as 32 identical rows falls from about 6% to under 4%, and the mean divergence from the BF16 target falls by at least 30%. (4) Priced with the compiled cost: +1% to +3% tokens/s.
kill_if: On the 40 test prompts tokens per round at 24 rows rise by under 2% and the share of batched repeated steps whose choice changes does not fall by at least a third. Then 16 levels are enough and the card closes.
next: Nothing to run until the question in blocked_on is answered. If the answer is yes: regenerate the 80 saved references and drafter lists under 6-bit linear inputs (a few GPU-hours, lists for 48 prompts are already on the results volume) and judge both targets' answers against BF16.
prior_art: qspec, specmquant, quantize-target-quantize-drafter, quasar, li-2610-03228, llm-42
blocked_on: The owner and the hardware mentors (Priyanka, Jeffrey). Should the reference target read 6-bit linear inputs, as the drafter already does? Why are the target's linear inputs 16-level today (activation storage, the array's input format, or only the first config that was tried)? The measured trade is in the Log.
---

## Mechanism

The reference target is called NF4/INT6, but its linear layers read their inputs through the same 16-level
NormalFloat table as the weights. Its compile config is `mxlut4_int6_e5m3_attn_head_int6`: only the
attention operands and the output head's input are 6-bit. The drafter's linear layers already read 6-bit
inputs (`mxlut4_int6_e5m3_a_int6`). The simulation matches: `tools/future_feature_probe.py` installs
`nf4_6` on the target's linear inputs and `int6` on the drafter's.

On this hardware a pass is set by the weight stream, 64 weights per cycle. Activations are a small part of
memory traffic: 24,648,936 of the 399,450,120 bytes read in the saved 24-row one-layer compile. So 6-bit
linear inputs should cost a fraction of a millisecond per pass, and could buy three things:

1. **Tokens per round**, if part of the acceptance lost to quantization comes from the target's coarse inputs.
2. **A quieter target.** The 16-level grid is what turns last-bit differences between batch shapes into
   flipped tokens (CLAIMS.md B2). A 64-level grid has steps about four times smaller.
3. **A target closer to the unquantized model**, which is what the drafter was trained against.

Term moved in `speedup = tokens per round x plain ms / (verify ms + draft ms)`: tokens per round rises,
verify ms rises slightly. The binding resource, the weight stream, is untouched. The target's output
changes, so any gain is lossless against the re-based target, not against today's; the comparison with
BF16 says whether the re-based target is a better or a worse copy of the original model.

<!-- checks
24,648,936 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/summary.json :: dram_activation_bytes
399,450,120 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/summary.json :: dram_read_bytes
-->

## Ceiling

At 24 rows on the 80 prompts the quantized pair commits 4.343 tokens per round and the BF16 pair 4.542
(+4.6%); at 64 rows 4.705 and 4.967 (+5.6%). Both the target and the drafter change between those rows, so
this is the ceiling for every quantization fix together.

<!-- checks
n24: 4.343 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=ddtree_24 -> tokens_per_round
b24: 4.542 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=bf16, split=all80, selection=ddtree_24 -> tokens_per_round
+4.6% = calc :: 100 * (b24 / n24 - 1)
n64: 4.705 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=ddtree_64 -> tokens_per_round
b64: 4.967 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=bf16, split=all80, selection=ddtree_64 -> tokens_per_round
+5.6% = calc :: 100 * (b64 / n64 - 1)
-->

## Prior art

Most published quantized targets for speculative decoding keep 16-bit activations:
`quantize-target-quantize-drafter` (read) serves its INT4 target in W4A16 format. `quasar` (read) verifies
with W8A8. `specmquant` (read) ran EAGLE-2 on W4A16 and W4A8 targets (Section 3.1, Figure 2): the closest
published analogue to this card's two arms, though on a GPU and measured as speedup. `qspec` (read) drafts
with 4-bit activations and verifies with 16-bit activations on the same 4-bit weights. In the parts read,
none prices activation bits on a weight-stream-bound accelerator, and none varies a target's activation
precision with its weights fixed while measuring a separately trained drafter's acceptance. `li-2610-03228` and `llm-42`
(abstract depth) concern reproducible outputs under batching, the noise side of this card.

## Plan

1. Compile the 6-bit-input target at 1, 24, 32 and 64 rows; the 16-level controls at 2,048 slots are in
   `research/attention_slots_20261201/runs` and in `lab/price.py`.
2. One GPU run. Target arms: T0 (today's 16-level linear inputs), T1 (6-bit linear inputs), T2 (no
   activation quantization at all, a diagnostic, on the 16 prompts with ids ending 0 or 5). Drafter arms:
   D0 (today's) and D1 (unquantized drafter body, a diagnostic for the drafter's share of the gap). For
   every prompt and target arm: the arm's own greedy answer one row per call, drafter lists at every
   offset, DDTree replay at 24, 32 and 64 rows, repeated-step probes (the same step as 32 identical rows),
   divergence from the BF16 target on the arm's own answer, and the live packed decoder against the arm's
   sequential answer.
3. Price with the compiled costs: `lab/price.py` for the reference, plus the compiled difference for T1.

Nothing is fitted or selected. Headline: the 40 test prompts (ids ending 0, 2, 6, 7, 9). The 8 validation
prompts (ids ending 5) are reported beside them as a check.

## Log

- 2026-12-01: framed from idea I07 of the idea panel (quantization lens), after checking the compiler's
  config table and the simulation's `install` calls by hand. Prediction and kill rule written before the
  first compile.
- 2026-12-01: four compiles done (one at a time, single thread). Against prediction (1): the 24-row pass
  grows by 0.42 ms (0.2 to 0.8 predicted), the plain step by 0.017 ms (under 0.1 predicted); 32 rows
  +0.56 ms, 64 rows +1.11 ms. An extra row costs 0.883 ms instead of 0.866.
- 2026-12-01: one-prompt smoke run of the GPU script (prompt 85, all three target arms). Self-checks pass:
  under the T0 rule the switchable target gives bit-identical logits to the installed one, and the
  drafter's own quantization stays live. One prompt is not evidence; the full run (48 prompts, three
  A100 containers) was started with the same code.

<!-- checks
0.42 = research/target_input_bits_20261201/cost.json :: by_rows["24"].added_ms ~ 0.005
0.017 = research/target_input_bits_20261201/cost.json :: by_rows["1"].added_ms ~ 0.0005
+0.56 = research/target_input_bits_20261201/cost.json :: by_rows["32"].added_ms ~ 0.005
+1.11 = research/target_input_bits_20261201/cost.json :: by_rows["64"].added_ms ~ 0.005
0.883 = research/target_input_bits_20261201/cost.json :: ms_per_extra_row_24_to_64["6bit_inputs"] ~ 0.0005
0.866 = research/target_input_bits_20261201/cost.json :: ms_per_extra_row_24_to_64.reference ~ 0.0005
-->
- 2026-12-01: full run done (48 prompts, three A100 containers, about $2.10). The 40 test prompts were scored
  once. Against the prediction: tokens per round at 24 rows +1.10% (-1.83 to +4.28; +1.0% to +3.5%
  predicted, so the point is inside the range and the interval includes zero); batched-step flips 6.24% to
  2.37% (under 4% predicted); distance to the BF16 target down 41.6% (at least 30% predicted); priced
  +0.88% tokens/s (-2.05 to +4.05; +1% to +3% predicted, so below the range). The kill rule needed a token
  gain under 2% and flips falling by less than a third; flips fell by 62.0%, so it is not met.
  With no activation quantization at all (16 prompts) flips are 0.64% and the live decoder gives the
  sequential answer on 9 of those prompts, against 0 for today's target. Unquantizing the drafter's own
  layers moves tokens per round by +0.31% (-0.51 to +1.19): idea I12 of the panel (regroup the drafter's
  scale blocks) has nothing to recover.
  Parked: as a speed method there is nothing to claim; as a change to what is quantized it is a cheap gain
  in reproducibility and fidelity, and adopting it changes the reference target, which is the owner's call.
  What I had wrong: I expected the coarse inputs to explain a good part of the acceptance gap to BF16.
  They explain most of the batch-shape noise instead; the acceptance gap follows the 4-bit weights.

<!-- checks
+1.10% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_round_gain_pct
-1.83 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.gain_lo95
+4.28 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.gain_hi95
6.24% = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.batched_flip_pct
2.37% = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.batched_flip_pct
41.6% = research/target_input_bits_20261201/summary.json :: by_set.test40.kl_to_bf16_reduction_pct
+0.88% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_s_gain_pct
-2.05 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_s_gain_lo95
+4.05 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_s_gain_hi95
62.0% = research/target_input_bits_20261201/summary.json :: by_set.test40.flip_share_reduction_pct
0.64% = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.noise.T2.batched_flip_pct
9 = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.noise.T2.packed_same_as_sequential
+0.31% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.tokens_per_round_gain_pct
-0.51 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.gain_lo95
+1.19 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.gain_hi95
2.10 = research/target_input_bits_20261201/spend.json :: estimated_usd
-->
- 2026-12-01: a free follow-up on the saved lists, prediction written before the replay. If the acceptance
  gap follows the 4-bit weights, the drafter (trained against the unquantized target) should miss mostly
  where the quantized target's choice differs from the unquantized target's. Prediction: the drafter's
  first-slot top-1 hit rate is at least 30 points lower at those decisions than elsewhere, and a replay
  that promotes the true token to the top of the list at those decisions only (a ceiling for a drafter
  adapted to the quantized target) gains +3% to +6% tokens per round at 24 rows on the 40 test prompts.
  If the gain is under +2%, adapting the drafter to the quantized target is not worth a training run.
- 2026-12-01: follow-up done (CPU replay of the stored lists, under a minute). On the 40 test prompts the
  quantized target departs from the unquantized one at 10.37% of decisions; the drafter's first-slot top-1
  is right at 86.41% of the other decisions and 39.45% of the departures, a gap of 46.96 points (at least 30
  predicted). Promoting the true token at the departures only: +6.75% tokens per round at 24 rows (+5.63 to
  +7.87; +3% to +6% predicted, so slightly above); the same number of random promotions elsewhere: +2.40%.
  The line for a training run (+2%) is passed. The training experiment is card H19.

<!-- checks
10.37% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> targets_differ_pct
86.41% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> first_slot_hit_where_targets_agree_pct
39.45% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> first_slot_hit_where_targets_differ_pct
46.96 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> hit_gap_points
+6.75% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_pct_24
+5.63 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_lo95_24
+7.87 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_hi95_24
+2.40% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> control_gain_pct_24
-->
- 2026-12-01: independent audit of `research/target_input_bits_20261201` (six lenses; 27 objections upheld).
  Three changed the substance and were answered with CPU work on saved data, not words: on the same 40 test
  prompts the BF16 pair is +3.84% (+0.64 to +7.24) above the quantized pair, so on point estimates 6-bit
  inputs recover about 29% of the gap, and the "follows the 4-bit weights" line above overstated what the
  intervals allow; today's live decoder reads -1.91% (-4.28 to +0.64) for 6-bit inputs, the opposite sign
  from the replay; and a control matched on corrected misses gives +5.69% against +6.75% for the departures,
  so a departure miss is worth about as much as any other miss. The follow-up is a second look at the test
  prompts (validation tier). Prediction and kill rule unchanged.

<!-- checks
+3.84% = research/target_input_bits_20261201/gap_same_prompts.json :: by_set.test40["24"].bf16_over_nf4_pct
-1.91% = research/target_input_bits_20261201/summary.json :: by_set.test40.live_decoder.T1.gain_over_T0_pct
+5.69% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> control_miss_gain_pct_24
-->

