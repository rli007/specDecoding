# What do the target's 16-level linear inputs cost, and what would 6-bit inputs buy?

Card: [H18](../../lab/cards/H18_six_bit_linear_inputs.md). One evening, four local compiles and one GPU run.

## Question

The reference target is called NF4/INT6, but its linear layers read their inputs through the same 16-level
table as the weights; only attention operands and the output head's input are 6-bit. The drafter's linear
layers already read 6-bit inputs. On this hardware a pass is set by the weight stream, so activation bits
should be nearly free. What do the 16 levels cost in draft acceptance, in reproducibility and in distance
from the original model, and what does it cost to give the target 6-bit linear inputs?

## Answer

On NF4 at 32 GB/s, six-bit linear inputs cost 0.26% of a 24-row pass. In the bfloat16 GPU simulation they
make the target much quieter, and they bring it closer to the unquantized model. They do **not** buy a
speedup this sample can resolve: the oracle replay reads +1.10% tokens per round and today's live decoder
-1.91%. An independent audit on 2026-12-01 changed the wording of this page.

| 40 test prompts | T0: today's target (16-level linear inputs) | T1: 6-bit linear inputs |
|---|---:|---:|
| 24-row verify pass (compiled) | 163.32 ms | 163.74 ms (+0.42 ms) |
| Tokens per round, 24 rows, today's drafter | 4.383 | 4.431: +1.10% (-1.83 to +4.28) |
| Tokens/s, priced | 22.498 | 22.696: +0.88% (-2.05 to +4.05) |
| Same decode step run again as 32 identical rows: the choice changes | 6.24% (4.39 to 8.21) | 2.37% (1.41 to 3.41) |
| Divergence of that repeat from the first evaluation (KL, nats) | 0.0389 | 0.0075 |
| Divergence of each decision from the unquantized target (KL, nats) | 0.0967 | 0.0565 |
| Same choice as the unquantized target | 89.44% | 91.86% |
| Tokens per round, today's live 24-row decoder (one pass per round) | 4.385 | 4.301: -1.91% (-4.28 to +0.64) |
| Live 24-row decoder gives the sequential answer, whole answers | 2 of the 40 | 4 of the 40 |

Read as changes: the share of repeated steps that flip falls by 62.0%, the distance to the unquantized
target by 41.6%, for 0.42 ms per pass. Tokens per round move by about one percent with an interval that
includes zero, at 24, 32 and 64 rows alike (+1.58% at 32 rows, +2.19% at 64). Twenty-four rows stays the
best tree for both targets.

**Where the flips are.** Under T0, 35 of 79 probed steps with a top-two margin under 0.5 logits flipped, and
9 of 65 with a margin between 0.5 and 1. Under T1, 17 of 65 under 0.5 flipped and none of 69 between 0.5
and 1. Neither target flipped a step with a margin above 1 (561 and 582 probes). Run alone a second time,
every probed step reproduced exactly (179 and 183 probes).

**Three diagnostics.**

- *No activation quantization at all* (T2, the 16 prompts with ids ending 0 or 5): flips 0.64%, against
  5.31% (T0) and 1.64% (T1) on the same prompts; distance to the unquantized target 0.0432, against 0.0940
  and 0.0595; the live decoder gives the sequential answer on 9 of the 16, against 0 and 2. So on these
  prompts 6-bit inputs remove most of the flips and distance that activation quantization adds, but recover
  only 2 of the 9 live-decoder matches. What remains in distance (an upper bound on the weights' share) is
  mostly the NF4 weights; what remains in flips and live mismatches is bfloat16 batch arithmetic. Tokens
  per round under T2 are +1.15% (-2.83 to +5.76) at 24 rows.
- *The drafter's own quantization costs little.* With the drafter's layers unquantized and the target
  unchanged, tokens per round at 24 rows move by +0.31% (-0.51 to +1.19); with 6-bit inputs as well,
  +1.65% (-1.12 to +4.81). Regrouping the drafter's scale blocks (an idea-panel proposal) has little to
  recover.
- *The pipeline reproduces the saved data.* The regenerated T0 answers equal the saved answers on all 48
  prompts, and the 24-row replay of the regenerated lists equals the saved replay on all 48.

**What this means.** On the same 40 test prompts the BF16 pair (the unquantized target with the drafter's
saved lists from its features) commits +3.84% (+0.64 to +7.24) more tokens per round at 24 rows than the
quantized pair (`gap_same_prompts.py`). On point estimates 6-bit inputs recover about 29% of that gap and
unquantizing the drafter's own layers about 8%; the intervals cannot exclude a much larger share for the
activations. The batch-shape noise of CLAIMS.md B2, by contrast, falls clearly: in this simulation most of
it comes from the 16-level inputs.

<!-- checks
0.26% = research/target_input_bits_20261201/cost.json :: by_rows["24"].added_pct ~ 0.005
163.32 = research/target_input_bits_20261201/cost.json :: by_rows["24"].pass_ms_reference ~ 0.005
163.74 = research/target_input_bits_20261201/cost.json :: by_rows["24"].pass_ms_6bit_inputs ~ 0.005
+0.42 = research/target_input_bits_20261201/cost.json :: by_rows["24"].added_ms ~ 0.005
4.383 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D0_24.tokens_per_round ~ 0.0005
4.431 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_round ~ 0.0005
+1.10% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_round_gain_pct
-1.83 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.gain_lo95
+4.28 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.gain_hi95
22.498 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D0_24.tokens_per_s
22.696 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_s
+0.88% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_s_gain_pct
-2.05 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_s_gain_lo95
+4.05 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_s_gain_hi95
6.24% = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.batched_flip_pct
4.39 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.flip_lo95
8.21 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.flip_hi95
2.37% = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.batched_flip_pct
1.41 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.flip_lo95
3.41 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.flip_hi95
0.0389 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.batched_mean_kl ~ 0.00005
0.0075 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.batched_mean_kl ~ 0.00005
0.0967 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.mean_kl_to_bf16 ~ 0.00005
0.0565 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.mean_kl_to_bf16 ~ 0.00005
89.44% = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.same_choice_as_bf16_pct
91.86% = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.same_choice_as_bf16_pct
2 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.packed_same_as_sequential
4 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.packed_same_as_sequential
40 = research/target_input_bits_20261201/summary.json :: by_set.test40.prompts
62.0% = research/target_input_bits_20261201/summary.json :: by_set.test40.flip_share_reduction_pct
41.6% = research/target_input_bits_20261201/summary.json :: by_set.test40.kl_to_bf16_reduction_pct
+1.58% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_32.tokens_per_round_gain_pct
+2.19% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_64.tokens_per_round_gain_pct
24 = research/target_input_bits_20261201/summary.json :: by_set.test40.best_rows_T1
35 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.flips_margin_under_half
79 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.probes_margin_under_half
9 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.flips_margin_half_to_one
65 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.probes_margin_half_to_one
17 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.flips_margin_under_half
69 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.probes_margin_half_to_one
561 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.probes_margin_above_one
582 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.probes_margin_above_one
179 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.alone_identical
183 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.alone_identical
0.64% = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.noise.T2.batched_flip_pct
5.31% = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.noise.T0.batched_flip_pct
1.64% = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.noise.T1.batched_flip_pct
0.0432 = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.noise.T2.mean_kl_to_bf16 ~ 0.00005
0.0940 = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.noise.T0.mean_kl_to_bf16 ~ 0.00005
0.0595 = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.noise.T1.mean_kl_to_bf16 ~ 0.00005
9 = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.noise.T2.packed_same_as_sequential
16 = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.prompts
+0.31% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.tokens_per_round_gain_pct
-0.51 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.gain_lo95
+1.19 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.gain_hi95
48 = research/target_input_bits_20261201/summary.json :: cross_check.T0_answers_same_as_archive
48 = research/target_input_bits_20261201/summary.json :: cross_check.of_those_T0_D0_24_row_replay_equals_saved_replay
4.385 = research/target_input_bits_20261201/summary.json :: by_set.test40.live_decoder.T0.tokens_per_round ~ 0.0005
4.301 = research/target_input_bits_20261201/summary.json :: by_set.test40.live_decoder.T1.tokens_per_round ~ 0.0005
-1.91% = research/target_input_bits_20261201/summary.json :: by_set.test40.live_decoder.T1.gain_over_T0_pct
-4.28 = research/target_input_bits_20261201/summary.json :: by_set.test40.live_decoder.T1.lo95
+0.64 = research/target_input_bits_20261201/summary.json :: by_set.test40.live_decoder.T1.hi95
+1.15% = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.tokens.T2_D0_24.tokens_per_round_gain_pct
-2.83 = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.tokens.T2_D0_24.gain_lo95
+5.76 = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.tokens.T2_D0_24.gain_hi95
+1.65% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D1_24.tokens_per_round_gain_pct
-1.12 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D1_24.gain_lo95
+4.81 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D1_24.gain_hi95
+3.84% = research/target_input_bits_20261201/gap_same_prompts.json :: by_set.test40["24"].bf16_over_nf4_pct
+0.64 = research/target_input_bits_20261201/gap_same_prompts.json :: by_set.test40["24"].lo95
+7.24 = research/target_input_bits_20261201/gap_same_prompts.json :: by_set.test40["24"].hi95
gb: _ = research/target_input_bits_20261201/gap_same_prompts.json :: by_set.test40["24"].bf16_over_nf4_pct
t1: _ = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_round_gain_pct
d1: _ = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.tokens_per_round_gain_pct
29% = calc :: 100 * t1 / gb ~ 0.6
8% = calc :: 100 * d1 / gb ~ 0.5
-->

## Against the card

| Prediction (written before any compile or run) | Observed |
|---|---|
| 24-row pass grows by 0.2 to 0.8 ms; plain step by under 0.1 ms | +0.42 ms; +0.017 ms |
| Tokens per round at 24 rows rise +1.0% to +3.5% (40 test prompts) | +1.10%, interval -1.83 to +4.28: inside the range, not separated from zero |
| Batched-step flips fall from about 6% to under 4% | 6.24% to 2.37% |
| Distance to the BF16 target falls by at least 30% | 41.6% |
| Priced gain +1% to +3% tokens/s | +0.88%, interval -2.05 to +4.05: below the range (today's live decoder: -1.91% tokens per round) |

The kill rule needed both a token gain under 2% and flips falling by less than a third. Tokens rose by
under 2%; flips fell by 62.0%. The rule is not met. As a speed method the card has nothing to show; as a
change to what is quantized it is a cheap improvement in fidelity (distance to the unquantized model) and,
in the bfloat16 simulation, in reproducibility; on hardware whose rows compute independently the latter may
be absent (card H17). Whether the reference target should change is a decision for the owner and the
hardware mentors, so the card is parked.

<!-- checks
+0.42 = research/target_input_bits_20261201/cost.json :: by_rows["24"].added_ms ~ 0.005
+0.017 = research/target_input_bits_20261201/cost.json :: by_rows["1"].added_ms ~ 0.0005
+1.10% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_round_gain_pct
6.24% = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.batched_flip_pct
2.37% = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.batched_flip_pct
41.6% = research/target_input_bits_20261201/summary.json :: by_set.test40.kl_to_bf16_reduction_pct
+0.88% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_s_gain_pct
62.0% = research/target_input_bits_20261201/summary.json :: by_set.test40.flip_share_reduction_pct
-->

## Follow-up: the drafter misses where the quantized target departs from the original model

If the acceptance gap follows the 4-bit weights, the drafter (trained against the unquantized target) should
miss most where the quantized target's choice differs from the unquantized target's on the same prefix.
The prediction was written on card H18 before this replay, which reuses the saved lists of the GPU run (CPU,
under a minute).

| 40 test prompts (a second look: validation tier), today's target and drafter | Decisions where the two targets agree | Where they differ |
|---|---:|---:|
| Share of decisions | | 10.37% |
| Drafter's first-slot top-1 is the target's token | 86.41% | 39.45% |
| Quantized target's own top-two margin under 1 logit | 13.45% | 79.07% |

The departures are a tenth of the decisions and hold 34.01% of the drafter's first-slot misses. At 47.71%
of those misses the drafter's top choice is the quantized target's runner-up, and the true token is in the
drafter's top 32 at 98.1% of departures. Whether that top choice is the unquantized model's own choice was
not recorded. About a quarter of the departures disappear under 6-bit inputs (7.97% of decisions), so not
all of them come from the 4-bit weights.

**A ceiling for a drafter adapted to the quantized target.** Replaying with the true token moved to the top
of the drafter's list at every departure, and nowhere else, raises tokens per round at 24 rows by +6.75%
(+5.63 to +7.87), at 32 rows by +7.30% and at 64 rows by +6.96%. Two controls. Promoting at the same number of randomly
chosen agreeing decisions gives +2.40% (+1.58 to +3.24), but most of those promotions change nothing, since
the drafter is usually right there. Promoting at as many agreeing decisions where the drafter's first-slot
top-1 is wrong (346, against 350 departures fixed) gives +5.69% (+4.31 to +7.15). So a departure miss is worth
about as much as any other miss: the departures matter because a tenth of the decisions holds a third of the
misses, and because they are one systematic kind of miss a drafter could be taught. At an unchanged drafter
cost the ceiling is +6.75% tokens/s, under the project's +20% bar on its own. Under 6-bit linear inputs the
ceiling is +5.93%. On the 8 validation prompts the ceiling reads +6.20% (+2.29 to +10.60).

The prediction (a first-slot gap of at least 30 points, and +3% to +6%) is met on the gap (46.96 points)
and slightly exceeded on the ceiling. The card's line for a training run, +2%, is passed; the project's
+20% bar is not, so a training run is the owner's call (card H19). The closest published case we have read,
`quantize-target-quantize-drafter`, fine-tuned a DFlash drafter against its INT4 target and reports a mean
acceptance length of 5.03 for that drafter against 4.92 for the Stage-1 drafter trained against the BF16
target (Table 4; Qwen3.5-4B with 16-bit activations, linear blocks, 400K regenerated conversations, GSM8K,
HumanEval and LongBench v2). The record does not say on which target 4.92 was measured, so the ratio (about
+2.2%) is not a clean adaptation gain, and it is an achieved length on another model, not an oracle ceiling.

<!-- checks
10.37% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> targets_differ_pct
86.41% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> first_slot_hit_where_targets_agree_pct
39.45% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> first_slot_hit_where_targets_differ_pct
13.45% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> margin_under_one_where_agree_pct
79.07% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> margin_under_one_where_differ_pct
34.01% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> share_of_first_slot_misses_at_differences_pct
47.71% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> drafter_top1_is_targets_runner_up_at_those_misses_pct
98.1% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> true_token_in_top32_where_differ_pct
+6.75% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_pct_24
+5.63 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_lo95_24
+7.87 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_hi95_24
+7.30% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_pct_32
+6.96% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_pct_64
+2.40% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> control_gain_pct_24
346 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> control_miss_decisions
350 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> departures_fixed_at_first_slot
+5.69% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> control_miss_gain_pct_24
+4.31 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> control_miss_gain_lo95_24
+7.15 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> control_miss_gain_hi95_24
+6.20% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=validation8, target=T0 -> adapted_gain_pct_24
+2.29 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=validation8, target=T0 -> adapted_gain_lo95_24
+10.60 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=validation8, target=T0 -> adapted_gain_hi95_24
+1.58 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> control_gain_lo95_24
+3.24 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> control_gain_hi95_24
7.97% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T1 -> targets_differ_pct
+5.93% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T1 -> adapted_gain_pct_24
46.96 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> hit_gap_points
5.03 = lab/papers/quantize-target-quantize-drafter.md :: "5.03 (Stage 2) vs 4.97 (direct INT4 training) vs 4.92 (Stage 1, BF16 target)"
4.92 = lab/papers/quantize-target-quantize-drafter.md :: "5.03 (Stage 2) vs 4.97 (direct INT4 training) vs 4.92 (Stage 1, BF16 target)"
-->

## Basis

Llama-3.1-8B-Instruct and the frozen DFlash drafter (block of 13). Every arm has the same NF4 weights; only
the rule for activations differs. T0 is `mxlut4_int6_e5m3_attn_head_int6` (linear inputs through the
16-level table, attention operands and head input 6-bit); T1 is `mxlut4_int6_e5m3_a_int6` (every
activation 6-bit); T2 quantizes no activation. The drafter keeps NF4 weights and 6-bit activations
throughout, except in the diagnostic that unquantizes its own layers; it always reads the shared output
head as today.

Prompts: MT-Bench first turns, 160 tokens, user-only prompt. Headline: the 40 test prompts (ids ending 0,
2, 6, 7, 9). The 8 validation prompts (ids ending 5) give +2.71% tokens per round (-4.86 to +10.66),
flips 5.62% to 2.55%. Nothing was fitted or selected, so the split only fixes which prompts are quoted.

Tokens per round: oracle replay. Each arm first writes its own greedy answer one row per call; the
drafter's top-32 lists are made at every offset of that answer from that arm's features, and a 24-, 32-
or 64-row DDTree is replayed against it. The baseline (T0 with today's drafter) is scored in the same
script on the same prompts. Intervals are 95% bootstrap intervals over prompts, paired, 4,000 resamples.
Tokens/s: projection on the reference system (NF4 weights, 32 GB/s, 64x64 array, Voyager `db08440`,
1,024-token prefix). The reference verify pass, the drafter pass and the plain step come from
`lab/price.py`; T1 adds the compiled difference at the same row count (one layer compiled and scaled to
32, as every other target price).

The probe evaluates every 8th decode step again as 32 identical rows on the same cache, and every 32nd
step again alone. The GPU simulation computes in bfloat16, as every earlier run.

<!-- checks
+2.71% = research/target_input_bits_20261201/summary.json :: by_set.validation8.tokens.T1_D0_24.tokens_per_round_gain_pct
-4.86 = research/target_input_bits_20261201/summary.json :: by_set.validation8.tokens.T1_D0_24.gain_lo95
+10.66 = research/target_input_bits_20261201/summary.json :: by_set.validation8.tokens.T1_D0_24.gain_hi95
5.62% = research/target_input_bits_20261201/summary.json :: by_set.validation8.noise.T0.batched_flip_pct
2.55% = research/target_input_bits_20261201/summary.json :: by_set.validation8.noise.T1.batched_flip_pct
4,000 = research/target_input_bits_20261201/summary.json :: bootstrap_resamples
-->

## Limits

- The arms write different text after their first difference, so tokens per round compares each target on
  its own answer; pairing is by prompt only. Forty prompts cannot resolve a change under about 3%.
- The quality of the 6-bit-input target's text was not judged. Distance to the unquantized target is a
  proxy, and it says the text should be closer to the original model's, not that it is better.
- "Gives the sequential answer" counts whole answers; one flipped token anywhere fails it. The first
  difference comes later under 6-bit inputs (median token 19.5 against 12), and at token 72 with no
  activation quantization (16 prompts).
- The flips are measured in bfloat16 arithmetic. CLAIMS.md B2 shows float32 intermediates remove the
  identical-row effect altogether; this study says how much of the bfloat16 effect the 16-level grid
  amplifies, not what integer hardware would do.
- T2 and the unquantized drafter are diagnostics and are not priced. A target with 16-bit activations
  would need a different datapath in the array.
- Whether the chip can feed 6-bit linear inputs to the target is not verified here. The compiler has the
  config and the drafter is compiled with it.
- The 40 test prompts were scored twice: by `analyze.py`, then by `disagreement.py` for a follow-up framed
  after the first look, so the follow-up's numbers are validation tier, and card H19 must be scored on
  prompts not used here (card H02). Per-prompt lines of the GPU log were visible while the run was in
  progress. All 80 saved prompts have been used in some role before, so this is a development result.
- Costs were compiled at NF4, 32 GB/s only. NF4 at 64 GB/s (lab/PROTOCOL.md section 3) was not compiled;
  above balance the pass is not set by the weight stream, so "nearly free" holds at balance only.
- The reproducibility results hold in the bfloat16 GPU simulation. On hardware whose rows compute
  independently the batch-shape effect may be absent (card H17).
- The median first differences count only the answers that differ from sequential decoding: 38 and 36 of the
  40 test prompts for T0 and T1, 7 of 16 for T2.
- Prompt 85 was run first as a smoke test with the same code and is part of the validation set.
- The follow-up's ceiling grants an adapted drafter perfect knowledge of every departure and leaves every
  other decision unchanged; a trained drafter would be wrong at some departures and could change other
  decisions too. It replays each target's own answer, so it says nothing about text quality.
- The follow-up replays lists stored with float16 log-probabilities. They reproduce the GPU run's replay in
  all 96 prompt-and-target cells at 24 rows, 93 at 32 rows and 95 at 64 rows; the baseline and every
  variant in the paired comparison use the stored lists.
- "Departure" is measured against the unquantized target on the quantized target's own prefix, evaluated
  with a different attention kernel (sdpa); a handful of departures may be kernel noise at near ties.

<!-- checks
96 = research/target_input_bits_20261201/disagreement.json :: stored_lists_reproduce_gpu_replay["24"].equal
93 = research/target_input_bits_20261201/disagreement.json :: stored_lists_reproduce_gpu_replay["32"].equal
95 = research/target_input_bits_20261201/disagreement.json :: stored_lists_reproduce_gpu_replay["64"].equal
-->

<!-- checks
19.5 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.packed_median_first_difference
38 = research/target_input_bits_20261201/summary.json :: by_set.test40.live_decoder.T0.answers_differing_from_sequential
36 = research/target_input_bits_20261201/summary.json :: by_set.test40.live_decoder.T1.answers_differing_from_sequential
7 = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.live_decoder.T2.answers_differing_from_sequential
12 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.packed_median_first_difference
72 = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.noise.T2.packed_median_first_difference
-->

## Reproduce

```bash
OMP_NUM_THREADS=1 python research/target_input_bits_20261201/compile.py      # 4 compiles, one at a time, about a minute each
MODAL_PROFILE=ryan10035869 modal run --env main research/target_input_bits_20261201/modal_bits.py   # three A100s, about 13 minutes each
python research/target_input_bits_20261201/analyze.py                         # seconds; writes tokens.csv, noise.csv, per_prompt.csv, summary.json
mkdir -p run_logs/target_input_bits_20261201 && MODAL_PROFILE=ryan10035869 modal volume get --env main specdecoding-results target_input_bits_20261201/lists run_logs/target_input_bits_20261201/
OMP_NUM_THREADS=1 python research/target_input_bits_20261201/disagreement.py  # under a minute; writes disagreement.csv and disagreement.json
OMP_NUM_THREADS=1 python research/target_input_bits_20261201/gap_same_prompts.py  # seconds; the BF16-pair gap on the same prompt sets
```

Spend: about $2.10 of Modal (`spend.json`). Per-prompt results are in `runs_gpu/`; the drafter lists for
every arm (about 2 MB per prompt) are on the results volume under `target_input_bits_20261201/lists/`.

<!-- checks
2.10 = research/target_input_bits_20261201/spend.json :: estimated_usd
-->
