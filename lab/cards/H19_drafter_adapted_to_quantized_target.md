---
id: H19
title: Adapt the drafter to the decisions where the quantized target departs from the original model
idea: Train DFlash to guess the 4-bit Llama's words
proposed_by: claude
so_far: At most about 7% more words a round; nothing trained
cost: Minutes of GPU to start, about $40 in full
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: framed
rank: 3
updated: 2026-12-01
owner:
ceiling: +6.75% tokens per round at 24 rows (+5.63 to +7.87) on the 40 test prompts, a second look at them (validation tier; +6.20% on the 8 validation prompts): oracle replay of the stored lists with the true token moved to the top of the drafter's list at every departure and nowhere else. A control matched on corrected misses gives +5.69%, so the departures are a concentration of misses rather than more valuable ones. Lossless: only the drafter changes, and a merged adapter adds no time, so tokens/s moves by the same percentage, under the project's +20% bar on its own.
prediction: Written before any training. A rank-32 LoRA on the drafter's five layers (merged at inference), trained to predict the quantized target's own choices on about 5,000 prompts disjoint from MT-Bench, raises tokens per round at 24 rows by +2.0% to +3.5%, paired, on a fresh locked prompt set (card H02) or, if none exists yet, on the 40 test prompts as a development result (they framed this card); the drafter's first-slot top-1 at departures rises from 39.45% to between 50% and 60% and falls by no more than 1 point where the two targets agree.
kill_if: Under +1.5% tokens per round at 24 rows on the set the prediction names, or a loss on the 8 validation prompts. Then close: the departures are not learnable from the drafter's inputs at this scale.
next: Owner's decision on a training run below the +20% bar (it would have to stack with other levers; candidate for the RTX 5090). First rung, cheap: labels from the quantized target run in prefill over existing chat text (one pass per sequence, minutes of GPU). Second rung if the first moves the validation prompts: regenerated answers, about 5,000 at roughly 10 A100-seconds each (about $40 on Modal, or a night on a local GPU).
prior_art: quantize-target-quantize-drafter, dflash, specmquant, qspec, amd-eagle3-quark-blog
---

## Mechanism

The frozen DFlash drafter was trained against the unquantized Llama-3.1-8B-Instruct. The reference target has
4-bit weights, and on its own prefix it chooses differently from the unquantized model at 10.37% of
decisions. Those departures are close calls (79.07% have a top-two margin under 1 logit, against 13.45% of
other decisions), and at them the drafter keeps predicting the original model's choice: its first-slot top-1
is right 39.45% of the time there and 86.41% elsewhere.

A drafter that has learned where 4-bit weights tip a close call raises tokens per round, the first term of
`speedup = tokens per round x plain ms / (verify ms + draft ms)`. Verify and draft times do not change if
the adapter is merged into the drafter's weights. The binding resource (the weight stream) is untouched;
the gain is in what each stream buys.

<!-- checks
10.37% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> targets_differ_pct
79.07% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> margin_under_one_where_differ_pct
13.45% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> margin_under_one_where_agree_pct
39.45% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> first_slot_hit_where_targets_differ_pct
86.41% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> first_slot_hit_where_targets_agree_pct
-->

## Ceiling

Oracle replay on the 40 test prompts, stored lists of the frozen drafter, 24-row DDTree: moving the true
token to the top at every departure gives +6.75% (+5.63 to +7.87) tokens per round; at 32 and 64 rows +7.30%
and +6.96%. The control, the same number of promotions at random decisions where the targets agree, gives
+2.40%. A trained drafter will be wrong at some departures and could lose elsewhere, so the realistic range
is a fraction of the ceiling.

<!-- checks
+6.75% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_pct_24
+5.63 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_lo95_24
+7.87 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_hi95_24
+7.30% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_pct_32
+6.96% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_pct_64
+2.40% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> control_gain_pct_24
-->

## Prior art

`quantize-target-quantize-drafter` (read) is the closest case we have read: it fine-tuned a DFlash drafter,
first trained against the BF16 Qwen3.5-4B, against the INT4 target, on 400K regenerated conversations, and
reports a mean acceptance length of 5.03 against 4.92 for the Stage-1 drafter (Table 4; 16-bit activations,
linear blocks of 16, GPU). The record does not say on which target 4.92 was measured, so the ratio (about
+2.2%) is only a rough anchor for the prediction. `amd-eagle3-quark-blog` (abstract only) describes EAGLE-3
training for quantized serving and was not read. `dflash` (read) shares and freezes the embedding and output head with the
target, so an adapter on the five drafter layers is the natural place for the change. `specmquant` and
`qspec` (read) quantize targets or drafts but do not adapt the drafter to a quantized target.

What would be ours: the departure diagnosis (where the gap sits, measured against a control), a 4-bit target
with 4-bit-table inputs, trees rather than linear blocks, and a cheap label source (prefill over existing
text) if the first rung works.

<!-- checks
5.03 = lab/papers/quantize-target-quantize-drafter.md :: "5.03 (Stage 2) vs 4.97 (direct INT4 training) vs 4.92 (Stage 1, BF16 target)"
4.92 = lab/papers/quantize-target-quantize-drafter.md :: "5.03 (Stage 2) vs 4.97 (direct INT4 training) vs 4.92 (Stage 1, BF16 target)"
-->

## Plan

1. Rung 1 (cheap). Take a public chat set disjoint from MT-Bench. Run the quantized target in prefill over
   each conversation once, saving its five feature taps and its argmax at every position. Train the LoRA
   with the DFlash block objective, labels from the target's argmax. Score on the 8 validation prompts with
   the stored-list replay of `research/target_input_bits_20261201` (the regenerated drafter lists are the
   only new GPU work at scoring time).
2. Rung 2, only if rung 1 moves the validation prompts: labels from the target's own regenerated answers
   (the paper's setting), about 5,000 answers.
3. Score the 40 test prompts once, paired, baseline in the same script. Price through `lab/price.py` (no
   added time if the adapter is merged).

## Log

- 2026-12-01: framed from the follow-up replay on card H18. Prediction and kill rule written before any
  training.
- 2026-12-01: the audit of card H18's follow-up changed this card before any run (allowed: nothing has run).
  The ceiling is now labelled validation tier (+6.20% on the 8 validation prompts) and carries the
  miss-matched control (+5.69%); the
  prediction is scored on a fresh locked set if one exists (the 40 test prompts framed this card); and the
  paper anchor is marked as rough. Below the +20% bar on its own, so the run is the owner's call.

<!-- checks
+5.69% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> control_miss_gain_pct_24
+6.20% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=validation8, target=T0 -> adapted_gain_pct_24
-->

