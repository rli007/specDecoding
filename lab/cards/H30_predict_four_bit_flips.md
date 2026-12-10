---
id: H30
title: Predict where 4-bit weights change the target's word, and spend the original model only there
idea: Predict which words 4-bit gets wrong
proposed_by: owner
so_far: Predictable, but that gave no speed
cost: None left
kind: hypothesis
thread: 3 cheaper verification
serves: lossless-gain
status: closed
rank: 2
updated: 2026-12-09
owner:
ceiling: Not bounded yet; the first rung is the bound.
prediction: Written before any run, saved data only. (a) On 48 prompts, out of fold, the 4-bit target's own margin predicts a flip with an area under the curve of 0.85 or more, the drafter alone with 0.70 to 0.80, and flagging a fifth of the words catches at least 75% of flips. (b) Using the 4-bit DFlash decoder as the drafter and the unquantized model as an occasional checker gives 15% to 30% more tokens/s than the unquantized DFlash decoder at 32 GB/s, with the unquantized model's output; choosing when to check by predicted risk beats the best fixed interval by 3% to 8%. (c) Calibrating the drafter's confidence and sizing each tree by it gives +1% to +3% tokens/s on the 4-bit decoder, out of fold.
kill_if: The checker of (b) gains under +10% over the unquantized DFlash decoder, and (c) gains under +2%. Then flips are predictable but the prediction buys nothing here.
next: Nothing. Card H32 carries the one part that looked promising.
prior_art: ml-specqd, qspec, speq, quantspec, treespark, smart
blocked_on:
outcome: no gain
result: (a) Held, the margin predicts a flip at 0.9167 (predicted 0.85 or more) and flagging a fifth catches 79.32%; the drafter alone does better than predicted, 0.833. (b) Missed, the checker is -11.55% against the unquantized DFlash decoder (predicted +15% to +30%). (c) Missed, sizing trees by confidence is -0.57% (predicted +1% to +3%). Both halves of the kill rule are met.
learned: Where 4-bit changes a word is easy to predict, but one word in ten is too many for a rare check to pay. The lever is fewer flips, not better prediction.
evidence: research/acceptance_failures_20261209
claims:
---

## Mechanism

The owner asked whether the accuracy lost to quantization can be predicted, and whether that would improve how
quantization and speculation work together. A flip is a word where the 4-bit target picks differently from the
unquantized model on the same text. If flips are predictable from numbers the decoder already has, the unquantized
model need run only when the risk is high. That is speculation with three levels: DFlash drafts, the 4-bit target
checks and extends, the unquantized target checks rarely. Binding resource: memory traffic, since an unquantized pass
streams about four times the bytes.

## Ceiling

Rung 1 of the Plan.

## Prior art

`ml-specqd` (abstract only) already uses quantized copies of the target as multi-level drafters, so three levels alone
are not new; the predicted check is what would be. `qspec` and `speq` (read) draft with a low-precision copy of the
target. `treespark` (abstract only) and `smart` (read) calibrate or size trees. Read `ml-specqd` before any novelty claim.

## Plan

1. Classify stops, predict flips, price the checker, all from saved data (free).
2. One recorded GPU run of the three-level decoder (owner's yes).

## Log

- 2026-12-09: framed and claimed at the owner's request.
- 2026-12-09: run and closed; kill rule met. The margin predicts flips at 0.9167 and flagging a fifth of words catches
  79.32%; the checker is -11.55% and confidence-sized trees -0.57%. The unquantized rival is given the 4-bit drafter, the fair comparison.

<!-- checks
0.9167 = research/acceptance_failures_20261209/predict.json :: flip_prediction["4-bit margin only"].auc
79.32% = research/acceptance_failures_20261209/predict.json :: flip_prediction["4-bit margin only"].caught_pct_flagging_20
-11.55% = research/acceptance_failures_20261209/checker.json :: arms.T0.gain_pct
-0.57% = research/acceptance_failures_20261209/predict.json :: tree_by_confidence["tree sized by confidence"].gain_pct
-->
