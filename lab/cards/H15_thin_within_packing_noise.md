---
id: H15
title: Thin the target by no more than its own packing noise
idea: Trim the model by no more than its own noise
proposed_by: claude
so_far: No room to trim
cost: None left
kind: hypothesis
thread: 3 cheaper verification
serves: lossy-curve
status: closed
rank: 4
updated: 2026-12-01
owner:
ceiling: On the two smoke prompts (85 and 95) the full target, re-run in 12-token windows, moved its own output by 0.091 nats (KL) and flipped 15.3% of tokens. A per-token oracle that keeps half the FFN neurons moves it by 0.108 nats; if a deployable selector matched that, the round would be 32.2% faster at unchanged acceptance. A gate-chosen 75% moves it by 0.120 nats and is worth +8.8% (research/weight_sparse_verify_20261201, smoke run and bound.csv).
prediction: Written after a 2-prompt smoke run and before the full run. On the 8 validation prompts, paired, 12-token windows. (1) The packing-noise floor (sequential against windowed full target) is 0.05 to 0.12 nats, with 8% to 16% of tokens flipped. (2) A selector that streams the gate projection in full and previews the up projection through 256 input directions, keeping half the neurons, lands within 1.5 times the oracle's divergence at half and within 2 times the floor; that is 69% of the FFN weights and about +17% tokens/s. I give this 35%. (3) Previewing both gate and up (55% of the weights at half) is more than 3 times the floor.
kill_if: On validation, no deployable variant whose paired divergence from the full target is at or under 1.5 times the packing-noise divergence saves 10% or more of the round. Then the noise budget buys too little and the card closes.
next: Nothing. Reopen only if the target is run on arithmetic that is itself not reproducible, where the floor is a property of the deployed system.
prior_art: sparse-verification, cats-contextually-aware-thresholding, llm-in-a-flash, deja-vu-contextual-sparsity, kv-quality-recovery, revisiting-lossy-verification-in-specula, koziev, llm-42
outcome: no gain
result: Kill rule met on the 8 validation prompts: inside 1.5 times the packing-noise divergence the largest deployable saving is the gate-chosen 75% of neurons, +8.84% if every row had its own set (the rule needed +10%), and the twelve rows of a pass need 99.93% of the neurons between them. +8.84% is the largest among the fractions tested (50%, 75%, 87.5%); the +10% bar falls between 50% and 75% kept, which was not run, and it was written after the smoke run had already priced the 75% point, so the closure rests on the union result. Predictions: the floor, 0.05 to 0.12 nats and 8% to 16% of tokens predicted, 0.0501 nats and 7.14% observed; the up-projection preview at half, within 2 times the floor predicted, 3.90 times observed; both projections previewed, over 3 times predicted, 12.33 times observed.
learned: There is no budget to spend. Any real change to the computation, even removing the least useful tenth of the neurons, moves the output as far as re-evaluating the unchanged model does, so equal divergence does not mean equally harmless; and that re-evaluation noise mixes batch-shape bfloat16 arithmetic with quantization blocks shared across the rows of a pass. On a chip whose rows compute exactly as sequential decoding does there is no noise to hide in (card H17).
evidence: research/weight_sparse_verify_20261201
claims: CLAIMS.md A16, CLAIMS.md B2
---

## Mechanism

The quantized target is not one function of its input. Its linear inputs carry a 16-level codebook with one
scale per block of 64, and attention values are scaled in blocks of 64 keys, so the same weights give
different logits when the same tokens are evaluated one at a time, in a 12-token window, or as rows of a
tree (CLAIMS.md B2). A tree decoder already emits text that differs from sequential decoding for that
reason alone, and the project treats both as the target's output.

So measure that difference, and treat it as a budget: an approximation of the target whose own divergence
from the full target is no larger than the packing noise changes the output no more than tree packing
already does. Spend the budget on the largest cost, the FFN weight stream (49.8% of a round), by fetching
only the neurons a cheap selector picks. `verify ms` falls; the output is the thinned target's, so this is
the lossy column and needs a quality score before it is a claim.

This is a screening rule, not a proof: packing noise is close to random re-rounding, while thinning removes
the same kind of contribution every time. Equal divergence is necessary for "no worse than packing", not
sufficient. The live quality check is the test.

Binding resource: weight traffic, relieved directly. Needs a per-neuron fetch (hypothetical controller
feature, as card H13).

## Ceiling

From the smoke run (two validation prompts, 620 window positions), all paired in one batch shape:

| Variant | FFN weights streamed | Divergence from full target (nats) | Tokens flipped |
|---|---:|---:|---:|
| Packing noise: sequential against windowed full target | 100% | 0.091 | 15.3% |
| Oracle, half the neurons per token | 50% | 0.108 | 15.0% |
| Gate-chosen, 75% of neurons per token | 83% | 0.120 | 15.2% |
| Attention output dropped in 4 late layers | 100% | 0.096 | 12.9% |
| Gate-chosen, half | 67% | 0.521 | 31.3% |
| Chosen from earlier tokens, half | 50% | 0.850 | 35.5% |

<!-- checks
0.091 = research/weight_sparse_verify_20261201/smoke/summary.json :: noise.validation.mean_kl_sequential_to_windowed_full_target ~ 0.0005
sm: _ = research/weight_sparse_verify_20261201/smoke/summary.json :: noise.validation.full_target_in_windows_matches_sequential
15.3% = calc :: 100 * (1 - sm) ~ 0.05
0.108 = research/weight_sparse_verify_20261201/smoke/curves.csv :: where variant=oracle@0.5 -> mean_kl_nats ~ 0.0005
15.0% = research/weight_sparse_verify_20261201/smoke/curves.csv :: where variant=oracle@0.5 -> disagreement_pct ~ 0.05
0.120 = research/weight_sparse_verify_20261201/smoke/curves.csv :: where variant=gate_tok@0.75 -> mean_kl_nats ~ 0.0005
15.2% = research/weight_sparse_verify_20261201/smoke/curves.csv :: where variant=gate_tok@0.75 -> disagreement_pct ~ 0.05
0.096 = research/weight_sparse_verify_20261201/smoke/curves.csv :: where variant=skipattn@4 -> mean_kl_nats ~ 0.0005
12.9% = research/weight_sparse_verify_20261201/smoke/curves.csv :: where variant=skipattn@4 -> disagreement_pct ~ 0.05
0.521 = research/weight_sparse_verify_20261201/smoke/curves.csv :: where variant=gate_tok@0.5 -> mean_kl_nats ~ 0.0005
31.3% = research/weight_sparse_verify_20261201/smoke/curves.csv :: where variant=gate_tok@0.5 -> disagreement_pct ~ 0.05
0.850 = research/weight_sparse_verify_20261201/smoke/curves.csv :: where variant=prefix_all@0.5 -> mean_kl_nats ~ 0.0005
35.5% = research/weight_sparse_verify_20261201/smoke/curves.csv :: where variant=prefix_all@0.5 -> disagreement_pct ~ 0.05
-->

The oracle needs the whole FFN to choose, so it is a ceiling for a selector. What separates the gate rule
from the oracle is the up projection's value, which the gate rule replaces with a fixed norm. A low-rank
preview of the up projection is the cheapest thing that could close that gap.

## Prior art

- `sparse-verification` (read): thresholded FFN channels during verification; approximate; FLOPs only.
- `cats-contextually-aware-thresholding` (read): the gate-chosen rule; accuracy and perplexity only.
- `llm-in-a-flash` (read): a low-rank predictor of active FFN neurons, for a ReLU model on flash storage.
- `deja-vu-contextual-sparsity` (read): trained predictors of active neurons and heads.
- `kv-quality-recovery`, `revisiting-lossy-verification-in-specula` (read): quality after lossy changes.

None of the papers read defines the allowed error by the model's own evaluation noise. That bfloat16 batch
shape flips tokens is published (`koziev`, `llm-42`, abstract only; CLAIMS.md D); this card adds its size on
this target: 0.0501 nats and 7.14% of tokens on the 8 validation prompts.

<!-- checks
0.0501 = research/weight_sparse_verify_20261201/noise.json :: validation.packing_mean_kl_nats ~ 0.00005
7.14% = research/weight_sparse_verify_20261201/noise.json :: validation.packing_flips_pct ~ 0.005
-->

## Plan

1. One Modal run (shared with H13): the floor, every variant's divergence, and the previews, on 8 validation
   and 24 test prompts. Choose the variant on validation.
2. If the kill rule is cleared: a live run on the five prompts of CLAIMS.md A14 and on fresh prompts, with
   the chosen thinning: task checks, a paired judge score, repetition, and DFlash acceptance against the
   thinned target's own text. Compare with the intact tree decoder on the same prompts.
3. Price both through `lab/price.py`.

## Log

- 2026-12-01: framed from the smoke run of card H13. What I had wrong before the smoke run: I predicted that
  the windowed full target would disagree with its sequential output on 2% to 5% of tokens. It was 15.3% on
  the two smoke prompts, so token agreement cannot separate an approximation from packing noise.
- 2026-12-01: full run (shared with card H13). The floor on validation is 0.0501 nats and 7.14% of tokens
  (0.05 to 0.12 nats and 8% to 16% predicted). The up-projection preview at half is 3.90 times the floor
  (within 2 times predicted: wrong); both projections previewed, 12.33 times (over 3 times predicted: right).
  Inside 1.5 times the floor the largest deployable saving is the gate-chosen 75%, +8.84% if every row had its
  own set, and twelve rows need 99.93% of the neurons between them. The kill rule (under +10%) is met.
  Closed, no gain. Kept from this card: the measurement of the floor itself, which
  moved to card H01, and the list of changes that land on it (one FFN, the attention output of up to four
  late layers, the output head previewed through 512 directions).

<!-- checks
+8.84% = research/weight_sparse_verify_20261201/summary.json :: h15_chosen_on_validation.gain_pct_if_acceptance_unchanged
99.93% = research/weight_sparse_verify_20261201/union.csv :: where variant=gate_tok@0.75 -> neurons_needed_by_12_rows_pct
0.0501 = research/weight_sparse_verify_20261201/noise.json :: validation.packing_mean_kl_nats ~ 0.00005
7.14% = research/weight_sparse_verify_20261201/noise.json :: validation.packing_flips_pct ~ 0.005
3.90 = research/weight_sparse_verify_20261201/budget.csv :: where split=validation, variant=lr_u@0.5 -> kl_over_packing_kl ~ 0.005
12.33 = research/weight_sparse_verify_20261201/budget.csv :: where split=validation, variant=lr_gu@0.5 -> kl_over_packing_kl ~ 0.005
-->
- 2026-12-01: independent audit of `research/weight_sparse_verify_20261201` (26 objections upheld). Fixed: the
  result line now says the +10% bar falls between tested fractions and was written after the smoke run
  priced the 75% point; the learned line names both causes of the noise; the prior art is scoped to papers
  read. Prediction and kill rule unchanged.

