---
id: H13
title: Provisional rounds that stream part of the FFN weights, confirmed later as rows of a full pass
idea: Check with part of each layer, confirm later
proposed_by: both
so_far: Too many wrong words to pay off
cost: None left
kind: hypothesis
thread: 3 cheaper verification
serves: lossless-gain
status: closed
rank: 3
updated: 2026-12-01
owner:
ceiling: With a neuron set fixed before the fetch and half of each layer's FFN neurons kept, three provisional rounds per full round give +20.3% tokens/s if every provisional token agreed with the full target, +11.2% at 99% agreement and +3.0% at 98%. Never re-checking (lossy) gives +32.2% at unchanged yield (research/weight_sparse_verify_20261201/bound.csv).
prediction: On the validation prompts (ids ending 5), 12-token windows on exact prefix state, paired against the full target run in the same shape. (1) With half the FFN neurons kept, the best rule that fixes the set before the fetch disagrees with the full target on 6% to 12% of tokens; getting under 1.5% needs 85% or more kept, so the lossless schedule gains under +5% tokens/s. I give about 15% that some deployable rule at half or fewer neurons is at or under 2%. (2) The full target run in 12-token windows disagrees with its own one-token-at-a-time output on 2% to 5% of tokens. (3) 30% to 50% of FFN hidden activations are exactly zero after activation quantization, but under 10% are zero for all 12 rows of a window. Written before any run.
kill_if: Lossless arm, close if no deployable rule (set chosen from earlier tokens, or after streaming only the gate projection) with half or fewer neurons kept has paired disagreement of 3% or less on validation. Lossy arm, close if at half the neurons the best deployable rule agrees with the full target on fewer than 85% of tokens when the whole sequence is run thin (static half-width with a fitted repair reached 60.9% and broke the answers).
next: Nothing. Reopen only if rows of a pass can be given different weights, or a selector reaches the per-token oracle at a quarter of the neurons and the pass carries four rows or fewer.
prior_art: sparse-verification, cats-contextually-aware-thresholding, deja-vu-contextual-sparsity, llm-in-a-flash, glimpse, echo, specpv, tss, via-sd-verification-via-intra-model-rout, hispec-hierarchical-speculative-decoding, trispec-ternary-speculative-decoding-via, lever-speculative-llm-inference-on-smart, practical-activation-sparsity-for-quanti, prox-training-free-ffn-activation-sparsi, batch-wise-adaptive-pruning-periodic-neu, neuroprefetcher-storage-aware-sparse-llm
outcome: no gain
result: Lossless rule met on the 8 validation prompts; the lossy rule is not decided. Lossless arm: the best deployable rule with half or fewer neurons disagrees with the full target on 13.04% of tokens (the rule allowed 3%), and the best schedule chosen on validation scores -17.24% on the 24 test prompts. Lossy arm: run thin over the whole answer, the best deployable rule at half agrees on 84.27% of tokens (the rule needed 85%; 8 prompts, no interval, inside the measurement's known biases), so that arm is closed by decision on the union result, not by its pre-registered test. Predictions: a set fixed before the fetch at half, 6% to 12% predicted, 20.30% observed; windowed full target against its sequential output, 2% to 5% predicted, 7.14% observed; exact zeros, 30% to 50% per token predicted and 28.9% observed, under 10% for 12 rows predicted and 0.24% observed.
learned: Under a per-token oracle one token keeps close to its decision with about half of each FFN, but different tokens need different halves, so the best halves of twelve rows cover 99% of it: for this target, per-token neuron sparsity and speculation compete for the same weight stream. I had assumed that a set chosen from context would serve a whole pass. Only training-free selectors were tried.
evidence: research/weight_sparse_verify_20261201
claims: CLAIMS.md A16, CLAIMS.md C
---

## Mechanism

On the reference system a target pass costs what it streams, and the feed-forward network (FFN: the gate, up
and down projections) is 96.96 ms of the 194.80 ms round, 49.8%. A *provisional* round streams only a fraction
of each layer's FFN neurons (a neuron is one row of the gate and up matrices and one column of the down
matrix) and verifies the draft tree with that thinner model. A *full* round streams everything and carries
the provisional tokens as extra rows next to its own tree, so every committed token is still the full
target's choice. Rows are nearly free (0.85 ms each), which is what makes the re-check cheap here and not
on a GPU. The verify term falls in provisional rounds; tokens per round fall with every disagreement,
because the first wrong provisional token discards everything after it.

Which neurons? Three families, all with the target frozen:

- *Prefix-chosen*: the set is fixed before the fetch from how strongly each neuron fired on earlier
  tokens whose exact activations are known (the prompt, or the last full round). FFN cost = kept fraction.
- *Gate-chosen*: stream the whole gate projection (a third of the FFN weights), look at the gate
  activations of this pass's rows, then fetch only the chosen neurons' up and down weights.
  FFN cost = 1/3 + 2/3 of the kept fraction.
- *Exact zeros*: activation quantization maps small values in each block of 64 to exactly zero. A neuron
  that is zero for every row of the pass needs no down-projection column, with no error at all.

Binding resource: weight traffic, and this idea relieves it directly. It needs a controller that can fetch
an arbitrary subset of neurons, which Sphinx does not have, so every number here is hypothetical-tier on top
of the compiler projection. A static half-width FFN is compiled (its FFN costs 51.1% of the full one), so
the bytes-to-time assumption is checked at one point.

Where the advantage should move: it grows with the FFN's share of a round, so it is largest at the
reference prefix and shrinks at long contexts where attention traffic takes over. Above balance (NF4 at
64 GB/s) the array, not memory, limits the pass, and fewer weights still means fewer array fills, so it
should carry over; not priced yet.

<!-- checks
96.96 = research/weight_sparse_verify_20261201/anatomy.json :: ffn_ms_per_round
194.80 = research/weight_sparse_verify_20261201/anatomy.json :: baseline_round_ms
49.8% = research/weight_sparse_verify_20261201/anatomy.json :: ffn_share_of_round_pct
51.1% = research/weight_sparse_verify_20261201/anatomy.json :: half_width_ffn_cost_ratio * 100
0.85 = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=full model -> value ~ 0.005
-->

## Ceiling

`research/weight_sparse_verify_20261201/bound.py`, arithmetic on three saved compiles of one layer at 24
rows (full, attention-only, half-width FFN) priced through `lab/price.py`. The cycle is `m` provisional
rounds, then one full round over 24 tree rows plus the provisional tokens. The lossless requirement is
steep: half the neurons with a prefix-chosen set needs 99.5% agreement per token for +15.7%.

| Kept neurons, set fixed before the fetch | Never re-checked (lossy) | 3 provisional + 1 full, agreement 100% | 99% | 98% |
|---:|---:|---:|---:|---:|
| 25% | +58.9% | +35.9% | +25.6% | +16.3% |
| 50% | +32.2% | +20.3% | +11.2% | +3.0% |
| 75% | +13.9% | +8.4% | +0.2% | -7.2% |

<!-- checks
+58.9% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.25, schedule="all provisional (lossy)" -> gain_over_baseline_pct
+35.9% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.25, schedule=3 provisional + 1 full, agreement_per_token=1.0 -> gain_over_baseline_pct
+25.6% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.25, schedule=3 provisional + 1 full, agreement_per_token=0.99 -> gain_over_baseline_pct
+16.3% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.25, schedule=3 provisional + 1 full, agreement_per_token=0.98 -> gain_over_baseline_pct
+32.2% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.5, schedule="all provisional (lossy)" -> gain_over_baseline_pct
+20.3% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.5, schedule=3 provisional + 1 full, agreement_per_token=1.0 -> gain_over_baseline_pct
+11.2% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.5, schedule=3 provisional + 1 full, agreement_per_token=0.99 -> gain_over_baseline_pct
+3.0% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.5, schedule=3 provisional + 1 full, agreement_per_token=0.98 -> gain_over_baseline_pct
+15.7% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.5, schedule=3 provisional + 1 full, agreement_per_token=0.995 -> gain_over_baseline_pct
+13.9% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.75, schedule="all provisional (lossy)" -> gain_over_baseline_pct
+8.4% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.75, schedule=3 provisional + 1 full, agreement_per_token=1.0 -> gain_over_baseline_pct
+0.2% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.75, schedule=3 provisional + 1 full, agreement_per_token=0.99 -> gain_over_baseline_pct
-7.2% = research/weight_sparse_verify_20261201/bound.csv :: where rule=prefix, keep=0.75, schedule=3 provisional + 1 full, agreement_per_token=0.98 -> gain_over_baseline_pct
-->

## Prior art

The parts read are published; whether the combination already exists on weight-bound hardware was not checked (`via-sd-verification-via-intra-model-rout`, `hispec-hierarchical-speculative-decoding`, `trispec-ternary-speculative-decoding-via` and `lever-speculative-llm-inference-on-smart` are at abstract depth).

- `sparse-verification` (read): drops FFN channels whose activation is under a threshold during the
  verification pass, with no retraining. Approximate output, FLOP counts only, and it does not say whether
  skipped channels reduce bytes read. It has no later exact check.
- `glimpse` (read): on a modeled 64x64 edge array, cheaper provisional passes (sparse *prefix cache*) and a
  later full-context call that re-checks the provisional chain together with a new tree. The same
  schedule as here, with cache bytes saved instead of weight bytes.
- `echo` (read): defers the late layers across rounds and confirms a buffer at once; its main results
  use checkpoints trained for early exit (Section 5.1); an appendix on vanilla weights was not read.
- `specpv`, `tss` (read): partial cache with periodic full checks; fixed sets of skipped blocks per domain.
- `via-sd-verification-via-intra-model-rout` (abstract only; the full text could not be read on 2026-12-01):
  tiered verification with a routed slim submodel of the target.

Input-dependent FFN sparsity in frozen models, read up to a cut on 2026-12-01 (see each record's Source log; numbers confirmed by a second reader):

- `cats-contextually-aware-thresholding`: thresholds the gate activation of a gated FFN and loads only the
  matching up and down weights; the gate projection is computed in full. This is the gate-chosen rule here.
  With no fine-tuning at 50% sparsity it reports zero-shot accuracy 0.6890 against 0.6994 (Mistral-7B, Table 1)
  and perplexity +1.06% (Llama-7B, Table 3). It reports no token-level agreement, no quantized model and
  one row at a time.
- `deja-vu-contextual-sparsity`: small trained predictors choose neurons and heads before the weights are
  read. It notes that for a batch the union of active units is what matters, with no numbers at tree sizes.
- `llm-in-a-flash`: loads only predicted-active FFN neurons from slow memory, reuses the last 5 tokens'
  neurons, and stores each neuron's up and down weights together. Its one speculative test is a chain of 4.

In the parts read, none reports token-level agreement with the dense model or measures quantized activations,
and none gives the union of per-token sets at 12 to 24 rows (Deja Vu discusses the union over a batch in
Section 5.2, without numbers at tree sizes). Four abstract-only records on activation sparsity for quantized
or batched models (`practical-activation-sparsity-for-quanti`, `prox-training-free-ffn-activation-sparsi`,
`batch-wise-adaptive-pruning-periodic-neu`, `neuroprefetcher-storage-aware-sparse-llm`) were not read. The schedule (provisional passes, a later full check) is `glimpse`'s.

<!-- checks
0.6890 = lab/papers/cats-contextually-aware-thresholding.md :: "0.6890 (CATS 50%, no fine-tuning)"
0.6994 = lab/papers/cats-contextually-aware-thresholding.md :: "0.6994 (Mistral-7B base)"
+1.06% = lab/papers/cats-contextually-aware-thresholding.md :: "2.203 (+1.06%) CATS 50%"
-->

## Plan

1. Done, free: the ceiling table above.
2. One Modal run (`modal_run.py --phase target`). For each prompt: decode the saved answer one token at a
   time with the full target (exact state), then re-run 12-token windows on that exact state with a batch
   of thinned variants and a full-model control in the same batch. Record per token each variant's choice,
   the control's choice, the divergence, and the share of exact zeros. Selection rules: per-token oracle,
   gate-chosen per token, gate-chosen shared by the window, prefix-chosen (all earlier tokens, last 64,
   prompt only), a fixed calibration ranking, and whole-FFN skips. Fit prompts supply the fixed ranking.
3. Offline: choose the rule and fraction on validation, simulate the provisional/full schedule from the
   measured first-disagreement positions, price it, then score the 40 test prompts once.
4. Only if the kill rule is cleared: a live decoder with real tree rows, and for the lossy arm a judge
   score and task checks on fresh answers.

Baseline: DFlash + DDTree at 24 rows on the same prompts, same script.

## Log

- 2026-12-01: framed. Idea from the cost anatomy (FFN is half the round) and the owner's request to study
  contributions before cutting. The ceiling is steep on the lossless side; the measurement decides.
- 2026-12-01: smoke run on 2 validation prompts (first version, bfloat16 logits; kept under smoke/). It already
  showed disagreement far above the kill rule and, unexpectedly, that the unchanged model re-run in windows
  disagrees with its own sequential output about as often. The run was extended before the full pass:
  float32 logits, a repeat of single steps alone and as identical rows, low-rank selectors, and (a second
  run) the union of per-token sets over the rows of a pass.
- 2026-12-01: full run, 8 validation and 24 test prompts, then the union run on the 8 validation prompts.
  Lossless arm: the best deployable rule with half or fewer neurons disagrees on 13.04% of validation tokens
  (the rule allowed 3%); the best schedule chosen on validation scores -17.24% on test. Lossy arm: the best
  deployable rule at half agrees on 84.27% of tokens over a whole thinned answer (the rule needed 85%).
  Predictions against observations: a set fixed before the fetch, 6% to 12% predicted, 20.30% observed; the
  windowed full target against its own sequential output, 2% to 5% predicted, 7.14% observed; exact zeros per
  token, 30% to 50% predicted, 28.9% observed, and for 12 rows under 10% predicted, 0.24% observed.
  Both kill rules are met. Closed, no gain. The test prompts were scored once, after the rule and schedule
  were fixed on validation.

<!-- checks
13.04% = research/weight_sparse_verify_20261201/summary.json :: h13_best_deployable_at_half_or_fewer_neurons_validation.disagreement_pct ~ 0.005
-17.24% = research/weight_sparse_verify_20261201/summary.json :: h13_best_schedule_scored_on_test.gain_pct
84.27% = research/weight_sparse_verify_20261201/summary.json :: h13_best_whole_answer_at_half_or_fewer_neurons_validation.whole_answer_agreement * 100 ~ 0.005
20.30% = research/weight_sparse_verify_20261201/curves.csv :: where split=validation, variant=prefix_all@0.5 -> disagreement_pct ~ 0.006
7.14% = research/weight_sparse_verify_20261201/noise.json :: validation.packing_flips_pct ~ 0.005
28.9% = research/weight_sparse_verify_20261201/zeros.csv :: where split=validation, input=ffn_hidden, rows_in_pass=1 -> zero_for_every_row_share * 100 ~ 0.05
0.24% = research/weight_sparse_verify_20261201/zeros.csv :: where split=validation, input=ffn_hidden, rows_in_pass=12 -> zero_for_every_row_share * 100 ~ 0.005
-->
- 2026-12-01: a code review after the run found two opposite biases of under a percentage point each in the
  whole-answer pass (README, Limits). The lossy rule was met by less than that (84.27% against 85%), so that
  rule alone would not carry the verdict. The arm stays closed on the union result: a pass of twelve rows
  needs 99.36% of the neurons when each row keeps its best half, and one set shared by the twelve rows is
  2.35 times the re-evaluation divergence even when an oracle picks it.

<!-- checks
84.27% = research/weight_sparse_verify_20261201/summary.json :: h13_best_whole_answer_at_half_or_fewer_neurons_validation.whole_answer_agreement * 100 ~ 0.005
99.36% = research/weight_sparse_verify_20261201/union.csv :: where variant=oracle@0.5 -> neurons_needed_by_12_rows_pct
2.35 = research/weight_sparse_verify_20261201/shared_set.csv :: where rows_in_pass=12, variant=oracle_win@0.5 -> kl_over_packing_kl ~ 0.005
-->
- 2026-12-01: independent audit of `research/weight_sparse_verify_20261201` (six lenses; 26 objections upheld,
  about scope and labels). Fixed: the result line (the lossy rule is not decided; the arm closes by decision
  on the union result), the learned line (an oracle bound, training-free selectors only), and the prior-art
  wording (papers read up to a cut; abstract-only records named). Prediction and kill rule unchanged.

