---
id: H04
title: Defer the deep half of verification: shallow passes decide, one catch-up pass confirms as rows
idea: Check with half the layers most rounds, then catch up in one full pass
proposed_by: both
so_far: Up to +43%, but only if the half-check is almost always right
cost: One Modal run, not priced
thread: 3 cheaper verification
serves: lossless-gain
status: framed
rank: 6
updated: 2026-12-01
owner:
ceiling: +43% tokens/s with 16 shallow layers and three rounds per catch-up, if the shallow verdict always agreed with the full target; +20% at 97.5% agreement, +1% at 95% (research/deferred_verify_20261130/bound.csv).
prediction: A trained verdict head at 16 layers will not reach 97.5% agreement at useful coverage, and this closes with no gain. About a 15% chance it clears the kill rule. My estimate, written before any run.
kill_if: On validation prompts, no verdict head at 16 layers or fewer accepts at least 70% of the tokens the full target accepts at 97.5% precision. Or a drafter fed estimated deep features loses more than 10% of tokens per round.
next: Decide with the owner whether a published mechanism is worth a run. If yes: one Modal run that saves residuals at layers 8, 12, 16 and 20 for the tree rows of the fit and validation prompts.
prior_art: echo, layerskip, specpv, isscc26-31-8-sd-processor, tss, sparse-verification, glimpse
---

## Mechanism

On the balanced system a round is one stream of the target's weights, and rows are cheap. So spend rows to
save streams: run `m` rounds on only the first `k` layers (each streams k/32 of the weights and accepts
provisionally), then run layers k+1 to 32 once over the tokens those rounds committed, as rows of a single
catch-up pass. That pass is the authoritative check, so a wrong provisional token is rolled back and the
output stays the target's. The verify term falls; tokens per round fall with every disagreement.

## Ceiling

`research/deferred_verify_20261130/bound.py` prices it through `lab/price.py`. With k = 16 and m = 3 the
cycle costs 3 x (77.2 + 31.5) ms plus one catch-up, against 3 x 194.8 ms today. The gain is +43% at perfect
agreement and vanishes by 95% ([table](../../research/deferred_verify_20261130/README.md)). Removing whole
layers was tried and broke the text (CLAIMS.md A14); this differs in that the deep layers still run and
still decide.

## Prior art

[Glimpse](../papers/glimpse.md) provides a related reference on a modeled 64×64 edge NPU. Its
provisional rounds reduce prefix KV reads while traversing the target depth. The catch-up checks buffered
tokens and a smaller draft tree in one pass. This card instead tries to avoid repeated late-layer weight
streams. Compare these savings separately at the same context and charge discarded tentative state.

All but the chip paper are read beyond the abstract (2026-12-01). **The mechanism is published.**

- `echo`: an inner loop runs only the early layers of the target over a draft tree until a buffer of
  accepted tokens fills; an outer loop then runs the remaining layers once over the buffered tokens, and
  that pass is the authoritative check. Lossless by its own argument. On Llama-2-7B it counts 307 early
  passes and 109 late passes for 512 tokens, and reports that the hierarchy saves 21% of layer passes and
  12% of execution time. Its drafting is retrieval plus early-exit logits, with no trained drafter.
- `layerskip`: the same split, once per round, on a model trained to exit early.
- `tss`, `sparse-verification`, `specpv`: approximate verifiers; they do not defer anything.

So this card can no longer claim the idea. What is left is narrower: whether deferral pays on a
memory-bound array with a 4-bit target and a block drafter, where the saving is weight bytes. ECHO's
results use checkpoints trained for early exit, which conflicts with the decision to keep the target frozen
(CLAUDE.md section 2), and its own gain from the hierarchy (12%) is far below this card's ceiling. Both fit
the low chance given above.

<!-- checks
307 = lab/papers/echo.md :: "307 early passes"
109 = lab/papers/echo.md :: "109 authoritative passes"
21% = lab/papers/echo.md :: "21% fewer total transformer layer passes"
12% = lab/papers/echo.md :: "12% lower execution time"
-->

## Plan

1. Done, free: the ceiling table.
2. Survey: the six papers at depth `read`, with the question "do deferred layers get batched across rounds?"
3. One Modal run: residual dumps (fit: ids ending 1, 3, 4, 8; validation: ids ending 5). Offline: fit verdict
   heads, report precision against coverage on validation, price the best one. Test prompts scored once.
4. Only if step 3 clears the kill rule: a drafter on estimated deep features, then a live decoder.

Evidence against, already saved: the plain output head at layer 24 agrees with the final choice on 41.6% of
accepted tokens, and decisions settle at a median depth of 27 of 32 (CLAIMS.md A15).

## Log

- 2026-11-30: framed; bound stage done in research/deferred_verify_20261130 (arithmetic only).
- 2026-12-01: four of six prior-art papers read. LayerSkip's dependence on training for early exit agrees
  with the low chance I gave this. Rank moved below H06 and H02.
- 2026-12-01: `echo` read in full. It does exactly this (early layers per round, late layers once per
  buffer). I had framed the idea as new on 2026-11-30 from an unverified one-line note; reading the paper
  took one agent and settled it. The card stays open only as a pricing question, at rank 6.
- 2026-12-08: recorded from the 2026-12-01 idea panel ("three shallow rounds, one deep pass over whole trees"). Evidence critic: dead, since research/row_pilots_20261130 already ran a staged fork (4.75 against 4.46 tokens per round). Mechanism critic: wounded; with a perfect gate a three-tree cycle reaches about +12% to +18.5% by its arithmetic, under +20%. Cheapest test: a perfect-gate replay on run_logs/dflash_topk_sphinx_20261113/topk.pt.
- 2026-12-08: the owner brought an outside write-up ("U-shaped middle-layer skipping with a batched catch-up and a
  scratchpad surrogate", numbered H13 there). It is this card with the skipped band in the middle. Not run, by
  arithmetic: layers above a skipped band read wrong inputs in the fast rounds, so their verdicts and cache
  entries must be recomputed too, and the catch-up runs from the band to the top. The schedule therefore costs
  at least what this card's bound charges for the same number of fast layers. Skipping 8 layers (24 run) at the
  proposer's predicted 90% agreement gives -38.8% in research/deferred_verify_20261130/bound.csv; +20% needs
  97.5% agreement with only 16 layers run. Skipping the middle also removes the target features DFlash reads
  at layers 9, 16 and 23 (research/layer_contribution_20261130/README.md), which this card's bound does not
  charge. The scratchpad surrogate (a rank-128 stand-in for 10 to 16 layers) would have to reach the same
  97.5%, which A13 and A14's fitted patches did not approach.

<!-- checks
-38.8% = research/deferred_verify_20261130/bound.csv :: where shallow_layers=24, shallow_rounds_per_catch_up=3, agreement_per_token=0.9 -> gain_over_baseline_pct
+20% = research/deferred_verify_20261130/bound.csv :: where shallow_layers=16, shallow_rounds_per_catch_up=3, agreement_per_token=0.975 -> gain_over_baseline_pct ~ 0.5
-->

