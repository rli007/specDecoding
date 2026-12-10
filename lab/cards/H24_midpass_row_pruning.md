---
id: H24
title: Enter the target with 64 rows and prune to the likely rows after a few layers
idea: Start with 64 branches and drop the weak ones partway
proposed_by: owner
so_far: +6.3% at best, with a perfect picker; waits for H06
cost: About $3
kind: hypothesis
thread: 1 row price
serves: lossless-gain
status: parked
rank: 12
updated: 2026-12-08
owner:
ceiling: With a perfect, free probe and the 64-row DDTree yield, 64 rows for 8 layers, 24 for 8 and 12 for 16 gives +6.28% tokens/s over DDTree at 24 rows; pruning to 12 rows before the first layer, the most any probe could do, gives +13.85% (research/midpass_compaction_20261208/bound.csv).
prediction: Not run. If it is: a probe on layer-8 states and DFlash scores keeps under 85% of the accepted tokens within 24 rows on held-out prompts, because the target's choice settles at median layer 27 of 32 on accepted edges (CLAIMS.md A15).
kill_if: A probe at layer 12 or earlier keeps under 85% of the accepted-path tokens within 24 rows on held-out prompts (the proposer's rule), or the priced result with the probe's losses is under +5%.
next: Wait for H06. The prize is the 64-row yield over the 24-row yield; if path priors widen that gap, re-price this table with the new yields (free), then decide on a probe run (one Modal A100 run dumping layer 4 to 16 states of 64-row passes, about $3, owner's yes needed).
prior_art: echo, where-draft-trees-lose-target-mass-exit
blocked_on: H06's 64-row yield; and the compiler author's answer on the cost of moving rows and rebuilding the tree mask mid-pass (not priced anywhere).
outcome:
result:
learned:
evidence: research/midpass_compaction_20261208
claims:
---

## Mechanism

Proposed by the owner on 2026-12-08 from an outside write-up ("In-flight mid-pass tree pruning", numbered H14
there; renumbered because H14 is taken). Weights stream once per layer whatever the width, so a row's price is
its vector work (softmax, attention matmuls, norms, re-quantization) in every layer. Pruning rows after layer k
removes that work for the later layers. Lossless: a pruned row that would have been accepted only shortens the
round. The term that moves is verify ms at a fixed tree; the binding resource (the weight stream) is unchanged.

## Ceiling

research/midpass_compaction_20261208/bound.csv: the proposal's schedule gives +6.28% tokens/s with a perfect,
free probe; pruning to 12 rows before the first layer gives +13.85%.
<!-- checks
+6.28% = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 8, 24 for 8, 12 for 16 (proposal)" -> gain_vs_ddtree24_pct
+13.85% = research/midpass_compaction_20261208/bound.csv :: where schedule="64 for 0 layers, then 12" -> gain_vs_ddtree24_pct
-->

The earlier form, compaction with advance knowledge of the
committed path, was priced on 5 prompts in research/layer_contribution_20261130 (+13.3% from the first layer,
25.79 tokens/s after four full-width layers).

## Prior art

ECHO (echo) runs early layers per round and late layers once per buffer; read in full for card H04. The
early-exit-for-trees record (where-draft-trees-lose-target-mass-exit) is the closest on pruning branches by an
intermediate signal. Neither prices row compaction on a systolic array.

## Plan

1. Ceiling (done, free).
2. After H06: re-price with the new 64-row yield (free).
3. Probe pilot on saved-type hidden states (Modal, about $3, owner's yes).

## Log

- 2026-12-08: framed from the owner's write-up; ceiling computed; parked behind H06 and the row-move cost.

