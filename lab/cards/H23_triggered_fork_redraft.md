---
id: H23
title: A second drafter pass only on rounds whose early slots are unsure, conditioned on the top fork tokens
idea: Draft a second time when the first guess is unsure
proposed_by: owner
so_far: +1.2% at best
cost: None left
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: closed
rank: 9
updated: 2026-12-08
owner:
ceiling: Untriggered, at fork depth 1 with the top 3 and fresh-block quality, +14.10% tokens per round at 24 rows but -4.13% tokens/s once the second drafter pass is charged on every round (research/conditional_blocks_20261201/ceiling.csv, arm self-3). A trigger that skips confident rounds keeps the cost off most rounds; the first rung bounds what is left.
prediction: Written before any run. Offline upper bound, NF4 DFlash lists, 80 MT-Bench first turns, the conditioned block granted the quality of a fresh block anchored at the fork (fresh target features too), wrong branches keep the ordinary lists, the second pass charged on triggered rounds at 31.48 ms plus 0.168 ms per conditioned drafter row. Grid: trigger threshold 0.5 to 0.9 on the top-1 probability, fork tokens B = 2, 3 or 4, fork depth 1 only or the earliest unsure depth among 1 to 3; rows 24, 32, 48, 64; the setting chosen on four folds and scored on the fifth. (1) The best out-of-fold setting gains +1% to +5% tokens/s over DDTree at 24 rows (22.29 tokens/s). (2) On the rounds it triggers, at 48 rows, it adds +0.5 to +1.0 accepted tokens over DDTree at 48 rows on the same rounds. (3) It triggers on 30% to 60% of rounds.
kill_if: The best out-of-fold priced upper bound is under +5% tokens/s at every row count. A frozen drafter keeps perhaps a quarter to a half of the fresh-block gain (H14 critics), so under +5% at the bound leaves nothing for a GPU run; close without one. The proposer's own rule, recorded beside it: under +0.40 accepted tokens per triggered round at 48 rows.
next: Nothing. Reopen only if a drafter pass gets much cheaper (H10) or the conditioned blocks can ride in the target pass.
prior_art: dforktree, dflash, multi-future-drafting-mixture-block-draf, contextual-correction-of-parallel-drafts, dominotree
blocked_on:
outcome: no gain
result: The best out-of-fold setting gains +1.16% tokens/s over DDTree at 24 rows at the upper bound (95% interval -0.09% to +2.54%; predicted +1% to +5%); the kill rule (under +5% at every width) is met. It adds +1.0447 tokens per triggered round at 48 rows in its most favourable setting (predicted +0.5 to +1.0; the proposer's rule needed +0.40) and triggers on 87.3% of rounds at 24 rows (predicted 30% to 60%).
learned: Conditioning on the drafter's own fork tokens buys about +17% tokens per round at the bound, but the gain is spread over nearly every round that is not near certain, so a trigger cannot keep the 18% serial second pass off most rounds.
evidence: research/fork_redraft_20261208
claims: none
---

## Mechanism

Proposed by the owner on 2026-12-08 from an outside write-up ("Entropy-triggered fork-batched two-stage DFlash",
numbered H16 there; renumbered here because H16 is taken). DFlash scores the 12 slots of a block independently,
so after a real fork at an early slot the later slots average over both branches. When the top-1 probability at
one of the first slots falls below a threshold, a second drafter pass runs B blocks, each conditioned on the
trunk up to the fork and one of the top B fork tokens, and the tree is built from those branch lists. Confident
rounds run the ordinary tree. The term that moves is tokens per round; the cost is a second, serial drafter pass
(16% of the round) on triggered rounds. The binding resource (target weight stream) is unchanged.

Not the same as H14: H14 put conditioned blocks in idle rows of the next round's single pass, using the previous
block's stale list as the source of fork tokens (38% hit rate for the top 3). Here the source is the current
block's own list (91% hit rate for the top 3 at slot 1) and the price is a second pass, paid only when unsure.

## Ceiling

research/conditional_blocks_20261201/ceiling.csv: self-3 (always, depth 1, top 3) +14.10% tokens per round at
24 rows, -4.13% tokens/s priced. The second pass adds 37.03 ms to a 194.80 ms round (19%).

## Prior art

DForkTree (read, see lab/papers/dforktree.md) re-scores DFlash's lists with a path prior in one pass; it does not
re-run the drafter. The multi-future drafting and DominoTree records condition later slots on earlier tokens
inside one drafter pass with a trained drafter. What is left for us: a training-free, trigger-gated second pass
priced on Sphinx.

## Plan

1. Offline upper bound on the saved lists (CPU, minutes): research/fork_redraft_20261208/ceiling.py.
2. If it passes: feed the frozen drafter blocks whose first slots hold the true fork token (one A100 run of the
   drafter harness, about H10's size; needs the owner's yes) and replace the fresh-block grant with its lists.

## Log

- 2026-12-08: framed from the owner's write-up; prediction and kill rule written before the replay.
- 2026-12-08: rung 1 run (owner's "try them"). research/fork_redraft_20261208: best out-of-fold +1.16% tokens/s at
  24 rows (interval -0.09% to +2.54%), +17.42% tokens per round, triggered on 87.3% of rounds; 64 rows -3.43%.
  Closed at the bound, no GPU run.

<!-- checks
+1.16% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> gain_vs_ddtree24_pct
-0.09% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> gain_lo95
+2.54% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> gain_hi95
+17.42% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> tokens_per_round_gain_vs_ddtree_same_rows_pct
87.3% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> triggered_share_pct
-3.43 = research/fork_redraft_20261208/out_of_fold.csv :: where rows=64 -> gain_vs_ddtree24_pct
-->
