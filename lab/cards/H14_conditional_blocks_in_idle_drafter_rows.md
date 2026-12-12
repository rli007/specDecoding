---
id: H14
title: Path-conditioned candidate lists from idle rows of the same drafter pass
idea: Use the drafter's idle rows for extra guesses
proposed_by: claude
so_far: +1% at best
cost: None left
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: closed
rank: 6
updated: 2026-12-01
owner:
ceiling: Not bounded yet; the first rung is the bound. The loosest ceiling is perfect selection from the saved top-10 lists, +34% tokens per round at 64 rows (CLAIMS.md A12); this idea can only reach the part of that gap that one or two conditioning tokens recover.
prediction: Written before any run. Offline ceiling, NF4, 80 prompts, 24 rows: if a block with two clean tokens were as good as a fresh block anchored one token later, and the conditioning tokens are the top 3 of the previous block's stale list, tokens per round rise by +3% to +6%. With the true next token always among the hypotheses (an oracle on the hypothesis) the ceiling is +8% to +14%. I expect to close this at the bound; about 25% chance that the stale-hypothesis ceiling exceeds +8%.
kill_if: The stale-hypothesis ceiling is under +5% tokens per round at 24 rows on the 80 prompts (close with no GPU run). If it passes: on validation prompts the frozen drafter given two clean tokens must rank the true following token first at least 80% as often as a fresh block anchored one token later; otherwise close.
next: Nothing. Reopen only with a source of first-token hypotheses that exists before the drafter pass and holds the true token far more often than 38%.
prior_art: multi-future-drafting-mixture-block-draf, contextual-correction-of-parallel-drafts, dominotree, dforktree, pctree, treeflash, dflash
outcome: no gain
result: The previous block's top 3 as hypotheses gives at most +3.90% tokens per round at 24 rows (predicted +3% to +6%) and +1.03% after pricing. The kill rule (under +5%) is met for the top 3, the number the prediction names; the top 5 reads +5.38%, needs 67 drafter rows and prices at +0.61% with an interval that includes zero. With the true first token always known the ceiling is +15.18% (predicted +8% to +14%).
learned: Conditioning the drafter on the true first token would be worth about +15% tokens per round, but the one pre-pass source tested, the previous block's list, holds that token only 38% of the time (top 3), and a second drafter pass costs more than its tokens return. An on-chip prior as the source was not tested.
evidence: research/conditional_blocks_20261201
claims: CLAIMS.md C
---

## Mechanism

The drafter scores the 12 positions of a block independently, so a tree built from its lists cannot tell
which candidate at position 2 goes with which at position 1. In 79% of rounds the right token was in a
list but on no kept path (CLAIMS.md A12). Published fixes add a correction step along each branch, which on
this hardware means more sequential work, or a prior from counted text (card H06).

A drafter pass uses 12 of the array's 64 rows, and a pass costs what it streams, not how many rows ride in
it. So put extra blocks in the idle rows of the **same** pass: blocks whose first one or two masked
positions are replaced by hypothesised tokens. Each returns candidate lists that are conditioned on its
hypothesis. The tree then uses the conditioned lists under the branches that match a hypothesis and the
ordinary lists elsewhere. No extra weight stream; about 36 extra drafter rows.

The hypotheses must be known before the pass, so they cannot come from the pass's own output. They come
from the previous block's lists for the same positions ("stale": made without the correction token), or
from an on-chip prior.

Two things have to hold: the stale hypotheses must contain the true token often enough, and the frozen
drafter, trained with exactly one clean token per block, must make use of a second one. `tokens per round`
moves; `draft ms` grows only by the extra rows.

Binding resource: weight traffic. This idea does not relieve it; it uses rows the stream already paid for.
Its advantage over published path-conditioned drafters is specific to a weight-bound array: on a GPU the
extra blocks cost compute.

## Ceiling

To be computed (rung 1): replay the saved lists, giving depth 2 and beyond the list that a fresh block
anchored at the true first token produced (position d-1 of the block one offset later). That grants the
conditioned block full target features for its extra clean token, so it is an upper bound.

## Prior art

All from the ledger; the ones marked abstract are not read in full, so no number is quoted from them.

- `multi-future-drafting-mixture-block-draf` (abstract): mixture block drafters that draft several coherent
  futures in one pass. Closest in spirit; it trains the drafter.
- `contextual-correction-of-parallel-drafts` (abstract): a parallel re-scoring step using compatibility with
  neighbouring positions.
- `dominotree`, `dforktree`, `pctree` (read): path-dependent correction, a counted path prior, parent-conditioned
  scoring. `treeflash` (abstract): a small previous-token MLP on a block drafter.
- `dflash` (read): the drafter; trained with one clean anchor token per block.

What is left: whether a frozen block drafter conditions on extra clean tokens with no training, and
whether idle rows of a weight-bound pass make that free.

## Plan

1. Free: the ceiling replay, baseline in the same script, bootstrap over prompts.
2. If the ceiling clears +5%: one small Modal run on validation prompts that feeds the frozen drafter blocks
   with two clean tokens (the true next token, then a wrong but plausible one) and records top-1 and top-10
   hit rates at the following positions, against ordinary blocks and fresh blocks.
3. If the drafter conditions: a replay with real conditioned lists on fit and validation folds, priced with
   the extra rows; test folds once.

## Log

- 2026-12-01: framed. The idea came from looking at where rows are idle: 52 of 64 in every drafter pass.
- 2026-12-01: rung 1 ran (free, CPU, 80 prompts, NF4, oracle replay; `research/conditional_blocks_20261201/ceiling.py`).
  Predicted +3% to +6% tokens per round for the top 3 stale hypotheses; observed +3.90% at 24 rows
  (interval +3.03 to +4.73), +1.03% after charging the extra drafter rows. The kill rule (under +5%) is met.
  Predicted +8% to +14% with the true first token always available; observed +15.18%, a little above my range.
  Why it fails: the previous block's list holds the true next token in its top 3 only 38.1% of the time,
  because that list was made without the correction token. This block's own top 3 holds it 91.4% of the
  time, but that needs a second drafter pass, which prices at -4.13% even at ceiling quality.
  Decision: close, no GPU run. What is worth keeping is the decomposition: fresh-block-quality lists
  conditioned on one, two, three or all earlier tokens would give +15.18%, +26.09%, +36.15% and +63.98%
  tokens per round at 24 rows. These are reference values for conditioning the drafter itself; the ceiling
  for a scorer over DFlash's own lists stays the perfect selection of CLAIMS.md A12.

<!-- checks
+3.90% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> tokens_per_round_gain_pct
+3.03 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> tpr_gain_lo95
+4.73 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> tpr_gain_hi95
+1.03% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> gain_pct_priced
+15.18% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-1 -> tokens_per_round_gain_pct
38.1% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> hypothesis_hit_rate * 100
91.4% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=self-3 -> hypothesis_hit_rate * 100
-4.13% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=self-3 -> gain_pct_priced
+26.09% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-2 -> tokens_per_round_gain_pct
+36.15% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-3 -> tokens_per_round_gain_pct
+63.98% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-12 -> tokens_per_round_gain_pct
-->
- 2026-12-01: independent audit (two lenses, ten agents). Seven objections upheld, none overturning the
  verdict. Changes made: the README now quotes the kill rule verbatim and says it is met for the top 3 only,
  with the top 5 at +5.38% closing on the priced ceiling; the priced numbers carry their intervals and the
  row-count assumption (11 rows per conditioned block; 12 or 13 would give +0.77% or +0.52%); "no source
  known before the pass" became "the one source tested"; and the four oracle numbers are called reference
  values for conditioning the drafter, not a ceiling for a scorer over DFlash's own lists. The audit also
  noted that this card was not committed before its run, so the files cannot show the prediction came first.

<!-- checks
+5.38% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-5 -> tokens_per_round_gain_pct
+0.77% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> gain_pct_priced_12_rows_per_block
+0.52% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> gain_pct_priced_13_rows_per_block
-->
- 2026-12-08: recorded from the 2026-12-01 idea panel. Its variant takes the first-token guesses from lookahead rows instead of the previous block. Both critics: wounded; the conditioned block cannot have target features for the guessed token, so a frozen drafter keeps perhaps a quarter to a half of the granted gain (their estimate: +2% to +6% tokens per round). The decisive test, not run: feed the frozen drafter blocks whose first slot holds the true token and replay their lists (one A100 run of the drafter harness, about the H10 size).
