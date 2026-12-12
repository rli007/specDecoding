---
id: H27
title: Draft with operations, not bytes: a small recurrent drafter sized for a chip where only DRAM traffic costs
idea: A tiny drafter that guesses word by word
proposed_by: claude
so_far: Published already and probably too weak; waits for H33
cost: $5 to $10
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: parked
rank: 9
updated: 2026-12-09
owner:
ceiling: A free drafter gives +19.28% tokens/s at DFlash's acceptance; a byte-light design at 7.85 ms gives +13.81% at equal acceptance and +25.19% with 10% more accepted tokens (research/onchip_drafter_20261209/bound.json; bound, no drafter trained).
prediction: Written before any training. Drafters of about 2, 8, 32 and 128 MB (4-bit) trained on the same target features and text, scored at 24 rows on held-out prompts: tokens/s peaks at 32 MB or below, and the best one beats DFlash + DDTree by +3% to +12% tokens/s. I give 40% that it beats DFlash at all, and 15% that it reaches +20%.
kill_if: No drafter of 128 MB or less commits enough tokens per round at 24 rows on validation prompts to match DFlash + DDTree in tokens/s after pricing. Then large drafters earn their bytes and the card closes.
next: Nothing until card H33 reports.
prior_art: redrafter, dspark, domino, dominotree, eagle-3, dflash
blocked_on: Card H33, the hybrid the owner chose to plan instead.
evidence: research/onchip_drafter_20261209
---

## Mechanism

`speedup = tokens per round x plain ms / (verify ms + draft ms)`. Drafting is 16% of a round because the DFlash
drafter streams about 1 GB. On a GPU a drafter's cost is its sequential operations, so published designs run wide
layers once. Here the binding resource is DRAM traffic, and reusing a small set of weights many times is nearly
free, so the best drafter should be narrow, recurrent and autoregressive. That changes both terms: draft ms falls,
and because each step sees the tokens before it, the tree no longer has to guess which candidates go together.
The paper's question would be how many bytes a drafter should be, answered as a measured curve of tokens/s against
drafter bytes across bandwidths. Control: the same drafters priced as GPU work. The advantage should shrink as
bandwidth grows.

## Ceiling

research/onchip_drafter_20261209/bound.json: +19.28% for a free drafter, +13.81% at equal acceptance, +25.19% at 10%
more. Not priced: attention state, launch overheads, the vector unit.

<!-- checks
+19.28% = research/onchip_drafter_20261209/bound.json :: free_drafter_gain_pct
+13.81% = research/onchip_drafter_20261209/bound.json :: gain_pct_by_acceptance["1"]
+25.19% = research/onchip_drafter_20261209/bound.json :: gain_pct_by_acceptance["1.1"]
-->

## Prior art

Read on 2026-12-09. `redrafter` (read) already shares one small recurrent drafter across positions and runs it on
memory-bound devices, so that part is not new. It never reports its drafter's size. `dspark` (read) keeps a parallel
block and adds a small head that sees the previous token; its 2-layer version beats a 5-layer DFlash in accepted length
on an unstated precision, with chains. `domino` (abstract) and `dominotree` (read) do the same with a recurrent head.
`eagle-3` (abstract) is autoregressive with a full decoder layer; `dflash` (read) is the baseline. None asks how many
bytes a drafter should be, on a machine where bytes are the cost. Four web searches on this question found none; that is
not a survey.

## Plan

1. Bound (done, free).
2. /survey: ReDrafter in full; on-chip and byte-sized drafters (free).
3. Modal pilot: target features on the 10,000 saved answers, four drafter sizes, scored on validation prompts
   (owner's yes; stop after the 8 MB drafter if it commits under 3 tokens per round).
4. If it passes: compile the drafter, then the full curve across bandwidths.

## Log

- 2026-12-09: framed after the owner asked for a direction that could carry a paper. Bound computed first.
- 2026-12-09: ReDrafter read in full. A purely recurrent drafter now looks unlikely: it needs 3.816 tokens per round to
  break even, and ReDrafter commits 2.73 to 3.09 at tree sizes that bracket ours (another model and dataset, so weak
  evidence). My chance that the recurrent design beats DFlash falls from 40% to about 15%; the prediction above stays as
  written. A hybrid looks better: two DFlash layers plus a small head that sees the previous token. Priced at 19.13 ms
  (bound, nothing trained), it gives +6.77% tokens/s at DFlash's acceptance, +17.45% at 10% more tokens and -3.91% at
  10% fewer. Proposed to the owner as the pilot in place of the recurrent one.

<!-- checks
3.816 = research/onchip_drafter_20261209/hybrid.json :: recurrent_break_even_tokens_per_round
19.13 = research/onchip_drafter_20261209/hybrid.json :: layers["2"].draft_ms
+6.77% = research/onchip_drafter_20261209/hybrid.json :: layers["2"].gain_pct_by_acceptance["1"]
+17.45% = research/onchip_drafter_20261209/hybrid.json :: layers["2"].gain_pct_by_acceptance["1.1"]
-3.91% = research/onchip_drafter_20261209/hybrid.json :: layers["2"].gain_pct_by_acceptance["0.9"]
2.73 = lab/papers/redrafter.md :: "2.73 at beam width 4"
3.09 = lab/papers/redrafter.md :: "3.09 at 16"
-->
- 2026-12-09: the owner asked for the hybrid to be written up; it is card H33. This card is parked behind it.
