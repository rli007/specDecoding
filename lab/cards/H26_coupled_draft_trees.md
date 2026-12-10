---
id: H26
title: Couple DFlash's independent slots into one joint by optimal transport, keeping its own probabilities exact
idea: Link DFlash's guesses with optimal transport
proposed_by: claude
so_far: No help (-0.2%)
cost: None left
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: closed
rank: 2
updated: 2026-12-09
owner:
ceiling: +34% tokens per round at 64 rows if rows were chosen perfectly from the saved top-10 lists (oracle, CLAIMS.md A12). The published path prior reaches +6.48% at 24 rows on the same lists (card H06).
prediction: Written before any run. Same saved NF4 lists, same 10,000-answer counts as card H06, 80 MT-Bench first turns, 24 rows. Headline arm `ot`, one lambda chosen out of fold from 0.3, 0.6 and 1.0: +7.5% to +9.5% tokens per round over DDTree, that is +1 to +3 points over the published prior (+6.48%). I give 40% that it beats the published prior by +1% paired. The contrast arm, which divides by the spine's prior instead, is secondary; I expect it within 1 point of `ot`.
kill_if: Neither `ot` nor `contrast` gains +1% tokens per round, paired, over the published path prior (arm `paper`) at 24 rows out of fold. Then how the prior is normalised does not matter and the card closes.
next: Nothing.
prior_art: dforktree, ddtree, dominotree
blocked_on:
outcome: no gain
result: At 24 rows the transport arm is -0.24% paired against the published prior (-1.16% to +0.72%; predicted +1 to +3 points) and the contrast arm -3.96%; the kill rule (+1% paired) is met.
learned: How the path prior is normalised does not matter; a principled coupling only reproduces the published damping. More selection needs new information, not better arithmetic on the same counts.
evidence: research/coupled_draft_20261209
claims:
---

## Mechanism

A block drafter gives each slot its own probabilities and no dependence between slots. The published fix
(`dforktree`) multiplies slot k's probability by a language prior exp(lambda T), where T compares the prior's
conditional with its unigram. The drafter's probability already reflects what the earlier slots probably say,
so that product counts the dependence twice; the published damping (0.3 on the spine, 0.6 off it) hides it.

The principled joint is the one closest to the prior whose slot marginals equal the drafter's own: entropic
optimal transport between neighbouring slots' candidate lists, solved by Sinkhorn scaling on tables of 17 by 17
(16 candidates and a tail class). In the tree the drafter's q_k(c) is replaced by the column scale v_k(c). A
token that only makes sense after an unlikely parent then stops being charged against the likely parent.

The contrast arm tests the opposite reading, that DFlash's slots describe its top-1 path only: off the spine it
adds lambda times (T under this parent minus T under the spine's parent).

Tokens per round moves; the work is on-chip arithmetic on small tables. The weight stream is untouched.

## Ceiling

CLAIMS.md A12: perfect choice from the top-10 lists. Nothing here can exceed what a 24-row tree can hold.

## Prior art

`dforktree` (read) is the method this changes by one normalisation; `ddtree` (read) is the baseline;
`dominotree` (read) conditions with a trained head. Web searches on 2026-12-09 for a Sinkhorn or transport
coupling of a drafter's slots found none; SpecTr uses transport for verification. LiLiCorr (NVIDIA) correlates
parallel drafts with a trained module and is not in the ledger; read it before any novelty claim.

## Plan

1. Replay on saved lists against DDTree and the published prior, same script, paired (free).
2. If it passes: the 100,000-answer counts of card H06 (about $6, owner's yes), then a fresh prompt set (H02).

## Log

- 2026-12-09: framed and claimed; the owner asked for exploration of directions that could carry a paper.
- 2026-12-09: run and closed. Transport -0.24%, contrast -3.96% against the published prior; kill rule met.

<!-- checks
-0.24% = research/coupled_draft_20261209/replay.csv :: where rows=24, arm=ot -> gain_vs_paper_pct
-3.96% = research/coupled_draft_20261209/replay.csv :: where rows=24, arm=contrast -> gain_vs_paper_pct
-->
