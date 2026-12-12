---
key: d-pace
title: D-PACE: Dynamic Position-Aware Cross-Entropy for Parallel Speculative Drafting
authors: Tianyu Wu, Yu Yao, Zhenting Qi et al.
year: 2026
id: arXiv:2605.18810
url: https://arxiv.org/abs/2605.18810
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters
one_line: Trains parallel drafters with a cross-entropy loss whose per-position weights adapt during training to the positions limiting acceptance.
---

## What it does

Notes that fixed position-dependent weighting schedules in multi-token drafter losses do not adapt as the positions limiting acceptance change during training, for parallel drafters such as DFlash. D-PACE derives per-position weights from a differentiable surrogate of expected accepted draft length and shifts training signal toward positions currently limiting acceptance.

## Setup

Not recorded.

## Numbers

- 2.3%: measured training-time overhead (abstract claim)
- 6 benchmarks, 2 Qwen3-4B draft depths, 2 decoding temperatures, 2 additional target models: evaluation setup (counts, not results) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Same work, but the record's wording is not on the page. 'Useful-prefix surrogate' does not appear. The abstract says per-position training weights are derived from a differentiable surrogate of expected accepted draft length, matching each position's weight to its log-probability gradient contribution.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: D-PACE [outside assigned sources]; D-PACE
- As recorded (venue, year): not recorded
- Repo says: 'derives adaptive position weights from a useful-prefix surrogate'.
- How the repo got this: no statement

## Cited in

- research2/specmquant_20260929/briefing/useful_compute_directions.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2605.18810 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2605.18810 (lab/fetch.py); nothing was read.
