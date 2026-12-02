---
key: graft-dlm
title: GRAFT: Adaptive DLM-Based Draft Tree Construction with Target-Distilled Edge Scoring
authors: Xuming Ye, Zeming Ma, Runjie Yu et al.
year: 2026
id: arXiv:2608.20375
url: https://arxiv.org/abs/2608.20375
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: rows, drafters
one_line: GRAFT builds DLM-based speculative draft trees by scoring target-compatible edges and sizing the per-round budget against verification cost.
---


## What it does

The abstract says tree-based speculative decoding is incompatible with DLM drafters such as DFlash, which yield all future-position distributions in one forward pass. It describes DDTree as the prior bridge, using a fixed node budget. GRAFT adds Target-Distilled Edge Scoring (TDES) and State-Aware Budget Allocation (SABA), which sets the per-round tree budget by balancing expected draft gain against verification cost.

## Setup

Not recorded.

## Numbers

- 2.13x-6.36x: end-to-end speedup over autoregressive decoding, across multiple models and tasks (abstract) (abstract claim)
- less than 0.5 ms: added overhead per round (abstract) (abstract claim)
- about 1.4%: of target-model verification latency, the per-round overhead (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: GRAFT-DLM [memory note only]; GRAFT-DLM
- As recorded (venue, year): not recorded
- Repo says: 'distinct from retrieval Graft 2605.20104': 'builds trees from DLM per-position distributions, per-round budget vs verify cost (SABA)'.
- Repo says: 'distinct from retrieval Graft 2605.20104'; 'builds trees from DLM per-position distributions, per-round budget vs verify cost (SABA)'.
- Numbers the repo attributes to it (unverified): '2.13-6.36x'
- Numbers the repo attributes to it (unverified): '2.13-6.36x' (memory).
- How the repo got this: 'Web survey 2026-10-08'
- How the repo got this: 'Web survey 2026-10-08'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-frontier-survey-2026-10-08.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2608.20375 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
