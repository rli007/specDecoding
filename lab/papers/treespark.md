---
key: treespark
title: TreeSpark: Calibrated, Load-Adaptive Draft Trees for Semi-Autoregressive Speculative Decoding
authors: Huapeng Zhou, Huayu Wang, Xinyu Wang
year: 2026
id: arXiv:2609.22098
url: https://arxiv.org/abs/2609.22098
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: rows
one_line: Grows speculative draft trees best-first using calibrated parent-conditioned acceptance estimates, shrinking back to a chain under heavy serving load.
---

## What it does

Block drafters emit a whole draft block in one pass, but trees built from per-position marginals ignore which parent a candidate extends, so wider trees add mis-ranked nodes on semi-autoregressive drafters. TreeSpark reads a parent-conditioned distribution from the drafter's existing Markov head, calibrates it into an edge-acceptance estimate, and lets path survival govern expansion, per-round stopping and load-adaptive serving. The abstract states that sampling stays lossless at any temperature.

## Setup

Not recorded.

## Numbers

- 15-25%: more draft tokens accepted per round than a tuned chain on the same drafter (abstract claim)
- 8-14%: faster single-request wall-clock decoding than the tuned chain on the same drafter (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: TreeSpark
- As recorded (venue, year): not recorded
- Repo says: CLAIMS A12 only: 'a properly trained head (DSpark's Markov head, TreeSpark's trees) may do better'. The README that A12 cites as its source does not contain the name.
- How the repo got this: no statement

## Cited in

- CLAIMS.md

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2609.22098 (lab/fetch.py); nothing was read.
- 2026-12-01: merged with the stub that the repo had under this name; one record per paper.
