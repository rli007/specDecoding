---
key: batchensemble
title: BatchEnsemble: An Alternative Approach to Efficient Ensemble and Lifelong Learning
authors: Yeming Wen, Dustin Tran, Jimmy Ba
year: 2020
id: arXiv:2002.06715
url: https://arxiv.org/abs/2002.06715
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: verification, background
one_line: It proposes a cheap ensemble method that shares most weights across members and adds a small per-member rank-one factor.
---

## What it does

BatchEnsemble makes each ensemble member's weight matrix the Hadamard product of a weight shared by all members and a per-member rank-one matrix, which keeps training and test costs far below a standard ensemble. The authors report accuracy and uncertainty competitive with ordinary ensembles on CIFAR, WMT14 and out-of-distribution tasks, and apply it to lifelong learning.

## Setup

Not recorded.

## Numbers

- 3X: test-time speedup for an ensemble of size 4, compared with a typical ensemble (abstract claim)
- 3X: memory reduction for an ensemble of size 4, compared with a typical ensemble (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: BatchEnsemble
- As recorded (venue, year): not recorded
- Repo says: 'The paired linear transforms are related to BatchEnsemble's low-cost transformations of shared weights.'
- How the repo got this: no statement

## Cited in

- research/row_pilots_20261130/README.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2002.06715 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2002.06715 (lab/fetch.py); nothing was read.
