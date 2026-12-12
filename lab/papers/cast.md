---
key: cast
title: CAST: Cost-Aware Speculative Trees from One-Pass Block Drafters
authors: Jungseob Lee, Sugyeong Eo
year: 2026
id: arXiv:2610.00321
url: https://arxiv.org/abs/2610.00321
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: rows, background
one_line: CAST builds a cost-aware verification tree from a one-pass block drafter's candidates, choosing the tree width from measured latency.
---

## What it does

CAST packs the candidates a one-pass block drafter already scores into a tree and verifies it in one target pass, leaving the model, drafter and decoding rule unchanged. It adds candidates while the expected gain from the next one outweighs the added verification time, so width adapts to each deployment from a latency measurement. The abstract also proves the target output distribution is unchanged under greedy and sampled decoding.

## Setup

Not recorded.

## Numbers

- up to 43%: speedup over the standard chain at the predicted width, across eight settings (five domains, three GPU generations, two model families) (abstract claim)
- 2%: speedup of a 128-token tree over the standard chain where verification cost jumps at a kernel boundary (abstract claim)
- 20%: speedup of the tree at the predicted width in that same kernel-boundary case (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The paper is the one the record names, but the record's description ('a GPU kernel-boundary step, cite-only') misframes it. The abstract presents CAST as a method that packs drafter candidates into a verification tree and sets the tree width from a latency measurement, adding candidates while expected gain exceeds verification time. The kernel boundary appears only as an observation that makes the best width deployment-dependent. The 'tree sizer' label is consistent with the width-selection role.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: CAST
- As recorded (venue, year): not recorded (bib key lee2026cast)
- Repo says: Review: a GPU kernel-boundary step, cite-only; also listed among tree sizers that consume a measured t(N).
- Numbers the repo attributes to it (unverified): 'CAST shows one unexplained +24% jump at n=128 on one GPU, BF16 only' (review)
- How the repo got this: Review: 'cite-only'; threat 'downgraded' after verification.

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2610.00321 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2610.00321 (lab/fetch.py); nothing was read.
