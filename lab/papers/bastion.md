---
key: bastion
title: Bastion: Budget-Aware Speculative Decoding with Tree-structured Block Diffusion Drafting
authors: Soowon Oh, Nam Cao, Yujin Kim et al.
year: 2026
id: arXiv:2605.29727
url: https://arxiv.org/abs/2605.29727
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: rows
one_line: Builds per-query draft trees for block-diffusion speculative decoding, sizing each tree by a hardware-aware cost model, and reports up to 6.61x speedup.
---

## What it does

Bastion is a training-free speculative decoding framework that builds query-dependent draft trees for block-diffusion drafters instead of using static topologies. It combines an acceptance surrogate based on path confidence, an online latency estimator calibrated to a roofline model, and adaptive best-first expansion. The tree grows until marginal gains no longer justify incremental verification cost.

## Setup

Not recorded.

## Numbers

- up to 6.61x: Speedup over standard autoregressive decoding, across diverse benchmarks and GPU architectures (no model named in the abstract) (abstract claim)
- 39%: Outperformance over state-of-the-art block-diffusion baselines (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Bastion
- As recorded (venue, year): not recorded
- Repo says: Named once: tree sizers that consume a measured t(N) 'now also include EAGLE-4 ..., CAST, Bastion'.
- How the repo got this: no statement

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2605.29727 (lab/fetch.py); nothing was read.
- 2026-12-01: merged with the stub that the repo had under this name; one record per paper.
- 2026-12-11: arXiv returned this title for 2605.29727 (lab/fetch.py); nothing was read.
