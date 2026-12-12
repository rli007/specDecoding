---
key: 3-model-speculative-decoding
title: 3-Model Speculative Decoding
authors: Sanghyun Byun, Mohanad Odema, Jung Ick Guack et al.
year: 2025
id: arXiv:2510.12966
url: https://arxiv.org/abs/2510.12966
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-11
bears_on: rows
one_line: The paper inserts a qualifier model between a small drafter and a large target in speculative decoding, using relaxed acceptance to speed up generation.
---

## What it does

The abstract proposes Pyramid Speculative Decoding, which inserts an intermediate qualifier model between a small draft model and the target. It uses fuzzy acceptance with relaxed divergence thresholds at each stage. The authors report that a 1B draft with an 8B target minimally trades target quality for throughput.

## Setup

Not recorded.

## Numbers

- up to 1.91x: generation speed over standard speculative decoding (abstract claim)
- 124 tokens per second: throughput on a consumer GPU (RTX 4090) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-11: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2510.12966 (lab/fetch.py); nothing was read.
