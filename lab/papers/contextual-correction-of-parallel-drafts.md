---
key: contextual-correction-of-parallel-drafts
title: Contextual Correction of Parallel Drafts for Speculative Decoding
authors: Roy Eisenstadt, Harel Lidar, Tal Gonen et al.
year: 2026
id: arXiv:2610.12570
url: https://arxiv.org/abs/2610.12570
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: rows
one_line: Proposes a lightweight parallel re-scoring step that picks tokens from multiple candidates per draft position using compatibility with neighboring positions.
---

## What it does

The paper introduces DCOCO, a lightweight mechanism that restores intra-block dependencies in parallel diffusion drafts. It keeps several candidate tokens per draft position and evaluates their contextual compatibility across adjacent positions in parallel, without committing to each position's top prediction. The abstract reports the highest average throughput across four verifier backbones and ten benchmarks, and an advantage under concurrent serving.

## Setup

Not recorded.

## Numbers

- up to 6.6x: Speedup over vanilla decoding (abstract's headline; the abstract does not name the configuration) (abstract claim)
- 6-23%: Advantage over the strongest competing method across 4-32 concurrent requests (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2610.12570 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2610.12570 (lab/fetch.py); nothing was read.
