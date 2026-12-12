---
key: d3tree-learning-to-prune-block-diffusion
title: D3Tree: Learning to Prune Block-Diffusion Draft Trees for Efficient Verification
authors: Hong Nie, Zhangchi Gao, Jun Yu et al.
year: 2026
id: arXiv:2611.11371
url: https://arxiv.org/abs/2611.11371
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: verification
one_line: D3Tree trains a small head to decide which nodes of a block-diffusion draft tree get verified, so verification cost adapts to load.
---

## What it does

D3Tree learns which nodes of a block-diffusion draft tree are worth verifying, using a small tree-size head that predicts conditional survival and thresholds the scores into an ancestor-closed subtree. Under light load it verifies whole trees, and under heavy load it allocates one batch-wide node budget sized to the target's matrix-multiplication tiles. The abstract evaluates six vision-language verifiers on 17 text and multimodal benchmarks.

## Setup

Not recorded.

## Numbers

- 3.2-4.0x: speedup over autoregressive decoding for one request (abstract) (abstract claim)
- 1.3-1.8x: speedup at 64 concurrent requests (abstract) (abstract claim)
- 70 of 72: load settings where D3Tree is fastest (abstract) (abstract claim)

## What it means for us

Opened in part on 2026-12-09 (method and main results, one reader). Its judge scores a candidate from the drafter's state, the candidate word and the drafter's probability, so a word gets the same score whatever came before it: it cannot tell "New York" from "New Angeles". With one request it keeps the whole tree, so it saves work under load and does not raise tokens per round. Card H34 wants the opposite use: pick better branches from a larger pool.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2611.11371 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2611.11371 (lab/fetch.py); nothing was read.
