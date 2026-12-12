---
key: batch-wise-adaptive-pruning-periodic-neu
title: Batch-wise Adaptive Pruning: Periodic Neuron Activation-Aware Weight Pruning for Language Reasoning Model
authors: Yongmin Kim, Shota Takashiro, Yusuke Iwasawa et al.
year: 2026
id: arXiv:2608.14003
url: https://arxiv.org/abs/2608.14003
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: Prunes FFN neurons for a whole batch with periodically refreshed top-k masks and an activation memory, training-free, for reasoning models.
---

## What it does

The abstract says batched inference forces one pruning mask across samples, and threshold-based adaptive pruning then loses its calibrated sparsity and collapses on reasoning tasks. The proposed training-free method replaces thresholds with periodic top-k selection over aggregated scores and adds an activation memory that accumulates importance across update phases.

## Setup

Not recorded.

## Numbers

- 39.7 percentage points: average-accuracy gain over the previous adaptive pruning SOTA, at batch size 4 and 50% target sparsity on DeepSeek-R1-Distill-Qwen-7B (abstract) (abstract claim)
- 1.40x: speedup over dense inference at 50% actual sparsity (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2608.14003 (lab/fetch.py); nothing was read.
