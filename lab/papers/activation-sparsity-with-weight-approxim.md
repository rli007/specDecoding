---
key: activation-sparsity-with-weight-approxim
title: Activation Sparsity with Weight Approximation for Faster LLM Decoding on Offloaded Weights
authors: JuneHyung Kim, Sankeerth Durvasula, Nandita Vijaykumar
year: 2026
id: arXiv:2610.02598
url: https://arxiv.org/abs/2610.02598
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: SpAx speeds up LLM decoding with offloaded weights by fully reading, approximating, or skipping each weight according to its activation magnitude.
---

## What it does

The paper proposes SpAx, which for LLM decoding with offloaded weights replaces the binary keep-or-skip choice for each weight with three options: keep the full weight, read a compressed approximation, or skip it. The authors report decode speedups over the dense baseline with CPU-offloaded and flash-offloaded weights, at up to 10% WikiText-2 perplexity increase.

## Setup

Not recorded.

## Numbers

- 3.86X average (up to 5.57X): decode speedup with CPU-offloaded 16-bit weights, at a WikiText-2 perplexity increase of at most 10% (abstract claim)
- 2.06X average (up to 2.74X): decode speedup with CPU-offloaded 4-bit weights, at the same perplexity limit (abstract claim)
- 3.31X average (up to 4.81X): decode speedup with flash-offloaded weights (bit width not stated explicitly for this figure) (abstract claim)
- 1.54X average (up to 2.03X): decode speedup with flash-offloaded weights (bit width not stated explicitly for this figure) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2610.02598 (lab/fetch.py); nothing was read.
