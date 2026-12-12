---
key: taps-target-aware-prefix-tree-selection
title: TAPS: Target-Aware Prefix Tree Selection for Diffusion-Drafted Speculative Decoding
authors: Zhuoyu Wang, Junnan Huang, Xinyu Chen
year: 2026
id: arXiv:2606.00487
url: https://arxiv.org/abs/2606.00487
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-11
bears_on: rows
one_line: A method that selects a prefix-closed draft subtree for verification using acceptance estimates derived from a diffusion drafter's marginals.
---

## What it does

Diffusion drafters predict several future tokens in one pass, which shifts the bottleneck to verification of large draft trees. The authors argue existing diffusion-tree methods rank nodes by marginal probability, although verification is prefix-conditioned. TAPS turns diffusion marginals into path-conditioned acceptance estimates and selects a compact prefix-closed subtree under a fixed verification budget.

## Setup

Not recorded.

## Numbers

- up to 7.9x: lossless end-to-end speedup over vanilla autoregressive decoding (abstract claim)
- 1.36x: speedup over the state-of-the-art DFlash (abstract claim)
- 1.74x: speedup over the state-of-the-art DDTree (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-11: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2606.00487 (lab/fetch.py); nothing was read.
