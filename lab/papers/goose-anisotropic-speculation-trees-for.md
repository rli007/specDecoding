---
key: goose-anisotropic-speculation-trees-for
title: Goose: Anisotropic Speculation Trees for Training-Free Speculative Decoding
authors: Tao Jin, Phuong Minh Nguyen, Naoya Inoue
year: 2026
id: arXiv:2604.02047
url: https://arxiv.org/abs/2604.02047
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-11
bears_on: rows
one_line: The paper proposes a training-free speculative decoding method that builds an asymmetric tree from n-gram and forward-pass token sources under a fixed verification budget.
---

## What it does

The abstract argues that when two training-free token sources differ strongly in acceptance rate, the optimal speculation tree is asymmetric, with a deep chain for reliable tokens and wide branches for unreliable ones. It presents GOOSE, a training-free adaptive spine-tree method. The authors claim the tree provably accepts at least as many tokens per step as either source alone.

## Setup

Not recorded.

## Numbers

- ~6x median gap (range 2-18x): acceptance-rate gap between the two token sources, across five models and five benchmarks (abstract claim)
- 1.9-4.3x: lossless speedup of GOOSE on five LLMs (7B-33B) and five benchmarks (abstract claim)
- 12-33%: outperformance over balanced-tree baselines under the same budget (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-11: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2604.02047 (lab/fetch.py); nothing was read.
