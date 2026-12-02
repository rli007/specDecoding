---
key: multi-future-drafting-mixture-block-draf
title: Multi-Future Drafting: Mixture Block Drafters for Tree-Verified Speculative Decoding
authors: Haoyu Huang, Jialiang Kang, Linlin Yang et al.
year: 2026
id: arXiv:2611.13017
url: https://arxiv.org/abs/2611.13017
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: rows
one_line: Proposes mixture block drafters that draft several coherent futures in one pass and verify them in a mixture tree, to reduce wasted chimeric tree nodes.
---


## What it does

The abstract argues that ranking a block drafter's tree by the product of per-position probabilities splits probability into chimeras, prefixes spliced from futures the target never produces, and gives them budget. It proposes Multi-Future Drafting, where K learned mode embeddings draft K coherent blocks in one pass and a mixture DDTree lets the verifier pick the future the target takes. Results are reported on four Qwen targets from 4B to 27B at batch size 1.

## Setup

Not recorded.

## Numbers

- 27-33%: share of a 64-node tree made of chimeras (abstract claim)
- up to 7.8x: speedup on four Qwen targets (4B to 27B) at batch size 1 (abstract claim)
- 5-8%: faster than the best single-mode tree trained identically (abstract claim)
- 9-16%: faster than the released DARTree trained on the same prompts, on Qwen3-4B and Qwen3-8B (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2611.13017 (lab/fetch.py); nothing was read.
