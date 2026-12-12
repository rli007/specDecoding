---
key: ubtree-parallel-tree-drafting-via-unigra
title: UBTree: Parallel Tree Drafting via Unigram and Bigram Models for Speculative Decoding
authors: Chumeng Liang, Linxuan Wang, Xinyu Peng et al.
year: 2026
id: arXiv:2609.39972
url: https://arxiv.org/abs/2609.39972
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: rows
one_line: Builds drafting trees by pairing a per-position unigram proposer with a bigram selector that scores adjacent candidate pairs, to raise accepted tokens at high target entropy.
---

## What it does

Parallel drafters for speculative decoding lose effectiveness as target entropy rises, because of limited draft diversity. UBTree pairs a unigram proposer, trained with cross-entropy to propose candidates per position, with a bigram selector that scores transitions between adjacent candidates, trained with a renormalized KL objective on high-temperature data. The tree-native training is meant to encourage plausible alternative branches.

## Setup

Not recorded.

## Numbers

- 5.84-6.94x: average speedup over autoregressive decoding across seven standardized benchmarks with Qwen3-4B and Qwen3-8B (abstract claim)
- all 28 comparisons: outperforms DARTree in all 28 comparisons (the abstract does not define the comparison set) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2609.39972 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2609.39972 (lab/fetch.py); nothing was read.
