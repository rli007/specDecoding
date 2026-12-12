---
key: c2t
title: C2T: A Classifier-Based Tree Construction Method in Speculative Decoding
authors: Feiye Huo, Jianchao Tan, Kefeng Zhang et al.
year: 2025
id: arXiv:2502.13652
url: https://arxiv.org/abs/2502.13652
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-09
bears_on: rows
one_line: A tiny two-layer classifier decides which draft-tree nodes to keep, from the path probability, the entropy of the guess and its depth.
---

## What it does

A two-layer network scores each candidate from its joint probability, the entropy of its distribution and its depth, and prunes the tree as it grows. The features leave out hidden states on purpose, so the classifier transfers between datasets. Opened in part.

## Setup

Not recorded.

## Numbers

- 25%: fewer candidate tokens than EAGLE-2 at the same or better accepted length (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-09: page opened in part; abstract and method sections seen by one reader
- 2026-12-09: arXiv returned this title for 2502.13652 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2502.13652 (lab/fetch.py); nothing was read.
