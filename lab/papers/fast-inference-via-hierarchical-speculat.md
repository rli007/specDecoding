---
key: fast-inference-via-hierarchical-speculat
title: Fast Inference via Hierarchical Speculative Decoding
authors: Clara Mohri, Haim Kaplan, Tal Schuster et al.
year: 2025
id: arXiv:2510.19705
url: https://arxiv.org/abs/2510.19705
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-11
bears_on: rows
one_line: The paper stacks several draft models into a verification chain ending at the target and selects the latency-optimal stack in polynomial time.
---

## What it does

The abstract introduces Hierarchical Speculative Decoding, which stacks several draft models so each is verified by the next larger model before the target. The authors derive an expected-latency expression for any such hierarchy. They show the latency-optimal hierarchy can be found in polynomial time.

## Setup

Not recorded.

## Numbers

- up to 1.2x: speed-up over the best single-draft baseline (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-11: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2510.19705 (lab/fetch.py); nothing was read.
