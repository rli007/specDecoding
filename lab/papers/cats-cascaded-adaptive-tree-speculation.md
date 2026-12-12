---
key: cats-cascaded-adaptive-tree-speculation
title: CATS: Cascaded Adaptive Tree Speculation for Memory-Limited LLM Inference Acceleration
authors: Yuning Han, Yangchenchen Jin, Dylan Zhao et al.
year: 2026
id: arXiv:2605.11186
url: https://arxiv.org/abs/2605.11186
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: verification
one_line: CATS is a self-speculative decoding method that accelerates LLM inference on memory-limited edge devices through cascaded verification.
---

## What it does

The abstract describes CATS, a self-speculative decoding framework for memory-limited edge devices. It uses cascaded verification and correction based on the memory budget and parameter-offloading pattern, keeping peak device memory equal to the target model alone. The authors evaluate it on real edge devices across five benchmarks.

## Setup

Not recorded.

## Numbers

- up to 5.08x: wall-clock speedup on edge devices (abstract) (abstract claim)
- up to 1.45x: speedup over the SOTA method under edge memory constraints (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2605.11186 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2605.11186 (lab/fetch.py); nothing was read.
