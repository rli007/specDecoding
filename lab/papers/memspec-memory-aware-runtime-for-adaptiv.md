---
key: memspec-memory-aware-runtime-for-adaptiv
title: MemSpec: Memory-Aware Runtime for Adaptive Draft Scheduling in Speculative Decoding on Edge Devices
authors: Eunjeong Kim, Yeong Jun Jeon, Myeonggyun Han
year: 2026
id: arXiv:2608.10362
url: https://arxiv.org/abs/2608.10362
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-11
bears_on: verification
one_line: It is an edge-device runtime that proactively manages the resident set of draft models under tight memory budgets to speed up adaptive speculative decoding.
---

## What it does

The abstract presents MemSpec, a prediction-guided, memory-aware runtime for adaptive speculative decoding on memory-constrained edge devices. A lightweight predictor estimates draft effectiveness from prompt and generation context, and a scheduler reduces reactive model-loading overhead. Experiments on a Jetson Orin Nano are reported against bandit-based adaptive methods.

## Setup

Not recorded.

## Numbers

- 40.7%: average improvement in steady-state generation throughput over state-of-the-art bandit-based adaptive methods, on a Jetson Orin Nano (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-11: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2608.10362 (lab/fetch.py); nothing was read.
