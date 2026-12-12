---
key: jetspec-breaking-the-scaling-ceiling-of
title: JetSpec: Breaking the Scaling Ceiling of Speculative Decoding with Parallel Tree Drafting
authors: Lanxiang Hu, Zhaoxiang Feng, Yulun Wu et al.
year: 2026
id: arXiv:2606.18394
url: https://arxiv.org/abs/2606.18394
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: rows
one_line: Trains a causal parallel draft head on a frozen target's hidden states so one drafter pass yields larger, better-scoring draft trees.
---

## What it does

Head-based speculative decoding faces a tradeoff: autoregressive drafters give path-conditioned candidates at growing drafting cost, while bidirectional block-diffusion drafters are one-pass but branch-agnostic. JetSpec trains a causal parallel draft head over fused hidden states from the frozen target model to produce candidate trees whose scores follow the target's autoregressive factorization. The abstract reports gains across math, coding and chat benchmarks on dense and MoE Qwen3 models.

## Setup

Not recorded.

## Numbers

- 9.64x: speedup on MATH-500 on H100 GPUs (stated as 'up to') (abstract claim)
- 4.58x: speedup on open-ended conversational workloads on H100 GPUs (stated as 'up to') (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2606.18394 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2606.18394 (lab/fetch.py); nothing was read.
