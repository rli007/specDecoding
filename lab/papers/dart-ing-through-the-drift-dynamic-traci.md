---
key: dart-ing-through-the-drift-dynamic-traci
title: DART-ing Through the Drift: Dynamic Tracing of Knowledge Neurons for Adaptive Inference-Time Pruning
authors: Abhishek Tyagi, Yunuo Cen, Shrey Dhorajiya et al.
year: 2026
id: arXiv:2601.22632
url: https://arxiv.org/abs/2601.22632
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: DART is a training-free method that dynamically updates FFN neuron masks during LLM generation by tracking attention-score shifts.
---

## What it does

The paper introduces DART, a lightweight, training-free method that performs on-the-fly context-based pruning of LLM feed-forward neurons. It monitors shifts in attention score distributions to infer context changes and updates neuron-level masks, and the authors argue it keeps performance close to the dense model across ten benchmarks.

## Setup

Not recorded.

## Numbers

- 14.5%: accuracy gain (up to) over the prior dynamic baseline on LLaMA-3.1-8B at 70% FFN sparsity (abstract claim)
- 3x: ROUGE-L (up to 3x better) compared with static-masked pruning on summarization tasks (abstract claim)
- less than 10 MB: extra memory stated for LLaMA-3.1-8B (16 GB model) (abstract claim)
- 0.1%: FLOPs overhead (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2601.22632 (lab/fetch.py); nothing was read.
