---
key: cas-spec-cascade-adaptive-self-speculati
title: CAS-Spec: Cascade Adaptive Self-Speculative Decoding for On-the-Fly Lossless Inference Acceleration of LLMs
authors: Zhiyuan Ning, Jiawei Shao, Ruge Xu et al.
year: 2025
id: arXiv:2510.26843
url: https://arxiv.org/abs/2510.26843
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-11
bears_on: verification
one_line: It is a self-speculative decoding method that builds cascaded draft models from the target model's own layer-sparse and quantized variants, with a dynamic tree cascade for routing among them.
---

## What it does

The abstract proposes CAS-Spec, which builds speculative draft models from the target model by switching on inference-acceleration strategies (layer sparsity and activation quantization). It also introduces a Dynamic Tree Cascade (DyTC) algorithm that routes among multi-level drafts and sets draft lengths from acceptance-rate and latency heuristics. The page notes the work is a NeurIPS 2025 poster.

## Setup

Not recorded.

## Numbers

- 1.1x to 2.3x: average speedup over autoregressive decoding across LLMs and datasets (abstract) (abstract claim)
- 47%: average speedup gain of DyTC over the cascade-based baseline (abstract) (abstract claim)
- 48%: average speedup gain of DyTC over the tree-based baseline (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-11: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2510.26843 (lab/fetch.py); nothing was read.
