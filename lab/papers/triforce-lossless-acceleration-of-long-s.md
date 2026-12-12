---
key: triforce-lossless-acceleration-of-long-s
title: TriForce: Lossless Acceleration of Long Sequence Generation with Hierarchical Speculative Decoding
authors: Hanshi Sun, Zhuoming Chen, Xinyu Yang et al.
year: 2024
id: arXiv:2404.11912
url: https://arxiv.org/abs/2404.11912
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: It proposes a lossless hierarchical speculative decoding system for long-context generation that uses the target's own weights with a retrieved sparse KV cache as an intermediate draft tier.
---

## What it does

The abstract describes TriForce, a hierarchical speculative decoding system for long-sequence generation. Its middle tier uses the original model weights with a dynamic sparse KV cache retrieved as a draft, and a smaller model speculates that tier. It reports speedups on Llama2-7B-128K and offloading results on RTX 4090 GPUs.

## Setup

Not recorded.

## Numbers

- up to 2.31x: speedup on an A100 GPU for Llama2-7B-128K, per the abstract (abstract claim)
- 0.108 s/token: latency in the offloading setting on two RTX 4090 GPUs, per the abstract (abstract claim)
- 7.78x: speedup of the auto-regressive baseline on an A100 with the authors' optimized offloading system, per the abstract's wording (abstract claim)
- 4.86x: speedup over DeepSpeed-Zero-Inference on a single RTX 4090, per the abstract (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2404.11912 (lab/fetch.py); nothing was read.
