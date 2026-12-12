---
key: speculate-deep-and-accurate-lossless-and
title: Speculate Deep and Accurate: Lossless and Training-Free Acceleration for Offloaded LLMs via Substitute Speculative Decoding
authors: Pei-Shuo Wang, Jian-Jia Chen, Chun-Che Yang et al.
year: 2025
id: arXiv:2509.18344
url: https://arxiv.org/abs/2509.18344
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: verification
one_line: SubSpec speeds up offloaded LLM inference without training by using low-bit substitute layers as a draft model that shares the target's resident layers and KV cache.
---

## What it does

SubSpec is a plug-and-play, training-free method for accelerating parameter offloading. It builds a draft model from low-bit quantized substitutes for the offloaded layers and shares the GPU-resident layers and the KV cache with the target. The abstract reports speedups for Qwen2.5 7B on MT-Bench with an 8 GB VRAM limit and Qwen2.5 32B on generation benchmarks with a 24 GB limit.

## Setup

Not recorded.

## Numbers

- 9.1x: speedup for Qwen2.5 7B on MT-Bench, 8 GB VRAM limit (abstract) (abstract claim)
- 12.5x: average speedup for Qwen2.5 32B on popular generation benchmarks, 24 GB VRAM limit (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Identity matches (title, 'Accepted by NeurIPS 2025', training-free, lossless in the title). The record's specific numbers are not on the abstract page: the average accepted lengths 27.08 and 25.35, the 2.77 tokens-per-second baseline, and Table 1. The abstract's headline numbers are speedups (9.1x for Qwen2.5 7B on MT-Bench at 8 GB; 12.5x average for Qwen2.5 32B at 24 GB), not accepted lengths. The record's 'data-free 4-bit' is not on the page; the abstract says 'low-bit quantized substitute layers'. Deep dynamic trees and Llama-3.1 8B are not mentioned in the abstract. The abstract frames the gain as reducing data transfers in forward passes with offloaded weights. Only the abstract page was opened; the HTML v2 was not read.)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2509.18344 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2509.18344 (lab/fetch.py); nothing was read.
