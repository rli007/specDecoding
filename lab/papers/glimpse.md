---
key: glimpse
title: Glimpse: Exploiting Draft Attention for Bandwidth-Efficient Verification in Mobile Edge Speculative Decoding
authors: Chao Fang, Xiaodong Liu, Robin Geens et al.
year: 2026
id: arXiv:2611.39994
url: https://arxiv.org/abs/2611.39994
identity: verified 2026-12-11
depth: read
checked: 2026-12-01
bears_on: hardware, rows, verification, exactness
stance: competitor
one_line: A full-context call checks a buffered provisional chain and a smaller new tree after cheaper sparse-prefix passes.
---

## What it does

Draft attention ranks prefix chunks for provisional verification. At a checkpoint the verifier rolls back tentative KV and evaluates the chain with the new tree under full attention. The new tree shrinks as the chain grows.

## Setup

Edge NPU timing comes from a cycle model with synthesized hardware. The modeled machine has a 64×64 MXU, 4 MB SRAM, 51.2 GB/s DRAM, W4A16 linear layers and BF16 attention. GPU quality and acceptance inputs are a separate experiment.

## Numbers

- 1.33× at 2K and 1.74× at 64K: average modeled speedup in time per output token versus EAGLE-3 across six target models, using MATH500 acceptance, batch one (Section V-D, Figure 14 and Section V-A)

## What it means for us

The paper already combines two logical row roles on the same-size edge array. Compare against a full-context DFlash tree at matched context length. Charge the extra weight pass, cache rollback and any recovery for divergence from the sequential INT6 target.

## Source log

- 2026-12-01: Two independent readers opened the primary full text and confirmed Figure 14. Algorithm 1 and Sections III–V distinguish measured BF16 acceptance from modeled edge latency. https://arxiv.org/html/2611.39994v1
- 2026-12-01: arXiv returned this title for 2611.39994 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2611.39994 (lab/fetch.py); nothing was read.
