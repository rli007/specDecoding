---
key: neuroprefetcher-storage-aware-sparse-llm
title: NeuroPrefetcher: Storage-Aware Sparse LLM Inference via Delta Prefetching
authors: Nobel Dhar, Md Romyull Islam, Xuechen Zhang et al.
year: 2026
id: arXiv:2608.22643
url: https://arxiv.org/abs/2608.22643
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: NeuroPrefetcher is a storage-backed LLM inference system that predicts which sparse MLP weights a token needs and prefetches only the new ones from NVMe.
---

## What it does

The paper targets LLM inference when the model is larger than resident memory, so weights must come from storage. It reports that about 82-85% of active MLP neurons persist from one token to the next, and uses a small GPU-resident predictor to fetch only newly needed weight rows from NVMe. The authors report speedups over llama.cpp on edge hardware.

## Setup

Not recorded.

## Numbers

- 82-85%: share of active neurons that persist from one token to the next (MLP activity during decoding) (abstract claim)
- 2.86%: size of the GPU-resident predictor as a share of base model parameters (abstract claim)
- 7.9-12.0x: speedup over llama.cpp across constrained memory budgets on real unified-memory edge hardware (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2608.22643 (lab/fetch.py); nothing was read.
