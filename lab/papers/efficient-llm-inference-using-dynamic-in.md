---
key: efficient-llm-inference-using-dynamic-in
title: Efficient LLM Inference using Dynamic Input Pruning and Cache-Aware Masking
authors: Marco Federici, Davide Belli, Mart van Baalen et al.
year: 2024
id: arXiv:2412.01380
url: https://arxiv.org/abs/2412.01380
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: It proposes predictor-free dynamic input pruning with cache-aware masking to cut DRAM traffic and raise token rate for LLM inference on mobile devices.
---

## What it does

The abstract says that SwiGLU activations have little inherent sparsity and that their magnitude-based sparsity patterns are hard to predict. It introduces Dynamic Input Pruning (DIP), which is predictor-free and can use LoRA adapters, plus a cache-aware masking strategy that raises cache hit rate on mobile devices. Headline results are reported for Phi-3-Medium against streaming the dense model from Flash.

## Setup

Not recorded.

## Numbers

- 46%: memory reduction on Phi-3-Medium versus streaming the dense model from Flash (abstract) (abstract claim)
- 40%: increase in throughput on Phi-3-Medium versus the dense model streamed from Flash (abstract) (abstract claim)
- <0.1: loss in perplexity on Phi-3-Medium versus the dense model streamed from Flash (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2412.01380 (lab/fetch.py); nothing was read.
