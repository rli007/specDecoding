---
key: training-free-activation-sparsity-in-lar
title: Training-Free Activation Sparsity in Large Language Models
authors: James Liu, Pragaash Ponnusamy, Tianle Cai et al.
year: 2024
id: arXiv:2408.14690
url: https://arxiv.org/abs/2408.14690
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: It introduces TEAL, a training-free magnitude-based activation sparsity method for LLMs with decoding speed-ups.
---

## What it does

The abstract describes TEAL, a training-free method that applies magnitude-based activation sparsity to hidden states throughout the entire model. It reports 40-50% model-wide sparsity with minimal degradation across Llama-2, Llama-3 and Mistral families from 7B to 70B. The abstract also says the method is compatible with weight quantization.

## Setup

Not recorded.

## Numbers

- 40-50%: model-wide activation sparsity with minimal performance degradation (abstract) (abstract claim)
- 1.53x and 1.8x: wall-clock decoding speed-up at 40% and 50% model-wide sparsity respectively (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2408.14690 (lab/fetch.py); nothing was read.
