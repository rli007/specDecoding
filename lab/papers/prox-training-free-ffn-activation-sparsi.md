---
key: prox-training-free-ffn-activation-sparsi
title: Prox: Training-Free FFN Activation Sparsity via Approximate Intermediate-Channel Salience in LLMs
authors: Jinyi Liu, Wei Chen, Pengyu Chen et al.
year: 2026
id: arXiv:2607.27591
url: https://arxiv.org/abs/2607.27591
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: Gives training-free FFN activation sparsity for SwiGLU models by choosing channels with a cheap quantized proxy and then computing them exactly.
---

## What it does

The abstract describes Prox, a two-stage training-free framework for sparse SwiGLU FFNs. Stage 1 builds a shared channel mask from input sparsity and quantized proxy weights, and Stage 2 computes the selected channels exactly. The authors report compatibility with quantization and sparse attention.

## Setup

Not recorded.

## Numbers

- up to 1.99x: end-to-end decoding speedup at 70% FFN sparsity (abstract) (abstract claim)
- ten LLMs from six model families: number of models and families evaluated (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2607.27591 (lab/fetch.py); nothing was read.
