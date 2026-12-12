---
key: glass-global-local-aggregation-for-infer
title: GLASS: Global-Local Aggregation for Inference-time Sparsification of LLMs
authors: Amirmohsen Sattarifard, Sepehr Lavasani, Kunlin Zhang et al.
year: 2025
id: arXiv:2508.14302
url: https://arxiv.org/abs/2508.14302
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: GLASS is a training-free method that picks FFN neurons to keep during LLM inference by rank-aggregating prompt-based and global importance scores.
---

## What it does

The paper argues that training-free FFN neuron selection from the prompt alone is unreliable for short prompts and long generations. It proposes GLASS, which fuses prompt-specific activations with a global model-intrinsic prior by rank aggregation. The authors report gains over prior training-free baselines in perplexity, KL divergence and on-device decoding speed.

## Setup

Not recorded.

## Numbers

- 45.10%: lower perplexity (up to) versus prior training-free baselines, in the short-prompt, long-generation setting (abstract claim)
- 25.73%: lower KL divergence (up to) versus the same baselines (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Same paper (title and ID match; the page shows v2, revised 12 May 2026, first submitted 19 Aug 2025). The record frames the work as a measurement of how well a prompt-derived mask predicts oracle neurons, with Jaccard overlap and Table 2 KL values. The abstract instead presents GLASS as a proposed method (rank aggregation of local and global neuron importance) and headlines perplexity and KL reductions. The Jaccard numbers, the 0.9426 to 0.7354 KL values, and the Llama 3 8B details are not on the abstract page and were not checked in the full text. The record's v1 HTML title was not checked.)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2508.14302 (lab/fetch.py); nothing was read.
