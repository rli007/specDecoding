---
key: practical-activation-sparsity-for-quanti
title: Practical activation sparsity for quantized LLMs on personal devices
authors: Rongxiang Wang, Kangyuan Shu, Felix Xiaozhu Lin
year: 2025
id: arXiv:2511.04477
url: https://arxiv.org/abs/2511.04477
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: It makes activation sparsity fast on quantized LLMs on personal devices by changing the weight layout and kernel design.
---

## What it does

The abstract says that quantization and activation sparsity do not combine well in execution, because a quantization block can be skipped only if all its activations are near zero. It presents SpQt, which uses a zigzag weight layout, load-balanced thread groups, and nonzero-finding inside kernels that already run. The authors report that it generates tokens faster than llama.cpp on five devices with two GPU vendors and four quantization formats.

## Setup

Not recorded.

## Numbers

- 1.45-2.15x: token generation speed versus llama.cpp at 50% sparsity (abstract) (abstract claim)
- up to 2.6x: less energy per token (abstract; the comparison baseline is not named in the sentence) (abstract claim)
- 40-50%: share of weights that prior work says activation sparsity skips without retraining (abstract, prior-work claim) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Same work and title. Record says the fix is a 'per-column weight layout'; the abstract says the weights are stored 'in a zigzag layout that keeps the quantization formats unchanged'. The abstract frames the block problem as consecutive activations sharing one quantization block, not as 'quantization blocks run along rows'. The abstract does not state the 12.6%/13.9% perplexity figures, the Llama-3-8B model, or the batch/speculative-decoding limitation; those were not on the page I read and are unverified here. The page comment says v2 has a new title and was substantially revised, so the record's v1 title ('Enabling Dynamic Sparsity in Quantized LLM Inference') is not checked here.)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2511.04477 (lab/fetch.py); nothing was read.
