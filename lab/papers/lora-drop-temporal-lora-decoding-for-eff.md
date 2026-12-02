---
key: lora-drop-temporal-lora-decoding-for-eff
title: LoRA-Drop: Temporal LoRA Decoding for Efficient LLM Inference
authors: Hossein Rajabzadeh, Maryam Dialameh, Chul B. Park et al.
year: 2026
id: arXiv:2601.02569
url: https://arxiv.org/abs/2601.02569
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: verification
one_line: LoRA-Drop speeds up LLM decoding by reusing hidden states for a fixed set of layers with a LoRA correction and periodic full refresh passes.
---


## What it does

LoRA-Drop applies a temporal compute schedule to a fixed subset of intermediate layers: on most decoding steps the selected layers reuse the previous-token hidden state and apply a low-rank LoRA correction, while periodic refresh steps run the full model. The abstract says the method needs no routing network and is compatible with standard KV caching. It was evaluated on LLaMA2-7B, LLaMA3-8B, Qwen2.5-7B and Qwen2.5-14B.

## Setup

Not recorded.

## Numbers

- up to 2.6x: faster decoding (abstract) (abstract claim)
- 45-55%: KV-cache reduction (abstract) (abstract claim)
- 0.5 pp: maximum accuracy gap to baseline (abstract, 'within 0.5 percentage points') (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2601.02569 (lab/fetch.py); nothing was read.
