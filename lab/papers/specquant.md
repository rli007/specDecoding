---
key: specquant
title: SpecQuant: Speculative Decoding with Multi-Parent Quantization for Adaptive LLM Inference
authors: Harish KB, Jagadeeswaran M, Pradheep P et al.
year: 2026
id: arXiv:2609.21704
url: https://arxiv.org/abs/2609.21704
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: quantization, acceptance
one_line: It combines speculative decoding with shared-base quantized variants and routes each query to a precision level by predicted complexity.
---

## What it does

The abstract describes SpecQuant, a training-free framework that combines speculative decoding with multi-parent quantization. It derives INT4, FP8 and FP16 variants from a shared base model and routes queries by predicted complexity. The authors evaluate on Qwen2.5-based models with MMLU, AlpacaEval and GSM8K.

## Setup

Not recorded.

## Numbers

- 35-43%: speedups on Qwen2.5-based models across MMLU, AlpacaEval and GSM8K (abstract claim)
- 2%: bound on accuracy degradation (stated as not greater than 2%) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: SpecQuant [outside assigned sources]; SpecQuant
- As recorded (venue, year): September 18 preprint; 'September 18 preprint'
- Repo says: 'Routes among quantized variants by request complexity'.
- Repo says: 'Routes among quantized variants by request complexity'; 'Its quality-tolerance formulation should be distinguished from exact fixed-target SD.'
- How the repo got this: no per-paper statement

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_research_notebook_2026-09-23.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2609.21704 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2609.21704 (lab/fetch.py); nothing was read.
