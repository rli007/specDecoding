---
key: qlora
title: QLoRA: Efficient Finetuning of Quantized LLMs
authors: Tim Dettmers, Artidoro Pagnoni, Ari Holtzman et al.
year: 2023
id: arXiv:2305.14314
url: https://arxiv.org/abs/2305.14314
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: quantization, background
one_line: QLoRA finetunes large language models by backpropagating through a frozen 4-bit quantized base model into low-rank adapters, using the NF4 data type.
---

## What it does

The abstract presents QLoRA, a finetuning approach that backpropagates through a frozen, 4-bit quantized pretrained language model into Low Rank Adapters. It introduces the 4-bit NormalFloat (NF4) data type, double quantization, and paged optimizers. It reports finetuning models up to 65B parameters on a single 48GB GPU while preserving 16-bit task performance.

## Setup

Not recorded.

## Numbers

- 65B parameters on a single 48GB GPU: model size and GPU memory for QLoRA finetuning (abstract) (abstract claim)
- 99.3% of ChatGPT: Guanaco performance level on the Vicuna benchmark (abstract) (abstract claim)
- 24 hours: finetuning time on a single GPU for the Guanaco model family (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: QLoRA [4]
- As recorded (venue, year): NeurIPS 2023
- Repo says: 'Fine-tunes a frozen 4-bit model. Introduces NF4.' 'Where Sphinx's NF4 weight format comes from.'
- How the repo got this: no statement

## Cited in

- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2305.14314 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2305.14314 (lab/fetch.py); nothing was read.
