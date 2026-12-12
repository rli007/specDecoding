---
key: gptq
title: GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers
authors: Elias Frantar, Saleh Ashkboos, Torsten Hoefler et al.
year: 2022
id: arXiv:2210.17323
url: https://arxiv.org/abs/2210.17323
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: quantization, background
one_line: It is a one-shot weight quantization method for GPT-style models that reaches 3 or 4 bits per weight with small accuracy loss.
---

## What it does

GPTQ is a one-shot, approximate second-order weight quantization method for GPT-style models. The abstract says it quantizes 175B-parameter models in about four GPU hours to 3 or 4 bits per weight with negligible accuracy loss, and that it gives end-to-end inference speedups over FP16.

## Setup

Not recorded.

## Numbers

- 175 billion parameters, approximately four GPU hours: time to quantize a GPT model of this size (abstract) (abstract claim)
- 3 or 4 bits per weight: target bitwidth with negligible accuracy degradation (abstract) (abstract claim)
- around 3.25x: end-to-end inference speedup over FP16 on NVIDIA A100 (abstract) (abstract claim)
- 4.5x: end-to-end inference speedup over FP16 on NVIDIA A6000 (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: GPTQ [2]
- As recorded (venue, year): 'ICLR 2023 (published there as OPTQ)' (index, readable draft); arXiv preprint, 2022 (references.bib)
- Repo says: With AWQ: '3-4 bit weights after training. About 3x faster generation on GPUs.' 'Shows 4-bit speeds up one-token decode. Doesn't look at multi-token verify.'
- Numbers the repo attributes to it (unverified): 'About 3x faster generation on GPUs' (index, GPTQ and AWQ jointly)
- How the repo got this: no statement. Oct 28 draft ref 33: '[CITE: choose and verify id]'. Review: 'do not combine the GPTQ title with the ICLR venue' (ICLR title given as 'OPTQ: Accurate Quantization for Generative Pre-trained Transformers').

## Cited in

- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2210.17323 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2210.17323 (lab/fetch.py); nothing was read.
