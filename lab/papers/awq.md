---
key: awq
title: AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration
authors: Ji Lin, Jiaming Tang, Haotian Tang et al.
year: 2023
id: arXiv:2306.00978
url: https://arxiv.org/abs/2306.00978
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: quantization, background
one_line: It is a 4-bit weight-only quantization method for LLMs that uses activation statistics to protect salient weight channels, plus a GPU inference framework.
---

## What it does

AWQ is a weight-only low-bit quantization method that scales salient weight channels, identified from activation statistics, to reduce quantization error without backpropagation. The abstract also describes TinyChat, an inference framework for 4-bit on-device LLMs and VLMs.

## Setup

Not recorded.

## Numbers

- 1%: fraction of salient weights the method protects to greatly reduce quantization error (abstract) (abstract claim)
- more than 3x: speedup of TinyChat over the Hugging Face FP16 implementation on desktop and mobile GPUs (abstract; attributed to the inference framework) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is the AWQ paper, but two record claims are not as stated. (1) The abstract says 4-bit (for example '4-bit on-device LLM/VLMs'), not '3-4 bit'. (2) The abstract's '3x' figure is attributed to the TinyChat inference framework versus the Hugging Face FP16 implementation on desktop and mobile GPUs, not to the quantization method alone. The claim that AWQ 'does not look at multi-token verify' is not addressed by the abstract.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: AWQ [3]
- As recorded (venue, year): MLSys 2024 (references.bib adds volume 6)
- Repo says: Same index row as GPTQ: 3-4 bit post-training weights, about 3x faster generation on GPUs; does not look at multi-token verify.
- Numbers the repo attributes to it (unverified): 'About 3x faster generation on GPUs' (index, jointly with GPTQ)
- How the repo got this: no statement. Oct 28 draft ref 33: '[CITE: choose and verify id]'.

## Cited in

- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2306.00978 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2306.00978 (lab/fetch.py); nothing was read.
