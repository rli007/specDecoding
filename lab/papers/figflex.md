---
key: figflex
title: FIGFLEX: A Mixed-Precision FP-INT GEMM Accelerator Co-Designed with Low-Bit LLM Quantization
authors: Faraz Tahmasebi, Haocheng Xu, Andrew Trauger et al.
year: 2026
id: arXiv:2610.30480
url: https://arxiv.org/abs/2610.30480
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware
one_line: FIGFLEX is a bit-parallel FP-INT matrix-multiply accelerator whose datapath scales throughput with weight precision, co-designed with a mixed-precision quantizer.
---

## What it does

The abstract presents FIGFLEX, a co-designed mixed-precision FP-INT GEMM accelerator for weight-only quantized LLMs. It uses a radix-4 shift-add reformulation with an INT3 optimization, plus a mixed-precision quantizer that assigns bit-widths per channel group. It reports perplexity and throughput-per-area results.

## Setup

Not recorded.

## Numbers

- 5.85 and 8.77: WikiText-2 perplexity on LLaMA-2-7B at 3- and 2-bit average precision (abstract) (abstract claim)
- 1.56x and 1.42x: higher whole-chip throughput per area on linear GEMMs of a 3-bit mixed-precision model than AxCore and FIGLUT, respectively (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is the FIGFLEX paper, but the record's description does not match it. The abstract describes FIGFLEX as a bit-parallel datapath whose throughput scales as precision falls, not a bit-serial or LUT design. LUT-based FIGLUT appears only as a comparison baseline.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: FIGFLEX
- As recorded (venue, year): not recorded
- Repo says: Review: example of 'bit-serial and LUT designs' that remove the row-fill law ('Scope the fill law to datapaths that decode storage before the PEs').
- How the repo got this: no statement

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2610.30480 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2610.30480 (lab/fetch.py); nothing was read.
