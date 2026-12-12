---
key: mx-formats
title: Microscaling Data Formats for Deep Learning
authors: Bita Darvish Rouhani, Ritchie Zhao, Ankit More et al.
year: 2023
id: arXiv:2310.10537
url: https://arxiv.org/abs/2310.10537
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: quantization, background
one_line: It evaluates microscaling data formats, which share a scaling factor across small blocks of narrow numeric elements, for deep learning.
---

## What it does

The paper evaluates Microscaling (MX) data formats, which pair a per-block scaling factor with narrow floating-point or integer element types. The abstract reports that these formats work as a drop-in replacement for FP32 in inference and training across over two dozen benchmarks.

## Setup

Not recorded.

## Numbers

- over two dozen: benchmarks on which MX formats were evaluated (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: MX formats [5]
- As recorded (venue, year): arXiv, 2023 (B. D. Rouhani et al.)
- Repo says: 'Small blocks of low-bit values share one scale.' 'Idea behind Sphinx's block scales (Sphinx uses FP8 scales on blocks of 64).'
- How the repo got this: no statement

## Cited in

- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2310.10537 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2310.10537 (lab/fetch.py); nothing was read.
