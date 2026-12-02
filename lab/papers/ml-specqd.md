---
key: ml-specqd
title: ML-SpecQD: Multi-Level Speculative Decoding with Quantized Drafts
authors: Evangelos Georganas, Dhiraj Kalamkar, Alexander Kozlov et al.
year: 2025
id: arXiv:2503.13565
url: https://arxiv.org/abs/2503.13565
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: quantization, drafters
one_line: The paper uses MXFP4-quantized copies of the target model as plug-and-play speculative drafts and adds a recursive speculation level to speed up the draft itself.
---


## What it does

The abstract proposes using MXFP4 weight-only-quantized versions of the BF16 target model as drafts, requiring no draft pre-training or alignment. It then applies speculative decoding recursively so that a smaller draft accelerates the MXFP4 draft token generation, which the authors call ML-SpecQD.

## Setup

Not recorded.

## Numbers

- up to 2x: speedup of the plug-and-play MXFP4 drafts over the BF16 baseline (abstract) (abstract claim)
- up to 2.72x: speedup of the combined multi-level method over the BF16 baseline (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is the work our record describes, but the record's description is incomplete. The abstract says the MXFP4 drafts are plug-and-play (no pre-training or alignment of a draft model), with a first speedup of up to 2x over the BF16 baseline. The second stage is recursive speculation that accelerates the MXFP4 draft generation with a yet smaller draft, giving up to 2.72x. The record's 'MXFP4 weight-only drafts with recursive speculation' is accurate, though it omits the plug-and-play framing and the 2.72x headline. Submitted 17 Mar 2025 (v1 only).)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: ML-SpecQD [outside assigned sources]; ML-SpecQD
- As recorded (venue, year): 2025
- Repo says: 'MXFP4 weight-only drafts with recursive speculation'.
- How the repo got this: no per-paper statement; table is headed 'Closest primary sources and their assumptions'
- How the repo got this: no per-paper statement

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_research_notebook_2026-09-23.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2503.13565 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
