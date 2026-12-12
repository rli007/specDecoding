---
key: isscc26-31-1-reram
title: 31.1 A 14.08-to-135.69Token/s ReRAM-on-Logic Stacked Outlier-Free Large-Language-Model Accelerator with Block-Clustered Weight-Compression and Adaptive Parallel-Speculative-Decoding
authors: Pingcheng Dong, Yonghao Tan, Xuejiao Liu et al.
year: 2026
id: arXiv:2605.09375
url: https://arxiv.org/abs/2605.09375
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware, quantization, drafters
one_line: Describes an ISSCC 2026 accelerator that combines ReRAM-on-logic stacking, low-bit quantization and parallel speculative decoding for LLM inference.
---

## What it does

The abstract describes a 55nm speculative-decoding LLM accelerator with face-to-face ReRAM-on-logic stacking. It combines a local rotation unit for outlier-free low-bit quantization, a stacking-aware PNM architecture co-designed with blockwise vector quantization, and an adaptive parallel speculative decoding scheme with an out-of-order scheduler. It reports throughput and speedups over vanilla speculative decoding.

## Setup

Not recorded.

## Numbers

- 14.08-to-135.69 token/s: chip throughput range (abstract) (abstract claim)
- 4.46-to-7.17x: speedup over vanilla speculative decoding (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Dong et al. [20] (ISSCC 2026 paper 31.1, ReRAM-on-logic)
- As recorded (venue, year): ISSCC 2026, paper 31.1 (P. Dong et al.; pp. 532-534 in references.bib); docs call it 'hkust'
- Repo says: Index: '[20] uses 4-bit weights.' Oct 28 draft: '55 nm, ReRAM-on-logic'. docs/paper_talk_notes.md: W4A8 target, INT4 codebook draft, mechanisms LRU, RS-PNM + BVQ, APSD + WDOS. Memory: 'does on-chip parallel draft-verify and must be cited'.
- Numbers the repo attributes to it (unverified): docs/paper_talk_notes.md: 14-136 tok/s, 4.46-7.17x vs own BF16 SD baseline, ReRAM 8MB at 25.6 GB/s. docs/isscc_table_evidence_audit.md: 135.69 / 17.82 / 14.08 token/s (Vicuna-1B / LLaMA-2-7B / LLaMA-3-8B), 18.26 / 123.41 / 151.59 mJ/token, four chips in parallel, WikiText-2 perplexity 6.71 (+0.57).
- How the repo got this: ISCA intro: 'The publisher pages did not expose full text during this revision ...'. Audit: 'Reviewed 2026-08-25. PDF content was used only as evidence', evidence '`ISSCC 2026 Session 31D.pdf`: 31.1 pp.3-5'. docs/paper_talk_notes.md has figure-by-figure notes (figs 31.1.1-31.1.5).

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-quant-hw-directions-2026-09-23.md
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- docs/history/CLAUDE_2026-08-16.md
- docs/isscc_table_evidence_audit.md
- docs/paper_study_deck_2026-07-31.md
- docs/paper_talk_notes.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2605.09375 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2605.09375 (lab/fetch.py); nothing was read.
