---
key: flashattention
title: FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness
authors: Tri Dao, Daniel Y. Fu, Stefano Ermon et al.
year: 2022
id: arXiv:2205.14135
url: https://arxiv.org/abs/2205.14135
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: verification, background
one_line: It is an exact attention algorithm that uses GPU memory-aware tiling to cut HBM reads and writes and speed up Transformer training.
---

## What it does

The paper argues that attention algorithms should be IO-aware and presents FlashAttention, an exact attention algorithm that uses tiling to reduce HBM and on-chip SRAM traffic. It also extends the method to block-sparse attention. The abstract reports wall-clock training speedups on several benchmarks.

## Setup

Not recorded.

## Numbers

- 15% end-to-end wall-clock speedup: BERT-large (seq. length 512) against the MLPerf 1.1 training speed record (abstract) (abstract claim)
- 3x speedup: GPT-2 (seq. length 1K) training (abstract) (abstract claim)
- 2.4x speedup: long-range arena (seq. length 1K-4K) (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: FlashAttention [outside assigned sources]; FlashAttention
- As recorded (venue, year): 2022 (docs notebook); 2022
- Repo says: 'IO-aware tiling reduces HBM/SRAM traffic'; batch1 note: use 'an attention schedule inspired by FlashAttention'.
- Repo says: 'IO-aware tiling reduces HBM/SRAM traffic' (notebook). 'Use an attention schedule inspired by FlashAttention: tile QK, online softmax and probability-times-V so scores need not make a full DRAM round trip' (batch1).
- How the repo got this: no statement

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_research_notebook_2026-09-23.md
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2205.14135 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2205.14135 (lab/fetch.py); nothing was read.
