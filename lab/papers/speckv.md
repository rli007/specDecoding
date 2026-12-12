---
key: speckv
title: SpecKV: Adaptive Speculative Decoding with Compression-Aware Gamma Selection
authors: Shikhar Shukla
year: 2026
id: arXiv:2605.02888
url: https://arxiv.org/abs/2605.02888
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters, quantization
one_line: It adaptively chooses the speculation length at each decoding step from draft-model signals, tuned for the compression level of the target.
---

## What it does

SpecKV is a lightweight adaptive controller that selects the speculation length per step using signals from the draft model (entropy and confidence). The abstract reports that the optimal speculation length shifts across compression regimes (FP16, INT8, NF4) and uses a small MLP trained on these signals. It claims a significant improvement over a fixed speculation length of 4.

## Setup

Not recorded.

## Numbers

- 5,112: step-level profiling records collected (per-step acceptance rates, draft entropy, draft confidence) (abstract claim)
- approx. 0.56: correlation between draft confidence/entropy and acceptance rate (abstract claim)
- 56.0%: improvement over the fixed gamma=4 baseline (abstract claim)
- 0.34 ms: overhead per decision (stated as under 0.5% of step time) (abstract claim)
- p < 0.001: significance of the improvement (paired bootstrap test) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: SpecKV [outside assigned sources]; SpecKV
- As recorded (venue, year): 2026 preprint
- Repo says: 'Compression-aware per-step k selection from draft signals'.
- Repo says: 'Compression-aware per-step k selection from draft signals'; 'Its headline improvement concerns expected tokens per speculation step'.
- How the repo got this: no per-paper statement
- How the repo got this: no per-paper statement; file-level: 'the literature search establishes close overlap, not a guarantee of novelty'.

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_research_notebook_2026-09-23.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2605.02888 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2605.02888 (lab/fetch.py); nothing was read.
