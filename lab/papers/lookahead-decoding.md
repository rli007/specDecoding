---
key: lookahead-decoding
title: Break the Sequential Dependency of LLM Inference Using Lookahead Decoding
authors: Yichao Fu, Peter Bailis, Ion Stoica et al.
year: 2024
id: arXiv:2402.02057
url: https://arxiv.org/abs/2402.02057
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters, rows
one_line: Lookahead decoding speeds up exact LLM decoding in parallel without a draft model or data store.
---

## What it does

The abstract introduces Lookahead decoding, an exact parallel decoding algorithm for LLMs. It needs no auxiliary draft model or data store. It trades per-step FLOPs for fewer total decoding steps.

## Setup

Not recorded.

## Numbers

- up to 1.8x: speedup of autoregressive decoding on MT-bench (abstract) (abstract claim)
- 4x: speedup with strong scaling on multiple GPUs in code completion (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Lookahead Decoding
- As recorded (venue, year): not recorded
- Repo says: spare_rows_research: 'the principal precedent' for target-evaluated Jacobi/lookahead hypotheses; 'can turn otherwise unused target arithmetic into future proposals without an external drafter'. README: the repo's Jacobi control is 'not the full Lookahead algorithm with an n-gram pool'.
- Repo says: 'removes a separate learned drafter' (batch1); 'the principal precedent' for target-evaluated Jacobi hypotheses; 'It does not permit committing a corrected suffix whose earlier context changed' (spare_rows_research). The repo's Jacobi control is 'not the full Lookahead algorithm with an n-gram pool'.
- Numbers the repo attributes to it (unverified): none from the paper
- How the repo got this: no statement

## Cited in

- deliverables/research_map_20261027/code_and_shapes.md
- deliverables/research_map_20261027/report_index.json (mirror)
- research/outline_20261116/research_presentation_40min/research2/specmquant_20260929/experiments/spare_rows/README.md
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/spare_rows_research.md
- research2/specmquant_20260929/experiments/spare_rows/README.md
- research2/specmquant_20260929/experiments/spare_rows/jacobi.json
- tools/shared_backbone_probe.py
- tools/spare_rows_search.py

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2402.02057 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2402.02057 (lab/fetch.py); nothing was read.
