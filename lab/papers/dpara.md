---
key: dpara
title: When Parallel Drafter Meets Parallel Speculative Decoding
authors: Fuliang Liu, Xue Li, Kun Qian et al.
year: 2026
id: arXiv:2609.27396
url: https://arxiv.org/abs/2609.27396
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters, rows
one_line: DPara is a parallel speculative decoding method that precomputes draft representations for every possible acceptance boundary so that drafting overlaps with verification.
---

## What it does

DPara is a parallel speculative decoding framework that reuses effective parallel drafters while guaranteeing backbone-verification overlap in every round. Its diffusion backbone precomputes draft representations for every acceptance boundary, and a lightweight autoregressive head emits the next round's draft tokens once the verification outcome is revealed. The abstract reports experiments on Qwen3-8B and Qwen3-14B across seven math, coding, and chat benchmarks.

## Setup

Not recorded.

## Numbers

- 3.21x (Qwen3-8B) and 3.52x (Qwen3-14B): average speedup over autoregressive decoding, across seven benchmarks (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: DPara
- As recorded (venue, year): not recorded
- Repo says: useful_compute_directions: 'precomputes future block features for every possible acceptance boundary, then applies a cheap conditional head after the actual boundary and bonus token are known'; layout (d+1)^2 positions. README: 'The paper starts with an already trained DSpark conditional head and adapts its backbone'; the experiment is 'not a reproduction of the published DPara checkpoint'.
- Repo says: 'precomputes future block features for every possible acceptance boundary, then applies a cheap conditional head after the actual boundary and bonus token are known'; 'Its multi-GPU overlap cannot be assumed for a single Sphinx MU' (useful_compute_directions). 'The paper starts with an already trained DSpark conditional head and adapts its backbone' (future_features README). The repo's experiment is 'an exploratory Llama adaptation, not a reproduction of the published DPara checkpoint'.
- Numbers the repo attributes to it (unverified): 'For d=15 that is 256 positions in a separate drafter' (useful_compute_directions)
- Numbers the repo attributes to it (unverified): 'd+1 spine positions and d masks per boundary: (d+1)^2 positions. For d=15 that is 256 positions in a separate drafter' (useful_compute_directions).
- How the repo got this: no statement. README: 'This distinction limits conclusions about the published method.'
- How the repo got this: no explicit statement; future_features README links 'DPara's architecture and training'.

## Cited in

- deliverables/research_map_20261027/experiment_ledger.json
- deliverables/research_map_20261027/experiment_ledger.md
- deliverables/research_map_20261027/report_index.json (mirror)
- research/outline_20261116/research_presentation_40min/research2/specmquant_20260929/experiments/future_features/README.md
- research2/specmquant_20260929/briefing/roofline_progress_summary.md
- research2/specmquant_20260929/briefing/useful_compute_directions.md
- research2/specmquant_20260929/experiments/future_features/README.md
- tools/future_feature_probe.py

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2609.27396 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2609.27396 (lab/fetch.py); nothing was read.
