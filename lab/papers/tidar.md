---
key: tidar
title: TiDAR: Think in Diffusion, Talk in Autoregression
authors: Jingyu Liu, Xin Dong, Zhifan Ye et al.
year: 2025
id: arXiv:2511.08923
url: https://arxiv.org/abs/2511.08923
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters, rows
one_line: It proposes a single hybrid model that drafts with diffusion and outputs autoregressively, aiming for faster generation at autoregressive quality.
---

## What it does

TiDAR is a hybrid architecture that drafts tokens with diffusion and produces final outputs autoregressively, using structured attention masks so both happen in a single forward pass. The authors compare it with autoregressive models, speculative decoding and diffusion language models at 1.5B and 8B scales. They report higher throughput than speculative decoding while claiming AR-level quality.

## Setup

Not recorded.

## Numbers

- 4.71x to 5.91x: more tokens per second (throughput), as stated in the abstract; the abstract does not name the baseline for this comparison (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: TiDAR [outside assigned sources]; TiDAR
- As recorded (venue, year): not recorded
- Repo says: 'jointly trains diffusion and causal modes and combines next-step drafting with current-step verification. TiDAR changes the backbone; it is not exact acceleration of the original unchanged checkpoint.'
- Numbers the repo attributes to it (unverified): 'TiDAR's documented row count is K(K+1). At K=16 this is 272 rows'
- Numbers the repo attributes to it (unverified): 'TiDAR's documented row count is K(K+1). At K=16 this is 272 rows ... Even K=8 requires 72 rows.'
- How the repo got this: no statement

## Cited in

- research2/specmquant_20260929/briefing/spare_rows_research.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2511.08923 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2511.08923 (lab/fetch.py); nothing was read.
