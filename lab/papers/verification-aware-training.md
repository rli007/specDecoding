---
key: verification-aware-training
title: Verification-Aware Training for Speculative Decoding
authors: Geonmo Gu, Byeongho Heo, HeeJae Jun et al.
year: 2026
id: arXiv:2608.30135
url: https://arxiv.org/abs/2608.30135
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters
one_line: It trains draft models with simulated verification outcomes so that the training objective matches sequential verification.
---

## What it does

VAT is a plug-in training framework that simulates verification at every training step and uses the accept and reject patterns as supervision. It has a verification head and verification-adaptive weighting that keeps full weight up to each sample's first rejection. It is applied to EAGLE-3 and DFlash on Qwen3-4B, Qwen3-8B and LLaMA-3.1-8B.

## Setup

Not recorded.

## Numbers

- up to 11.4%: improvement in average acceptance length (abstract claim)
- up to 8.7%: wall-clock speedup (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Verification-Aware Training (VAT) [outside assigned sources]; Verification-Aware Training (VAT)
- As recorded (venue, year): not recorded
- Repo says: 'Uses simulated verification outcomes, a survival-prediction head, and first-rejection-aware weighting during training.'
- Repo says: 'Uses simulated verification outcomes, a survival-prediction head, and first-rejection-aware weighting during training' (Part 6). 'First rejection, survival and acceptance length already inform training' (follow-up).
- How the repo got this: part6: 'The linked primary pages were checked'.
- How the repo got this: File-level: 'The searches did not identify an exact match'; 'The linked primary pages were checked'. No full-read statement.

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_novelty_brief_2026-09-23.md
- docs/sd_quant_hardware_novelty_followup_2026-09-23.md
- research2/specmquant_20260929/briefing/briefing.html
- research2/specmquant_20260929/briefing/briefing.md
- research2/specmquant_20260929/briefing/part6_related_work.html
- research2/specmquant_20260929/briefing/part6_related_work.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2608.30135 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2608.30135 (lab/fetch.py); nothing was read.
