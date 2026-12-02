---
key: bita
title: BiTA: Bi-Directional Tuning for Lossless Acceleration in Large Language Models
authors: Feng Lin, Hanling Yi, Hongbin Li et al.
year: 2024
id: arXiv:2401.12522
url: https://arxiv.org/abs/2401.12522
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: drafters, rows
one_line: BiTA is a parameter-efficient tuning module that lets an LLM draft and verify tokens in parallel for lossless speedup.
---


## What it does

BiTA is a lightweight plug-in that speeds up LLM inference through semi-autoregressive generation and draft verification, inspired by prompt tuning. It uses tree-based decoding so outputs match the autoregressive model under greedy sampling, without an extra assistant model. The abstract says it surpasses state-of-the-art acceleration methods in extensive experiments.

## Setup

Not recorded.

## Numbers

- 2.7x speedup: LLaMA-2-70B-Chat speedup on the MT-Bench benchmark (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: BiTA [outside assigned sources]; BiTA
- As recorded (venue, year): not recorded
- Repo says: 'uses frozen-model prompt/mask tokens and separates their attention from ordinary tokens'.
- How the repo got this: no statement

## Cited in

- research2/specmquant_20260929/briefing/spare_rows_research.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2401.12522 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
