---
key: p-eagle
title: P-EAGLE: Parallel-Drafting EAGLE with Scalable Training
authors: Mude Hui, Xin Huang, Jaime Campos Salas et al.
year: 2026
id: arXiv:2602.01469
url: https://arxiv.org/abs/2602.01469
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters
one_line: The paper turns EAGLE's autoregressive drafting into parallel multi-token drafting with a shared hidden state and scalable long-context training.
---

## What it does

The abstract describes P-EAGLE as converting EAGLE from autoregressive to parallel multi-token prediction through a learnable shared hidden state. It also describes attention-mask pre-computation and sequence partitioning to scale training to long contexts, and says the method is implemented in vLLM.

## Setup

Not recorded.

## Numbers

- 1.10-1.36x: speedup over autoregressive EAGLE-3 across GPT-OSS 120B, 20B, and Qwen3-Coder 30B (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: P-EAGLE [outside assigned sources]; P-EAGLE
- As recorded (venue, year): not recorded
- Repo says: 'transforms sequential EAGLE drafting into parallel prediction'.
- How the repo got this: no statement

## Cited in

- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2602.01469 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2602.01469 (lab/fetch.py); nothing was read.
