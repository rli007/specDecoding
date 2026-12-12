---
key: draft-opd
title: Draft-OPD: On-Policy Distillation for Speculative Draft Models
authors: Haodi Lei, Yafu Li, Haoran Zhang et al.
year: 2026
id: arXiv:2605.29343
url: https://arxiv.org/abs/2605.29343
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters
one_line: Trains speculative draft models with on-policy distillation that focuses learning on the draft errors that limit acceptance.
---

## What it does

The paper proposes Draft-OPD, on-policy distillation for speculative draft models, arguing that supervised fine-tuning plateaus because drafters are trained on fixed target trajectories but evaluated on their own proposals. It uses target-assisted rollouts and replays drafting from the "verification-exposed error positions" so the drafter learns from target feedback on both accepted and rejected proposals. The abstract reports experiments on thinking models across diverse tasks.

## Setup

Not recorded.

## Numbers

- over 5x lossless acceleration: speedup for thinking models across diverse tasks (abstract; metric as stated there) (abstract claim)
- 23% and 13%: improvement over EAGLE-3 and over DFlash respectively (abstract; the abstract does not name the metric) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Draft-OPD [outside assigned sources]; Draft-OPD
- As recorded (venue, year): not recorded
- Repo says: 'uses target-assisted rollouts and trains at exposed draft-error positions'.
- How the repo got this: no statement

## Cited in

- research2/specmquant_20260929/briefing/useful_compute_directions.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2605.29343 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2605.29343 (lab/fetch.py); nothing was read.
