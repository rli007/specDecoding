---
key: sisa
title: SISA: A Scale-In Systolic Array for GEMM Acceleration
authors: Luigi Altamura, Alessio Cicero, Mateo Vázquez Maceiras et al.
year: 2026
id: arXiv:2603.29913
url: https://arxiv.org/abs/2603.29913
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware
one_line: Proposes SISA, a scale-in systolic array whose independently scheduled slabs accelerate small or skewed GEMMs in LLMs.
---

## What it does

The abstract proposes SISA, a systolic array that partitions a square array into horizontal rectangular slabs. The slabs are independently scheduled for small or skewed matrix shapes, and the full array is kept for large GEMMs. It reports gains against a monolithic systolic array with the same number of PEs.

## Setup

Not recorded.

## Numbers

- 8.52x: speedup for representative LLMs vs a state-of-the-art monolithic systolic array with the same number of PEs (abstract) (abstract claim)
- 93%: energy-delay-product (EDP) reduction for the same comparison (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: SISA
- As recorded (venue, year): not recorded
- Repo says: Listed with DynaCore and LizTail as an array-reshaping remedy for small-M weight delivery.
- How the repo got this: no statement

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2603.29913 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2603.29913 (lab/fetch.py); nothing was read.
