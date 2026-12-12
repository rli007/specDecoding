---
key: liztail
title: LizTail: Unifying Shape Adaptation and Spatial Parallelism with Segment-Reconfigurable Systolic Arrays
authors: Gang Liu, Chen Yang, Junyan Hu et al.
year: 2026
id: arXiv:2610.16159
url: https://arxiv.org/abs/2610.16159
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware
one_line: Proposes LizTail, a segment-reconfigurable systolic array that adapts array shape and parallelism for CNN and LLM decoding workloads.
---

## What it does

LizTail is a multi-mode systolic array that partitions a 128x128 array into 32 regular 128x4 segments and adds connectivity only at predefined endpoints, so segments can be trimmed or extended. A hardware-constrained mapper selects the execution organization, dataflow, task partition and tiling. The abstract reports speedups over a TPU-like array for CNN inference and LLM decoding.

## Setup

Not recorded.

## Numbers

- 5.02x: geometric-mean speedup on CNN inference over a TPU-like array (abstract) (abstract claim)
- 25.67x: geometric-mean speedup on LLM decoding over a TPU-like array (abstract) (abstract claim)
- 38.23x: EDP reduction, stated as 'by up to' (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: LizTail
- As recorded (venue, year): not recorded
- Repo says: Review: 'Array-reshaping remedies for small-M weight delivery exist (DynaCore; LizTail ...; SISA ...)'.
- How the repo got this: no statement

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2610.16159 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2610.16159 (lab/fetch.py); nothing was read.
