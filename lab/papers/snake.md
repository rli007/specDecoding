---
key: snake
title: Rethinking Compute Substrates for 3D-Stacked Near-Memory LLM Decoding: Microarchitecture-Scheduling Co-Design
authors: Chenyang Ai, Yixing Zhang, Haoran Wu et al.
year: 2026
id: arXiv:2604.04253
url: https://arxiv.org/abs/2604.04253
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware
one_line: Proposes a systolic-array-based compute microarchitecture and scheduling framework for LLM decoding on 3D-stacked near-memory processing.
---

## What it does

The abstract proposes a compute microarchitecture for 3D-stacked near-memory processing LLM decoding, replacing MAC-tree units with a systolic array that is reconfigurable in shape and dataflow. It unifies this with the existing vector core and proposes a multi-core scheduling framework. It compares against Stratum.

## Setup

Not recorded.

## Numbers

- 2.91x: average speedup vs Stratum across dense and MoE models (abstract) (abstract claim)
- 2.40x: higher energy efficiency vs Stratum across dense and MoE models (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The identifier resolves to this paper, but the page never shows the name 'SNAKE', so that name rests on our record alone. The abstract is about a compute microarchitecture for 3D-stacked near-memory LLM decoding, with a systolic array and shape/dataflow reconfigurability, compared with Stratum. It does not mention weight-stationary, fill, or TPU v1, so the record's 'WS-fill issue' claim is not supported by the abstract.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: SNAKE
- As recorded (venue, year): arXiv, 2026; not recorded
- Repo says: Oct 28 draft lists it as '(related work)' with no description. Memory: 'SNAKE 2604.04253 and TPU v1 support WS-fill issue'.
- Repo says: 'SNAKE 2604.04253 and TPU v1 support WS-fill issue'.
- How the repo got this: no statement
- How the repo got this: 'five literature agents'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-quant-hw-directions-2026-09-23.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2604.04253 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2604.04253 (lab/fetch.py); nothing was read.
