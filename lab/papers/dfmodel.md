---
key: dfmodel
title: DFModel: Design Space Optimization of Large-Scale Systems Exploiting Dataflow Mappings
authors: Sho Ko, Nathan Zhang, Olivia Hsu et al.
year: 2024
id: arXiv:2412.16432
url: https://arxiv.org/abs/2412.16432
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware, tooling
one_line: DFModel is a framework for optimizing how computation graphs are mapped onto large-scale dataflow and accelerator systems.
---

## What it does

The abstract proposes DFModel, a modeling framework that optimizes dataflow mappings at multiple memory and network hierarchy levels across chips and within chips. It evaluates LLM and DLRM workloads plus HPL and FFT on varied dataflow and traditional accelerator systems. It reports mapping accuracy and performance comparisons against measured systems and prior models.

## Setup

Not recorded.

## Numbers

- 1.25X: average performance of DFModel-predicted mappings versus measured performance on real systems (abstract) (abstract claim)
- 1.52X higher performance, 1.59X better cost efficiency, 1.6X better power efficiency: dataflow vs non-dataflow architectures for LLM training (abstract) (abstract claim)
- 6.13X: speedup of DFModel-optimized dataflow mapping vs non-dataflow mappings from Calculon on an industrial dataflow system (abstract) (abstract claim)
- 1.52X: speedup vs a vendor-provided dataflow mapping on the same industrial system (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is the DFModel paper, but the record's description does not match it. The abstract is about mapping dataflow computation graphs onto large-scale systems across inter-chip and intra-chip levels, evaluated on LLM training, DLRM, HPL and FFT. It does not mention speculative decoding, pricing speculation analytically in bytes and FLOPs, or a tree SD acceptance sweep on SN40L.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: DFModel
- As recorded (venue, year): arXiv, 2024 (S. Ko et al.)
- Repo says: Oct 28 draft: prices speculation analytically in bytes and FLOPs. Diagnosis: 'tree SD acceptance sweep on SN40L'.
- How the repo got this: Oct 28 draft ref 17: '[CITE: verify id]'.

## Cited in

- deliverables/dse_framing_20261027/diagnosis_2026-10-28.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2412.16432 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2412.16432 (lab/fetch.py); nothing was read.
