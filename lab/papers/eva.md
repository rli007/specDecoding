---
key: eva
title: EVA: Accelerating LLM Decoding via an Efficient Vector Quantization Architecture
authors: Bowen Duan, Cong Guo, Chiyue Wei et al.
year: 2026
id: arXiv:2605.24144
url: https://arxiv.org/abs/2605.24144
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware
one_line: EVA accelerates LLM decoding by computing directly with a weight codebook of vector-quantized weights instead of reconstructing the weights.
---

## What it does

The abstract presents EVA, a vector-quantization-based architecture for LLM decoding. It computes dot products between inputs and the weight codebook, turning decoding from GEMV into GEMM, and uses structured lookups from an output buffer to avoid memory bank conflicts. It is compatible with conventional prefill execution.

## Setup

Not recorded.

## Numbers

- up to 11.17x: speedup compared with the SOTA lookup-based architecture (abstract) (abstract claim)
- up to 7.17x: higher energy efficiency compared with the SOTA lookup-based architecture (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is the EVA paper, but the record's description does not match its abstract. The abstract describes weight-only vector quantization where input-codebook dot products and structured lookups replace weight reconstruction, with conflict-free memory access. It does not mention batched requests, tile reuse, a systolic core, or speculation. The page notes the paper was accepted to ISCA 2026.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: EVA
- As recorded (venue, year): ISCA 2026
- Repo says: Oct 28 draft: 'EVA reuses a weight tile across batched requests on a systolic core without speculation'. Diagnosis: 'EVA multi-request tile reuse'.
- How the repo got this: Oct 28 draft ref 36: '[CITE: verify title]'.

## Cited in

- deliverables/dse_framing_20261027/diagnosis_2026-10-28.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2605.24144 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2605.24144 (lab/fetch.py); nothing was read.
