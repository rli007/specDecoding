---
key: bs-spec
title: BS-Spec: BFP-Based Bit-Sharing for Self-Speculative LLM Decoding with LUT-Driven Mixed-Precision Acceleration
authors: Jiwoo Kim, Gunho Park, Sunwoo Yoo et al.
year: 2026
id: arXiv:2610.22877
url: https://arxiv.org/abs/2610.22877
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: quantization, drafters
one_line: Builds self-speculative decoding by sharing bits of one block-floating-point model between draft and target, paired with a custom mixed-precision accelerator.
---

## What it does

Presents BS-Spec, which derives draft models from a single block-floating-point target by loading only the most significant bits of weights and the KV cache while keeping shared exponents. Offline calibration selects a precision pair per serving regime, and a LUT-based mixed-precision accelerator runs both draft and target computation.

## Setup

Not recorded.

## Numbers

- up to 1.9x: speedup over conventional autoregressive decoding (abstract claim)
- 67.2%: average improvement in speedup over the evaluated bit-sharing self-speculative baselines (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Same work, but the record's framing does not match the abstract. The abstract does not mention GPUs or non-systolic datapaths. It describes a mixed-precision block-floating-point accelerator with a LUT-based variable-precision datapath, i.e. a custom hardware design (primary category cs.AR). The abstract does not name BitNest. The quoted review phrase does not appear on the page.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: BS-Spec
- As recorded (venue, year): 'an HPCA 2027 submission draft'
- Repo says: Review: 'precision-split drafting exists on GPUs and non-systolic datapaths (BS-Spec ...; BitNest ...)'.
- How the repo got this: no statement

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2610.22877 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2610.22877 (lab/fetch.py); nothing was read.
