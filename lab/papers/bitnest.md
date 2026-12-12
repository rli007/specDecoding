---
key: bitnest
title: BitNest: Bit-Nested Speculative Decoding for Memory-Efficient LLM Inference Acceleration
authors: Chence Yang, Ningxi Cheng, Arash Akbari et al.
year: 2026
id: arXiv:2610.02800
url: https://arxiv.org/abs/2610.02800
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: quantization, drafters
one_line: Proposes BitNest, a bit-nested speculative decoding framework that embeds a low-precision draft inside the higher-precision target's weights so one representation serves as both draft and target.
---

## What it does

The abstract proposes BitNest, which embeds a low-precision draft directly into the higher-precision target representation so both models share one physical weight representation. The low-precision base is built first and the target is recovered by residual refinement. The paper also extends the progressive-precision design to the KV cache.

## Setup

Not recorded.

## Numbers

- 95.2%: average speculative acceptance rate across multiple 7B-8B LLMs (abstract) (abstract claim)
- 1.48-1.61x: end-to-end speedup over FP16 autoregressive decoding (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: BitNest
- As recorded (venue, year): not recorded
- Repo says: Listed with BS-Spec as precision-split drafting on GPUs or non-systolic datapaths.
- How the repo got this: no statement

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2610.02800 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2610.02800 (lab/fetch.py); nothing was read.
