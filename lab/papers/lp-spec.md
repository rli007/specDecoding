---
key: lp-spec
title: LP-Spec: Leveraging LPDDR PIM for Efficient LLM Mobile Speculative Inference with Architecture-Dataflow Co-Optimization
authors: Siyuan He, Zhantong Zhu, Yandong He et al.
year: 2025
id: arXiv:2508.07227
url: https://arxiv.org/abs/2508.07227
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: hardware
one_line: LP-Spec is a hardware-software co-design that runs speculative LLM inference on LPDDR5 processing-in-memory hardware for mobile devices.
---

## What it does

The abstract describes LLM inference on mobile devices limited by memory bandwidth, and notes that speculative inference creates GEMM-heavy workloads that GEMV-accelerated PIM designs handle poorly. It presents LP-Spec, an architecture-dataflow co-design on hybrid LPDDR5 PIM with draft-token pruning and dynamic workload scheduling. The page lists 'Accepted by ICCAD'25' in comments.

## Setup

Not recorded.

## Numbers

- 13.21x: performance improvement vs end-to-end LLM inference on other mobile solutions (mobile NPUs or GEMV-accelerated PIMs) (abstract claim)
- 7.56x: energy efficiency improvement vs the same mobile baselines (abstract claim)
- 99.87x: energy-delay-product (EDP) improvement vs the same mobile baselines (abstract claim)
- 12.83x: EDP reduction vs prior AttAcc PIM (abstract claim)
- 415.31x: EDP reduction vs RTX 3090 GPU (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2508.07227 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2508.07227 (lab/fetch.py); nothing was read.
