---
key: ahasd-asynchronous-heterogeneous-archite
title: AHASD: Asynchronous Heterogeneous Architecture for LLM Adaptive Drafting Speculative Decoding on Mobile Devices
authors: Ma Zirui, Fan Zhihua, Li Wenxing et al.
year: 2026
id: arXiv:2604.25326
url: https://arxiv.org/abs/2604.25326
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-11
bears_on: verification
one_line: It is a hardware architecture that splits speculative drafting and verification across a mobile NPU and LPDDR5-PIM to run adaptive drafting asynchronously.
---

## What it does

The abstract presents AHASD, a task-level asynchronous mobile NPU-PIM heterogeneous architecture that runs drafting on PIM and verification on an NPU. It adds entropy-history-aware drafting control and time-aware pre-verification control, plus PIM-side attention and task-scheduling units. The page lists it as accepted to DAC 2026.

## Setup

Not recorded.

## Numbers

- up to 4.2x: throughput improvement over a GPU-only baseline (abstract) (abstract claim)
- up to 5.6x: energy-efficiency improvement over a GPU-only baseline (abstract) (abstract claim)
- 1.5x: throughput gain over the state-of-the-art GPU+PIM baseline (abstract) (abstract claim)
- 1.24x: energy-efficiency gain over the GPU+PIM baseline (abstract) (abstract claim)
- below 3%: hardware overhead as a share of DRAM area (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-11: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2604.25326 (lab/fetch.py); nothing was read.
