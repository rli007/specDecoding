---
key: specpilot-autonomous-algorithm-discovery
title: SpecPilot: Autonomous Algorithm Discovery and Systems Optimization for Speculative Decoding
authors: Kunjun Li, Wenhao Chai, Yihao Liang et al.
year: 2026
id: arXiv:2611.02501
url: https://arxiv.org/abs/2611.02501
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: It is an agentic search system that finds lossless speculative-decoding speed-ups for specific deployments.
---

## What it does

The abstract says that parallel-draft speculative decoding systems may not reach the speedup their drafting allows, and it names three challenges: single-request weight reads, per-request verification cost with batching, and deployment-specific tuning. It presents SpecPilot, an agentic loop that uses a cost model and token forcing to discover lossless algorithm and systems optimizations. The abstract lists a lossless 12-bit weight format, tree verification for hybrid recurrent targets, two-level verification, and three batching mechanisms among its discoveries.

## Setup

Not recorded.

## Numbers

- 4.46x to 10.87x: speedup over autoregressive decoding, stock versus SpecPilot, with one request (abstract) (abstract claim)
- 1.94x to 3.93x: speedup over autoregressive decoding, stock versus SpecPilot, with batching (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2611.02501 (lab/fetch.py); nothing was read.
