---
key: hispec-hierarchical-speculative-decoding
title: HiSpec: Hierarchical Speculative Decoding for LLMs
authors: Avinash Kumar, Sujay Sanghavi, Poulami Das
year: 2025
id: arXiv:2510.01336
url: https://arxiv.org/abs/2510.01336
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: verification
one_line: HiSpec speeds up speculative decoding by using early-exit models for cheap intermediate verification with periodic full-model checks.
---

## What it does

The abstract introduces HiSpec, a speculative-decoding framework that uses early-exit models for low-overhead intermediate verification and reuses KV caches and hidden states across the draft, intermediate verifier and target. It periodically validates draft tokens accepted by the intermediate verifier against the target model to keep accuracy. Evaluations cover several benchmarks and models.

## Setup

Not recorded.

## Numbers

- 1.28x: average throughput improvement (abstract) (abstract claim)
- up to 2.01x: throughput improvement over baseline single-layer speculation (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2510.01336 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2510.01336 (lab/fetch.py); nothing was read.
