---
key: judge-decoding
title: Judge Decoding: Faster Speculative Sampling Requires Going Beyond Model Alignment
authors: Gregor Bachmann, Sotiris Anagnostidis, Albert Pumarola et al.
year: 2025
id: arXiv:2501.19309
url: https://arxiv.org/abs/2501.19309
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: acceptance
one_line: Judge Decoding adds a trained judge module on the target model's embeddings that accepts draft tokens which are valid but not aligned with the target distribution.
---

## What it does

The abstract argues that standard speculative decoding rejects many valid draft tokens, which limits speedups. It proposes training a compact module on top of the target model's embeddings to produce judgements that accept correct but non-aligned continuations. The method is shown on the Llama-3.1 family.

## Setup

Not recorded.

## Numbers

- 9x speedup over Llama-405B: 8B/405B-Judge configuration, while maintaining quality across benchmarks (abstract) (abstract claim)
- 141 tokens/s for 8B/70B-Judge and 129 tokens/s for 8B/405B: throughput in optimized inference frameworks on 2 and 8 H100 GPUs respectively (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2501.19309 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2501.19309 (lab/fetch.py); nothing was read.
