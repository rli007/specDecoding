---
key: draft-and-verify-self-speculative
title: Draft & Verify: Lossless Large Language Model Acceleration via Self-Speculative Decoding
authors: Jun Zhang, Jue Wang, Huan Li et al.
year: 2023
id: arXiv:2309.08168
url: https://arxiv.org/abs/2309.08168
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: Accelerates LLM decoding by drafting with the same model while skipping some intermediate layers, then verifying losslessly with the full model.
---

## What it does

The abstract describes self-speculative decoding, where the same LLM drafts by selectively skipping some intermediate layers and then verifies the drafts with the original LLM in one forward pass, so output stays identical to the unaltered model. It states that no extra network training and no extra memory footprint are needed.

## Setup

Not recorded.

## Numbers

- up to 1.99x: end-to-end speedup, stated for benchmarks with LLaMA-2 and its variants (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2309.08168 (lab/fetch.py); nothing was read.
