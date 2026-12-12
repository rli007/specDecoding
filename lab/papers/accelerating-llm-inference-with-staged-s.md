---
key: accelerating-llm-inference-with-staged-s
title: Accelerating LLM Inference with Staged Speculative Decoding
authors: Benjamin Spector, Chris Re
year: 2023
id: arXiv:2308.04623
url: https://arxiv.org/abs/2308.04623
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-11
bears_on: verification
one_line: It speeds up small-batch LLM decoding by organizing the draft as a tree and adding a second stage of speculative drafting.
---

## What it does

The abstract proposes staged speculative decoding for small-batch, on-device LLM inference. It restructures the speculative batch as a tree, which reduces generation cost and increases expected tokens per batch, and adds a second stage of speculative decoding. The result is reported on a 762M-parameter GPT-2-L model.

## Setup

Not recorded.

## Numbers

- 3.16x: reduction in single-batch decoding latency with a 762M-parameter GPT-2-L model, output quality preserved (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-11: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2308.04623 (lab/fetch.py); nothing was read.
