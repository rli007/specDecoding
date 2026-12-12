---
key: lever-speculative-llm-inference-on-smart
title: Lever: Speculative LLM Inference on Smartphones
authors: Tuowei Wang, Fengzu Li, Yanfan Sun et al.
year: 2026
id: arXiv:2605.16786
url: https://arxiv.org/abs/2605.16786
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: verification
one_line: Lever is a smartphone system that speeds up flash-backed LLM inference by applying speculative decoding with I/O-aware drafting and early-exit verification pruning.
---

## What it does

The abstract describes Lever, a system for flash-backed LLM inference on smartphones where a small draft model stays in DRAM and a flash-resident target verifies candidate tokens. It optimizes drafting (I/O- and compute-aware token trees), verification (early-exit pruning of low-value branches) and mapping onto mobile CPU-NPU hardware.

## Setup

Not recorded.

## Numbers

- 2.93x: average latency reduction over baseline flash-offloaded inference (abstract) (abstract claim)
- 1.50x: latency reduction over conventional speculative decoding (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2605.16786 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2605.16786 (lab/fetch.py); nothing was read.
