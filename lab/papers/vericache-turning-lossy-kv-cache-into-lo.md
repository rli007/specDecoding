---
key: vericache-turning-lossy-kv-cache-into-lo
title: VeriCache: Turning Lossy KV Cache into Lossless LLM Inference
authors: Jiayi Yao, Samuel Shen, Kuntai Du et al.
year: 2026
id: arXiv:2605.17613
url: https://arxiv.org/abs/2605.17613
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: It proposes a framework that drafts with a compressed KV cache and verifies against the full KV cache so outputs match full-KV decoding.
---

## What it does

The abstract presents VeriCache, which uses a compressed (lossy) KV cache to draft tokens and verifies them against the full KV cache. It claims identical outputs to full-KV inference, with the full KV cache kept out of GPU memory and swapped in for verification. It says the approach composes with traditional speculative decoding.

## Setup

Not recorded.

## Numbers

- up to 4X: throughput relative to full-KV inference, per the abstract, while producing identical outputs (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2605.17613 (lab/fetch.py); nothing was read.
