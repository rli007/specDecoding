---
key: trispec-ternary-speculative-decoding-via
title: TriSpec: Ternary Speculative Decoding via Lightweight Proxy Verification
authors: Haoyun Jiang, Junqi He, Feng Hong et al.
year: 2026
id: arXiv:2601.23180
url: https://arxiv.org/abs/2601.23180
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: verification
one_line: TriSpec uses a lightweight proxy to verify speculative drafts and calls the full target model only for uncertain tokens, cutting target invocations.
---


## What it does

The abstract proposes TriSpec, a ternary speculative decoding framework in which a lightweight proxy approves easily verifiable draft sequences and the full target model is engaged only for uncertain tokens. It says TriSpec can be integrated with EAGLE-3 and was evaluated on Qwen3 and DeepSeek-R1-Distill-Qwen/LLaMA families. It reports up to 35% speedup over standard SD and up to 50% fewer target model invocations while maintaining comparable accuracy.

## Setup

Not recorded.

## Numbers

- up to 35%: speedup over standard SD (abstract) (abstract claim)
- up to 50%: fewer target model invocations (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2601.23180 (lab/fetch.py); nothing was read.
