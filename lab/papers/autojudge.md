---
key: autojudge
title: AutoJudge: Judge Decoding Without Manual Annotation
authors: Roman Garipov, Fedor Velikonivtsev, Ivan Ermakov et al.
year: 2025
id: arXiv:2504.20039
url: https://arxiv.org/abs/2504.20039
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: acceptance
one_line: AutoJudge speeds up LLM inference by skipping verification of tokens that do not affect answer quality, using a cheap learned classifier on embeddings and no human annotation.
---

## What it does

The abstract describes AutoJudge as a task-specific lossy speculative decoding method. It uses a semi-greedy search to find which target-draft token mismatches must be corrected to preserve quality. It then trains a lightweight classifier on existing LLM embeddings to predict at inference time which mismatched tokens can be accepted.

## Setup

Not recorded.

## Numbers

- up to ~2x speedup over speculative decoding, with a drop of 1% or less in accuracy: GSM8k with the Llama 3.1 70B target model (abstract) (abstract claim)
- 25 or more tokens accepted per speculation cycle, with a 2% drop in Pass@1: LiveCodeBench programming benchmark (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2504.20039 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2504.20039 (lab/fetch.py); nothing was read.
