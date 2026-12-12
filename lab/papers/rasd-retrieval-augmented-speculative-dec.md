---
key: rasd-retrieval-augmented-speculative-dec
title: RASD: Retrieval-Augmented Speculative Decoding
authors: Guofeng Quan, Wenfeng Feng, Chuzhan Hao et al.
year: 2025
id: arXiv:2503.03434
url: https://arxiv.org/abs/2503.03434
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-11
bears_on: rows
one_line: The paper merges retrieval-based draft candidates into a model-based speculative decoding tree, pruned by the drafter's own distribution, to speed up LLM inference.
---

## What it does

The abstract describes retrieval-augmented speculative decoding that adds retrieval candidates to model-based drafting. It prunes the retrieval tree using the draft model's probability distribution and merges it with the draft model's tree by longest prefix matching into one tree for verification. The authors claim state-of-the-art acceleration on DocQA, Summary, Code and In-Domain QA.

## Setup

Not recorded.

## Numbers

- none recorded (open the full text before quoting a number)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-11: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2503.03434 (lab/fetch.py); nothing was read.
