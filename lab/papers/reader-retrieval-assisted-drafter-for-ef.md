---
key: reader-retrieval-assisted-drafter-for-ef
title: READER: Retrieval-Assisted Drafter for Efficient LLM Inference
authors: Maxim Divilkovskiy, Vitaly Malygin, Sergey Zlobin et al.
year: 2025
id: arXiv:2508.09072
url: https://arxiv.org/abs/2508.09072
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-11
bears_on: rows
one_line: READER is a lossless speculative decoding method that builds draft trees from retrieved high-probability continuations instead of a trained draft model.
---

## What it does

READER is presented as a provably lossless speculative decoding framework that avoids training an auxiliary draft model. It formalizes drafting as stochastic tree construction using natural-language redundancy and adds a batch-scalable KV-cache strategy. The abstract reports speedups on single-prompt and batched inference and says output equivalence is preserved.

## Setup

Not recorded.

## Numbers

- up to 6.13x: wall-clock speedup on single-prompt inference (abstract) (abstract claim)
- up to 5.92x: speedup on batched inference (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The title matches. The abstract describes READER as bypassing the training of an auxiliary draft model and building a stochastic draft tree from the redundancy of natural language. It does not mention an EAGLE or EAGLE-3 tree, a trie plus suffix-array datastore, Llama3.1-8B, HumanEval, the RAG 10.24x vs 5.31x comparison, or Tables 2 and 3. The record's EAGLE-3 framing is therefore not supported by the abstract and sits in some tension with its 'bypasses' wording. The 6.13x figure matches the abstract's single-prompt headline, but the abstract does not name HumanEval or EAGLE-3 for it.)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-11: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2508.09072 (lab/fetch.py); nothing was read.
