---
key: ziplm
title: ZipLM: Inference-Aware Structured Pruning of Language Models
authors: Eldar Kurtic, Elias Frantar, Dan Alistarh
year: 2023
id: arXiv:2302.04089
url: https://arxiv.org/abs/2302.04089
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: verification, background
one_line: Proposes ZipLM, an inference-aware structured pruning method that removes model components to meet target runtime speedups.
---

## What it does

The paper proposes ZipLM, a structured compression method for LLMs that iteratively removes components with the worst loss-runtime trade-off to meet target speedups in a given inference environment. The abstract says it works across one-shot and gradual compression and for BERT and GPT-style models. It compares ZipLM against prior BERT distillation and pruning methods and against DistilGPT2.

## Setup

Not recorded.

## Numbers

- 60% smaller and 30% faster: compressed GPT2 model compared with DistilGPT2 (abstract's wording) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: ZipLM
- As recorded (venue, year): not recorded
- Repo says: 'Hardware-aware structured pruning has established baselines such as ZipLM.'
- How the repo got this: no statement

## Cited in

- research/row_pilots_20261130/README.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2302.04089 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2302.04089 (lab/fetch.py); nothing was read.
