---
key: specexec
title: SpecExec: Massively Parallel Speculative Decoding for Interactive LLM Inference on Consumer Devices
authors: Ruslan Svirschevski, Avner May, Zhuoming Chen et al.
year: 2024
id: arXiv:2406.02532
url: https://arxiv.org/abs/2406.02532
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: rows
one_line: SpecExec runs speculative decoding with a large cache tree on consumer GPUs that offload model weights, to speed up 50B+ parameter LLMs.
---

## What it does

SpecExec is a parallel decoding method for consumer devices that offload large models to RAM or SSD. It takes the most probable continuation from the draft model to build a cache tree that the target validates in a single pass. The abstract claims it can generate up to 20 tokens per target iteration.

## Setup

Not recorded.

## Numbers

- up to 20 tokens: generated per target model iteration (abstract) (abstract claim)
- 4-6 tokens/s: for 50B+ parameter LLMs on consumer GPUs with RAM offloading, 4-bit quantization (abstract) (abstract claim)
- 2-3 tokens/s: for the same setting with 16-bit weights (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Identity is right, but the abstract says nothing about tree budgets relative to a ~66-row knee or about Sphinx or 32-64 GB/s NF4 bandwidth. Those parts of the record cannot be checked against this page; the abstract only describes a cache tree validated in one pass and up to 20 tokens per target iteration.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: SpecExec [memory note only]; SpecExec
- As recorded (venue, year): not recorded
- Repo says: Needs tree budgets far past the ~66-row knee, 'so not free on Sphinx at 32-64 GB/s NF4'.
- Repo says: 'Needs budgets far past our ~66-row knee, so not free on Sphinx at 32-64 GB/s NF4.'
- Numbers the repo attributes to it (unverified): '12/18.8/20.6 accepted tokens at tree budgets 256/1024/2048 (7B draft, 70B target, offloading)'
- Numbers the repo attributes to it (unverified): '12/18.8/20.6 accepted tokens at tree budgets 256/1024/2048 (7B draft, 70B target, offloading)' (memory).
- How the repo got this: 'Web search on 2026-10-04'
- How the repo got this: 'Web search on 2026-10-04'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-prior-art-free-rows-2026-10-04.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2406.02532 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2406.02532 (lab/fetch.py); nothing was read.
