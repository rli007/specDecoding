---
key: deft
title: DeFT: Decoding with Flash Tree-attention for Efficient Tree-structured LLM Inference
authors: Jinwei Yao, Kaiqi Chen, Kexun Zhang, et al.
year: 2025
id: none recorded (https://proceedings.iclr.cc/paper_files/paper/2025/hash/a6df53f082619d02b9fad64a022e5de3-Abstract-Conference.html)
url: https://proceedings.iclr.cc/paper_files/paper/2025/hash/a6df53f082619d02b9fad64a022e5de3-Abstract-Conference.html
identity: verified 2026-12-01
depth: read
checked: 2026-12-01
bears_on: rows, tooling
stance: baseline
one_line: DeFT groups queries by shared KV tiles and merges their partial attention results using the tree topology.
---


## What it does

DeFT-Flatten lays out KV blocks in depth-first order, uses masks to preserve ancestry, and reduces partial attention results per query. It targets redundant KV reads without changing the proposal tree.

## Setup

Llama 3 8B on A100-80GB. The speculative workload reconstructs Medusa trees from APPS traces with fixed recorded acceptance lengths. Table 5 times decoding on the reconstructed workload.

## Numbers

- 1.50×: average decoding speedup at 64 speculative queries for DeFT-Flatten versus Radix Attention (46.60 s versus 69.75 s) (published ICLR paper, Section 4, Table 5, t=64; trace setup in Table 4)

## What it means for us

Use the same tree and acceptance to isolate shared-prefix traffic. Compile or bound the changed KV reads and partial reductions on the Sphinx scratchpad before applying a GPU speedup to a whole Sphinx round.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: DeFT
- As recorded (venue, year): no venue text; the URL is on proceedings.iclr.cc under paper/2025
- Repo says: 'DeFT reuses shared-prefix KV traffic in GPU tree attention.' Consequence: 'Compare against a GPU kernel that already reuses the prefix.'
- How the repo got this: no per-paper statement (Nov 30 update header only)

## Cited in

- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: Two independent readers located Table 5 in the ICLR proceedings and arXiv full text. The proceedings PDF fixes the version for the measured comparison: https://proceedings.iclr.cc/paper_files/paper/2025/file/a6df53f082619d02b9fad64a022e5de3-Paper-Conference.pdf .
