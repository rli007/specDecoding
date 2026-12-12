---
key: tpu-v1
title: In-Datacenter Performance Analysis of a Tensor Processing Unit
authors: Norman P. Jouppi, Cliff Young, Nishant Patil et al.
year: 2017
id: arXiv:1704.04760
url: https://arxiv.org/abs/1704.04760
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware, background
one_line: This paper analyzes the performance and efficiency of Google's Tensor Processing Unit for datacenter neural-network inference against a CPU and a GPU.
---

## What it does

The abstract evaluates a custom ASIC, the Tensor Processing Unit, deployed in datacenters since 2015 to accelerate neural-network inference. It compares the TPU with a server-class Intel Haswell CPU and an Nvidia K80 GPU using production MLP, CNN and LSTM workloads. The authors report it is faster and more power-efficient than those contemporaries.

## Setup

Not recorded.

## Numbers

- 65,536 8-bit MACs: size of the matrix multiply unit (abstract) (abstract claim)
- 92 TOPS: peak throughput of the matrix unit (abstract) (abstract claim)
- 28 MiB: software-managed on-chip memory (abstract) (abstract claim)
- about 15X - 30X: speed relative to contemporary GPU or CPU (abstract) (abstract claim)
- about 30X - 80X: TOPS/Watt relative to contemporary GPU or CPU (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: TPU v1 [11]
- As recorded (venue, year): ISCA 2017 (N. P. Jouppi et al.)
- Repo says: '256x256 8-bit array. Loads the next weight tile while using the current one.' 'Same tile-loading cost, years earlier. Before LLMs and 4-bit weights.' Oct 28 draft: 'holds one weight tile plus one for double-buffering to hide the 256 cycles a tile takes to shift into its 256x256 array'.
- Numbers the repo attributes to it (unverified): 256x256 array; 256 cycles per tile shift (Oct 28 draft); 'four-tile weight FIFO, 256-cycle shift-in' (review, listed as to be verified)
- How the repo got this: Oct 28 draft ref 6: '[CITE: verify the 256-cycle tile shift and double-buffered weight statement in the primary text]'. Review: 'Before submission, verify by primary text what [6] ... actually state; do not state a buffer depth.'

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-quant-hw-directions-2026-09-23.md
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 1704.04760 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 1704.04760 (lab/fetch.py); nothing was read.
