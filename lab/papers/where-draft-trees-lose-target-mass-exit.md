---
key: where-draft-trees-lose-target-mass-exit
title: Where Draft Trees Lose Target Mass: Exit-Guided Speculative Decoding
authors: Shijing Hu, Xuancheng Ren, Zhihui Lu et al.
year: 2026
id: arXiv:2610.11750
url: https://arxiv.org/abs/2610.11750
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: verification
one_line: Proposes an exact, level-parallel tree verifier and a drafter-training method that uses missing target probability, to speed up tree-based speculative decoding.
---


## What it does

The paper analyses draft-target mismatch in tree-based speculative decoding and gives a canonical exit law that bounds expected output-block length for exact path verifiers. It proposes Tree Exit Verification, an exact level-parallel verifier, and Exit-Guided Draft-Tree Training (ExitTrain), which uses missing target probability as node-level feedback. Experiments on dialogue, code and math reasoning are reported as validating fixed-tree equivalence.

## Setup

Not recorded.

## Numbers

- 13%: increase in average output-block length from ExitTrain (abstract claim)
- 15%: reduction in verifier-stage latency from TEV (abstract claim)
- 14%: end-to-end speedup over DDTree (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2610.11750 (lab/fetch.py); nothing was read.
