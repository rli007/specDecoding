---
key: from-positionwise-confidence-to-prefix-s
title: From Positionwise Confidence to Prefix Scheduling: Verifier Skipping in Speculative Decoding
authors: Haoxuan Luo, Jameson Sandler, Ferdinando Fioretto
year: 2026
id: arXiv:2608.14787
url: https://arxiv.org/abs/2608.14787
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: verification
one_line: The paper tests skipping the target verifier call in speculative diffusion decoding and finds that which prefixes to commit is the main difficulty.
---

## What it does

The paper studies verifier skipping in speculative diffusion decoding, a lossy policy that commits a selected draft prefix without calling the target verifier. It compares raw confidence with learned marginal and conditional survival scores under Strict SDD, lenience and top-k baselines. On HumanEval it concludes that the key challenge is prefix scheduling rather than token prediction alone.

## Setup

Not recorded.

## Numbers

- 9.6% to 13.5%: verifier calls saved at the same observed pass@1 as Strict SDD, HumanEval (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2608.14787 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2608.14787 (lab/fetch.py); nothing was read.
