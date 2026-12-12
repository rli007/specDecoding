---
key: depth-pruning-analysis
title: The Unreasonable Ineffectiveness of the Deeper Layers
authors: Andrey Gromov, Kushal Tirumala, Hassan Shapourian et al.
year: 2024
id: arXiv:2403.17887
url: https://arxiv.org/abs/2403.17887
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: verification
one_line: It prunes contiguous blocks of layers from LLMs and heals the damage with brief parameter-efficient finetuning, showing robustness to deep-layer removal.
---

## What it does

The paper studies how knowledge is stored in LLM weights by removing layers, choosing the block to prune by cross-layer similarity, and then applying a small amount of finetuning to heal the damage. The abstract reports minimal performance degradation until a large fraction of layers is removed. It uses QLoRA so experiments fit on a single 40GB A100.

## Setup

Not recorded.

## Numbers

- up to half: fraction of layers that can be removed for some common open-weight models with minimal performance degradation (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: 'Earlier depth-pruning analysis'
- As recorded (venue, year): not recorded
- Repo says: Link text only ('Earlier depth-pruning analysis'), next to the LinearPatch link in the sentence about activation repair after layer removal.
- How the repo got this: no statement

## Cited in

- research/sphinx_quality_20261130/README.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2403.17887 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2403.17887 (lab/fetch.py); nothing was read.
