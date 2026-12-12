---
key: tuned-lens
title: Eliciting Latent Predictions from Transformers with the Tuned Lens
authors: Nora Belrose, Igor Ostrovsky, Lev McKinney et al.
year: 2023
id: arXiv:2303.08112
url: https://arxiv.org/abs/2303.08112
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: verification, background
one_line: Introduces the tuned lens, a per-layer affine probe that decodes hidden states of a frozen transformer into vocabulary predictions.
---

## What it does

The paper analyzes transformers as iterative inference and trains an affine probe for each block of a frozen pretrained model to decode hidden states into vocabulary distributions. The method, the tuned lens, refines the earlier logit lens and is reported to be more predictive, reliable and unbiased. The authors also report causal experiments and use latent prediction trajectories to detect malicious inputs.

## Setup

Not recorded.

## Numbers

- up to 20B parameters: largest autoregressive language models tested (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Tuned Lens
- As recorded (venue, year): not recorded
- Repo says: Link only, attached to the paragraph that reads each layer's normalized residual stream through the target's own output head. The README makes no statement about what the paper shows.
- How the repo got this: no statement

## Cited in

- research/layer_contribution_20261130/README.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2303.08112 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2303.08112 (lab/fetch.py); nothing was read.
