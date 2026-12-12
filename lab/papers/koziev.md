---
key: koziev
title: Evaluating Losslessness in Speculative Decoding Under Finite-Precision Inference
authors: Ilya Koziev, Leonid Sinev, Ivan Oseledets
year: 2026
id: arXiv:2609.15504
url: https://arxiv.org/abs/2609.15504
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: acceptance, background
one_line: It shows that BF16 finite-precision inference often makes speculative decoding diverge from the autoregressive reference trajectory, while FP32 does not.
---

## What it does

The abstract argues that lossless speculative decoding is guaranteed algorithmically but implemented with finite-precision arithmetic, where small numerical differences can cause divergent generation trajectories. Using Orthrus across 1,190 prompts from 12 domains, exact trajectory matching under BF16 occurs for only a minority of generations. FP32 inference yields exact trajectory matching on all evaluated prompts.

## Setup

Not recorded.

## Numbers

- 1,190 prompts from 12 domains: evaluation set size and coverage (abstract claim)
- 45%: exact trajectory matching under BF16 for the authors' checkpoint generations (abstract claim)
- 43%: exact trajectory matching under BF16 for their independently trained model (abstract claim)
- all evaluated prompts: exact trajectory matching under FP32 inference (stated qualitatively, no percentage) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is a research paper (marked 'under review'), not a review. Its subject is finite-precision floating-point divergence in speculative decoding, studied with the Orthrus hybrid autoregressive-diffusion architecture under BF16 versus FP32. The abstract does not discuss quantized greedy speculative decoding or scale groups, so the record's description is misleading.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Koziev et al.
- As recorded (venue, year): not recorded (bib key koziev2026losslessness)
- Repo says: Review: evidence that non-exactness of quantized greedy SD has causes other than scale groups.
- Numbers the repo attributes to it (unverified): 'a lossless-by-construction method matches its sequential BF16 trajectory on only ~45% of prompts, 100% in FP32' (review)
- How the repo got this: no per-paper statement; review method line mentions 'primary-source verification of the top five threats'

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2609.15504 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2609.15504 (lab/fetch.py); nothing was read.
