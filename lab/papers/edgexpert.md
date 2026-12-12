---
key: edgexpert
title: EdgeXpert: An Edge Device for Memory-Efficient LLM Inference with Mixture-of-Experts and Speculative Decoding
authors: Sangwoo Ha, Hyunwoo Seo, Yurim Jo et al.
year: 2026
id: arXiv:2608.05303
url: https://arxiv.org/abs/2608.05303
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware
one_line: EdgeXpert is an edge LLM accelerator that resolves the conflict between mixture-of-experts sparsity and speculative decoding in external-memory access.
---

## What it does

The abstract presents EdgeXpert, a software-hardware co-designed LLM accelerator for on-device inference that combines speculative decoding with mixture-of-experts. It proposes prompt-wise expert reuse in prefill and depth-aware expert coalescing in decoding, loading only salient channels. The design is synthesized in Samsung 28nm technology.

## Setup

Not recorded.

## Numbers

- up to 56.3%: latency reduction compared to prior works (abstract) (abstract claim)
- 44.1%: energy reduction compared to prior works (abstract) (abstract claim)
- 800 MHz: clock frequency of the Samsung 28nm synthesis (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: EdgeXpert
- As recorded (venue, year): MICRO 2026 (Nov 2-4)
- Repo says: One of 'three fixed-design-point SD accelerators' at MICRO 2026 missing from the related-work lists.
- How the repo got this: no statement for EdgeXpert itself; the companion entries are marked 'titles only'

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2608.05303 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2608.05303 (lab/fetch.py); nothing was read.
