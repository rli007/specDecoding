---
key: lossless-but-not-free
title: Lossless but Not Free: An Empirical Anatomy of Speculative Decoding on Consumer Hardware
authors: Param Chordiya
year: 2026
id: arXiv:2607.17283
url: https://arxiv.org/abs/2607.17283
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: verification, background
one_line: This paper benchmarks speculative decoding across five draft/target backend configurations on a consumer Apple-silicon laptop and explains when it is actually faster.
---

## What it does

The authors present a from-scratch, device-agnostic speculative decoding implementation and an empirical study across five draft/target backend configurations on a consumer Apple-silicon laptop. Distribution equivalence is checked with a two-sample test over about 9,200 tokens per method, and greedy sequences agree exactly. The best configuration reaches a 1.61x speedup at K=6, but three of five configurations slow down, partly because the quantized Metal backend runs 'parallel' verification serially.

## Setup

Not recorded.

## Numbers

- 1.61x: best measured wall-clock speedup, at K=6 (abstract) (abstract claim)
- 69.7% to 37.8%: acceptance profile, from K=1 to the optimum (abstract) (abstract claim)
- 3 of 5: configurations that decelerate (abstract) (abstract claim)
- chi-squared = 162.5, dof = 200, p = 0.976: two-sample distribution-equivalence test over roughly 9,200 real-model tokens per method (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Identity matches (single author Param Chordiya, submitted 19 Jul 2026). The record's specific claim that verification cost jumps when the backend switches from per-position matrix-vector kernels to a matrix-matrix kernel does not appear in the abstract. The abstract instead says the quantized Metal backend executes 'parallel' verification serially, and that three of five configurations decelerate. Only the abstract was read, so the full text may contain the kernel-switch analysis.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: 'Lossless but Not Free' (Chordiya)
- As recorded (venue, year): not recorded (bib key chordiya2026lossless, author 'P. Chordiya')
- Repo says: Review: cited with CAST as 'GPU/Apple kernel-boundary steps (cite-only)'; 'verification cost jumps when the backend switches from per-position matrix-vector kernels to a matrix-matrix kernel'.
- How the repo got this: Review: '(cite-only)'. Review method: 'five literature scanners ... and primary-source verification of the top five threats'.

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2607.17283 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2607.17283 (lab/fetch.py); nothing was read.
