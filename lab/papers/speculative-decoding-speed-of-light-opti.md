---
key: speculative-decoding-speed-of-light-opti
title: Speculative Decoding Speed-of-Light: Optimal Lower Bounds via Branching Random Walks
authors: Sergey Pankratov, Dan Alistarh
year: 2025
id: arXiv:2512.11718
url: https://arxiv.org/abs/2512.11718
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: rows
one_line: Derives a logarithmic-in-verifier-capacity upper bound on tokens accepted per speculative iteration and checks it empirically on Llama models.
---

## What it does

The paper gives lower bounds on the runtime of deterministic speculative generation by linking token generation to branching random walks, which allows analysis of optimal draft tree selection. It bounds the expected number of tokens predicted per speculative iteration by a term involving log(P), where P is the verifier's capacity, together with the expected entropy and a second log-moment of the verifier's output distribution. It says empirical evaluations on Llama models are consistent with the bound.

## Setup

Not recorded.

## Numbers

- E[X] <= (mu + mu_(2)) log(P)/mu^2 + O(1): Bound on expected tokens predicted per speculative iteration, with P = verifier capacity, mu = expected entropy, mu_(2) = expected second log-moment (a formula; the abstract gives no numeric result) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2512.11718 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2512.11718 (lab/fetch.py); nothing was read.
