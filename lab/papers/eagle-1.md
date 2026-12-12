---
key: eagle-1
title: EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty
authors: Yuhui Li, Fangyun Wei, Chao Zhang et al.
year: 2024
id: arXiv:2401.15077
url: https://arxiv.org/abs/2401.15077
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters, background
one_line: A speculative sampling framework that drafts at the feature level, using a one-step-advanced token sequence to reduce feature uncertainty.
---

## What it does

EAGLE performs autoregression at the feature (second-to-top-layer) level and adds a token sequence advanced by one time step to resolve the uncertainty of feature-level prediction. The abstract reports evaluation on Vicuna, LLaMA2-Chat, Mixtral 8x7B Instruct and tasks including dialogue, code, math and instruction following, with the generated text distribution maintained. The abstract does not discuss draft trees.

## Setup

Not recorded.

## Numbers

- 2.7x-3.5x latency speedup; doubled throughput: for LLaMA2-Chat 70B (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: EAGLE (EAGLE-1)
- As recorded (venue, year): ICML 2024 (Y. Li, F. Wei, C. Zhang, H. Zhang)
- Repo says: Oct 28 draft cites it with Medusa and EAGLE-3 for 'tree drafters widen the candidate set [3, 4, 5]'.
- Numbers the repo attributes to it (unverified): docs/history/CLAUDE_2026-08-16.md: 'measured tau near the paper's ~3.5-4 for Vicuna-7B'
- How the repo got this: Oct 28 draft ref 4: '[CITE: verify id]'. No statement otherwise.

## Cited in

- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- docs/history/CLAUDE_2026-08-16.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2401.15077 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2401.15077 (lab/fetch.py); nothing was read.
