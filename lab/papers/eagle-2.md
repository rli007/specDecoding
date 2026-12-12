---
key: eagle-2
title: EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees
authors: Yuhui Li, Fangyun Wei, Chao Zhang et al.
year: 2024
id: arXiv:2406.16858
url: https://arxiv.org/abs/2406.16858
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters, background
one_line: Makes EAGLE-style speculative decoding faster by building a dynamic, context-dependent draft tree from draft-model confidence.
---

## What it does

EAGLE-2 replaces EAGLE's static draft tree with a context-aware dynamic draft tree, using the draft model's confidence scores as approximations of acceptance rates. The abstract reports evaluation on three LLM series and six tasks, with the output distribution unchanged. The abstract does not give the node counts, GPUs or hardware named in the record.

## Setup

Not recorded.

## Numbers

- 3.05x-4.26x: speedup ratios across three LLM series and six tasks (abstract) (abstract claim)
- 20%-40% faster than EAGLE-1: speed relative to EAGLE-1 (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: EAGLE-2
- As recorded (venue, year): EMNLP 2024 (Y. Li, F. Wei, C. Zhang, H. Zhang)
- Repo says: Named as the tree method SpecMQuant measured ('EAGLE-2 [32] trees of 30-60 nodes on an A100 and an RTX 3090').
- Numbers the repo attributes to it (unverified): none of its own
- How the repo got this: Oct 28 draft ref 32: '[CITE: verify id]'.

## Cited in

- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2406.16858 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2406.16858 (lab/fetch.py); nothing was read.
