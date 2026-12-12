---
key: smart
title: SMART: When is it Actually Worth Expanding a Speculative Tree?
authors: Lifu Wang, Pan Zhou
year: 2026
id: arXiv:2604.09731
url: https://arxiv.org/abs/2604.09731
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: rows
one_line: SMART decides at runtime whether to expand each speculative tree node by comparing marginal benefit to cost, to maximize end-to-end speedup.
---

## What it does

SMART is a training-free controller that decides at inference time when to expand a speculative tree node, expanding a node only when its marginal benefit-cost ratio exceeds the tree-level speedup. It is presented as a plug-in for frameworks such as MSD and EAGLE. The authors argue that large trees can cause negative wall-clock speedup because drafting and verifying costs grow super-linearly.

## Setup

Not recorded.

## Numbers

- 20.0%: average additional speedup for MLLMs (abstract) (abstract claim)
- 15.4%: average additional speedup for LLMs (abstract) (abstract claim)
- three MLLMs and four LLMs: number of models in the evaluation (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: SMART
- As recorded (venue, year): arXiv, 2026 (v2 Jun 2026) (L. Wang, P. Zhou); not recorded
- Repo says: Oct 28 draft: 'SMART expands a tree by marginal benefit against cost'; with Sequoia, 'both treat t(N) as an input'. ISCA intro: 'applies marginal benefit-cost analysis to runtime tree expansion'.
- Repo says: 'uses runtime marginal benefit/cost for tree construction'.
- How the repo got this: no statement

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/first-author-tradeoff-project.md
- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/study_scope.md
- docs/repo_review_throughput_2026-09-07.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2604.09731 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2604.09731 (lab/fetch.py); nothing was read.
