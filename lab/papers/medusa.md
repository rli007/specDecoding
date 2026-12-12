---
key: medusa
title: Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads
authors: Tianle Cai, Yuhong Li, Zhengyang Geng et al.
year: 2024
id: arXiv:2401.10774
url: https://arxiv.org/abs/2401.10774
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters, rows, background
one_line: Medusa adds extra decoding heads to a LLM to predict several future tokens and verifies the candidates as a tree.
---

## What it does

The abstract presents Medusa, which adds extra decoding heads to predict multiple subsequent tokens in parallel. It uses tree-based attention to build several candidate continuations and verify them together in each step. Medusa-1 and Medusa-2 fine-tuning variants are described.

## Setup

Not recorded.

## Numbers

- over 2.2x: speedup of Medusa-1 without compromising generation quality (abstract) (abstract claim)
- 2.3-3.6x: speedup of Medusa-2 (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Medusa [8]
- As recorded (venue, year): ICML 2024 (references.bib: PMLR vol. 235, pp. 5209-5235)
- Repo says: 'Extra heads on the target guess several future tokens, checked as a tree.' 'Where tree verification comes from. Trees tuned on FP16 GPUs.' READMEs name it without id ('follows the paper mechanics', 'Medusa-style tree').
- Numbers the repo attributes to it (unverified): docs/paper_talk_notes.md: 'tau=2.5 (paper's number for these heads)'; docs/history/CLAUDE_2026-08-16.md: 'official 63-path set from the Medusa paper'
- How the repo got this: no statement. Oct 28 draft ref 3: '[CITE: verify id]'.

## Cited in

- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- docs/history/CLAUDE_2026-08-16.md
- docs/paper_talk_notes.md
- research/dflash_ddtree_opt_20261112/README.md
- research/outline_20261116/research_presentation_40min/README.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2401.10774 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2401.10774 (lab/fetch.py); nothing was read.
