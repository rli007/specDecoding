---
key: llmcompass
title: A Hardware Evaluation Framework for Large Language Model Inference
authors: Hengrui Zhang, August Ning, Rohan Prabhakar et al.
year: 2023
id: arXiv:2312.03134
url: https://arxiv.org/abs/2312.03134
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware, tooling
one_line: Presents LLMCompass, a fast and accurate framework for evaluating hardware designs on LLM inference workloads.
---

## What it does

The abstract introduces LLMCompass, a hardware evaluation framework for LLM inference workloads, with a mapper that searches for performance-optimal mappings and an area-based cost model. It reports estimated latency compared against real hardware. It then uses the framework to explore cost-effective hardware designs.

## Setup

Not recorded.

## Numbers

- 4.1%: average error rate for LLM inference, estimated latency vs real hardware (abstract) (abstract claim)
- 10.4%: average error rate across various operators with various input sizes (abstract) (abstract claim)
- 16 minutes: time to simulate a 4-NVIDIA A100 node running GPT-3 175B inference, including 26,400 mapper search rounds (abstract) (abstract claim)
- 3.41x: maximum performance/cost improvement over an NVIDIA A100 for the explored designs (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: LLMCompass [21]
- As recorded (venue, year): ISCA 2024 (H. Zhang, A. Ning, R. B. Prabhakar, D. Wentzlaff)
- Repo says: 'Tile-by-tile LLM latency simulator, ~4% end-to-end error on real hardware.' 'We didn't see SD or weights below 16 bits in it.' Oct 28 draft: models 'a systolic array through SCALE-Sim, but neither speculation nor sub-FP16 weights'.
- Numbers the repo attributes to it (unverified): '~4% end-to-end error on real hardware' (index)
- How the repo got this: no statement (wording is 'We didn't see ...')

## Cited in

- deliverables/dse_framing_20261027/diagnosis_2026-10-28.md
- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2312.03134 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2312.03134 (lab/fetch.py); nothing was read.
