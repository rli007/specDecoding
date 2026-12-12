---
key: leviathan-sd
title: Fast Inference from Transformers via Speculative Decoding
authors: Yaniv Leviathan, Matan Kalman, Yossi Matias
year: 2022
id: arXiv:2211.17192
url: https://arxiv.org/abs/2211.17192
identity: verified 2026-12-11
depth: listed
checked: 2026-11-30
bears_on: background
one_line: Unverified; the repo says: 'Small model drafts tokens, big model checks them in one pass. Output unchanged.' 'Defines lossless SD. Its speedup math assumes verify is about as cheap as one decode step.'
---

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Leviathan et al. [6]; Leviathan et al., speculative decoding
- As recorded (venue, year): ICML 2023 (references.bib: PMLR vol. 202, pp. 19274-19286); 2023
- Repo says: 'Small model drafts tokens, big model checks them in one pass. Output unchanged.' 'Defines lossless SD. Its speedup math assumes verify is about as cheap as one decode step.'
- Repo says: 'Exact speculative sampling using a cheaper proposal distribution and parallel verification'; 'The correction rule preserves the chosen target distribution, not an unquantized model after its verifier changes.'
- Numbers the repo attributes to it (unverified): none attributed to the paper; index section header says SD 'gets 2-6x on GPUs'
- How the repo got this: no statement
- How the repo got this: no per-paper statement

## Cited in

- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- deliverables/dse_framing_20261027/research_question_and_introduction.md
- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_research_notebook_2026-09-23.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2211.17192 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2211.17192 (lab/fetch.py); nothing was read.
