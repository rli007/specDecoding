---
key: voyager
title: Voyager: An End-to-End Framework for Design-Space Exploration and Generation of DNN Accelerators
authors: Kartik Prabhu, Jeffrey Yu, Xinyuan Allen Pan et al.
year: 2025
id: arXiv:2509.15205
url: https://arxiv.org/abs/2509.15205
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware, tooling
one_line: Voyager is an HLS-based framework that explores and generates DNN accelerator designs and includes a PyTorch-based compiler.
---

## What it does

The abstract presents Voyager, a high-level-synthesis-based framework for design-space exploration and generation of DNN accelerators. It offers configurable PEs, buffers and memory bandwidth, and supports many datatypes and quantization schemes, with a PyTorch-based compiler. The authors evaluate it on vision and language models against prior generators and hand-optimized designs.

## Setup

Not recorded.

## Numbers

- up to 99.8%: utilization across models and scales (generated designs, abstract) (abstract claim)
- up to 61% lower latency: compared with prior generators (abstract) (abstract claim)
- 56% lower area: compared with prior generators (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Identity matches, but the abstract does not support parts of the record: it describes an HLS-based framework with a PyTorch-based compiler (quantization, fusion, tiling). It does not mention a cost model, array plus vector-unit accelerators, or a Sec. 5.5 description. Those details may be in the body, which I did not read. The record's claim that Sphinx is built with it cannot be checked from this page.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Voyager [10]; Voyager (compiler and paper)
- As recorded (venue, year): arXiv, 2025. Authors 'K. Prabhu, J. Yu, X. A. Pan, Z. Xie, A. Aleshire, Z. Chen, A. A. Ratnani, P. Raina' (index, readable draft, references.bib) vs 'J. Yu et al.' (Oct 28 draft ref 9); not recorded
- Repo says: 'Generates array + vector-unit accelerators, with a PyTorch compiler and cost model.' 'Sphinx is built with it. Its cost model gives our numbers.' Oct 28 draft: 'describes one cycle per array row with double-buffered PE weights [9, Sec. 5.5]'. Alignment review: the paper 'places energy estimation within the simulation/synthesis flow'.
- Repo says: 'Sphinx is Voyager-generated.' Compiler commits recorded: pinned snapshot 67a0e907 (2026-09-08), upstream main db08440 (2026-10-11), RTL-calibration commits da69927 and 34ceff2.
- Numbers the repo attributes to it (unverified): none from the paper
- How the repo got this: Oct 28 draft: '[CITE: verify all three against the primary texts]' and '[NOTE: Sec. 3.1 describes triple-buffered PE weight registers while Sec. 5.5 describes double-buffering ...]'. Review: 'Before submission, verify by primary text what ... [9] ... actually state'. No full-read statement.
- How the repo got this: Paper: no statement. Compiler source: 'Written 2026-07-28 after a full read of the repo ... and the Voyager compiler source'; 'Verified from source on 2026-10-28'.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/voyager-rtl-calibration-upstream-2026-10-28.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/weight-ingest-bound-verification-2026-09-23.md
- deliverables/dse_framing_20261027/dse_intro_alignment_review_2026-11-03.md
- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- docs/history/CLAUDE_2026-08-16.md
- docs/voyager_run_provenance.md
- research/outline_20261116/research_presentation_40min/CLAUDE.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2509.15205 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2509.15205 (lab/fetch.py); nothing was read.
