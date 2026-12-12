---
key: spectra-tombesi
title: SPECTRA: Adaptive Execution of Speculative Decoding on a Runtime-Reconfigurable Tiled Architecture
authors: Gabriele Tombesi, William Baisi, Je Yang et al.
year: 2026
id: arXiv:2609.24847
url: https://arxiv.org/abs/2609.24847
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware
one_line: Proposes SPECTRA, a tiled architecture that reconfigures between systolic and vector modes to run speculative decoding efficiently on an FPGA prototype.
---

## What it does

SPECTRA is a runtime-reconfigurable tiled architecture for speculative decoding. Each tile switches between systolic execution for GEMMs and vector-lane execution for GEMVs, and the system adapts tile count, kernel partitioning and communication pattern per kernel. The authors evaluate it on a 20-tile FPGA prototype across Pythia, SmolLM2 and GPT-2 families.

## Setup

Not recorded.

## Numbers

- 2.09x: speedup from tile-level reconfiguration over fixed designs (abstract) (abstract claim)
- 1.25x: further gain from system-level adaptability over fixed designs (abstract) (abstract claim)
- 20-tile: FPGA prototype used for evaluation (abstract; a configuration, not a result) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: SPECTRA (Tombesi et al.) [18]; SPECTRA
- As recorded (venue, year): ICCAD 2026 (docs notebook: 'September 21, accepted ICCAD 2026'); 'September 21, accepted ICCAD 2026' (notebook)
- Repo says: 'Tiles switch between array and vector modes as SD changes phase.' 'Closest idea to ours. Small models on an FPGA, doesn't look at low-bit weights.' Oct 28 draft: 'reserves the lanes for M=1 and does not model quantization or fill cost'. Review: 'a 20-tile FPGA prototype'.
- Repo says: 'Per-kernel vector/systolic reconfiguration and tile allocation' (notebook). 'Per-kernel systolic/vector execution modes and runtime adaptation of tile count, partitioning and communication. This is the closest prior art to shape-aware execution' (Part 6).
- Numbers the repo attributes to it (unverified): 'reports up to 2.09x plus further 1.25x gains' (docs notebook); 20-tile FPGA prototype (review)
- Numbers the repo attributes to it (unverified): 'reports up to 2.09x plus further 1.25x gains' (notebook).
- How the repo got this: Review: 'keep ICCAD 2026 (confirmed)'; 'SPECTRA reportedly models the weight load as an amortized charge; verify its text before writing "does not model fill cost"'. part6: 'The linked primary pages were checked'.
- How the repo got this: no per-paper statement; file-level: 'The linked primary pages were checked' (Part 6).

## Cited in

- deliverables/dse_framing_20261027/diagnosis_2026-10-28.md
- deliverables/dse_framing_20261027/formal_intro_latex/main.tex
- deliverables/dse_framing_20261027/formal_intro_latex/references.bib
- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md
- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- deliverables/dse_framing_20261027/research_question_and_introduction.md
- deliverables/dse_framing_20261027/study_scope.md
- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_novelty_brief_2026-09-23.md
- docs/sd_quant_hardware_novelty_followup_2026-09-23.md
- docs/sd_quant_hardware_research_notebook_2026-09-23.md
- docs/sd_quant_hardware_research_statement_2026-09-23.md
- research/specmquant_20260929/research_notes.md
- research/specmquant_20260929/research_notes.md (outside assigned sources)
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/briefing.html
- research2/specmquant_20260929/briefing/briefing.md
- research2/specmquant_20260929/briefing/part6_related_work.html
- research2/specmquant_20260929/briefing/part6_related_work.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2609.24847 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; the full text could not be read (The page was cut off at about 39,956 of 77,019 characters, in the middle of Section 4.1 (Experimental Setup), at "proFP". I read the following headings verbatim, in order: Abstract; 1 Introduction; 2 Background (Prefill and Decode; Speculative Decoding; Roofline Analysis and Architectural Challenges); 3 The SPECTRA Architecture; 3.1 Accelerator Tile; 3.1.1 Reconfigurable Compute Engine; 3.1.2 Fused Post-Processing Unit; 3.2 System-Level Reconfigurability; 3.2.1 Communication Primitives; 3.2.2 Intra-Kernel Parallelism; 3.2.3 Inter-Kernel Pipelining; 4 Evaluation; 4.1 Experimental Setup (first paragraph only). Sections 4.2, 4.2.1, 4.2.2, 4.3, 4.4, 5, 6 appear in the page's table of contents, but their text was not read verbatim. Everything I report from 4.1 onward (including the experiments, all of Table 1-3, Figures 6-7, and the limitations) comes from a model-extracted summary that the fetch tool supplied, not from the page text. That summary wrongly says the page opens mid-4.1; it opens with the abstract. Because the experiments were not read verbatim, read is set to false. The method (Section 3) was read verbatim.)
- 2026-12-11: arXiv returned this title for 2609.24847 (lab/fetch.py); nothing was read.
