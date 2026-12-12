---
key: quantspec
title: QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache
authors: Rishabh Tiwari, Haocheng Xi, Aditya Tomar et al.
year: 2025
id: arXiv:2502.10424
url: https://arxiv.org/abs/2502.10424
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: quantization, verification
one_line: QuantSpec is a self-speculative decoder whose draft model uses a 4-bit hierarchical quantized KV cache and 4-bit weights to speed up long-context inference.
---

## What it does

QuantSpec is a self-speculative decoding framework in which the draft shares the target's architecture and uses a hierarchical 4-bit quantized KV cache and 4-bit quantized weights. The abstract states it keeps acceptance rates above 90% and gives consistent end-to-end speedups for long-context inference. It also reports lower memory requirements than other self-speculative methods that use sparse KV caches.

## Setup

Not recorded.

## Numbers

- >90%: acceptance rates maintained (abstract) (abstract claim)
- ~2.5x: end-to-end speedup, up to (abstract) (abstract claim)
- ~1.3x: reduction in memory requirements compared with sparse-KV self-speculative alternatives (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: QuantSpec [14]; QuantSpec
- As recorded (venue, year): 'ICML 2025' (index, readable draft) vs 'arXiv:2502.10424, 2025' (Oct 28 draft, ISCA intro); 2025
- Repo says: Nov 30 table: 'QuantSpec uses a hierarchical quantized cache for long-context self-speculation.' Notebook: 'Hierarchical low-bit KV and double full-precision buffers handle speculative rollback'.
- Repo says: 'Hierarchical low-bit KV and double full-precision buffers handle speculative rollback' (notebook). 'Self-speculation with quantized weights and a hierarchical quantized KV cache, directed at long-context inference' (Part 6). 'a residual buffer is not our invention'.
- Numbers the repo attributes to it (unverified): 'reports up to about 2.5x' (docs notebook)
- Numbers the repo attributes to it (unverified): 'reports up to about 2.5x' (notebook).
- How the repo got this: part6_related_work.md: 'The linked primary pages were checked'. Otherwise no statement.
- How the repo got this: no per-paper statement; file-level: 'The linked primary pages were checked' (Part 6).

## Cited in

- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- deliverables/dse_framing_20261027/research_question_and_introduction.md
- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_novelty_brief_2026-09-23.md
- docs/sd_quant_hardware_novelty_followup_2026-09-23.md
- docs/sd_quant_hardware_research_notebook_2026-09-23.md
- docs/sd_quant_hardware_research_statement_2026-09-23.md
- research/specmquant_20260929/research_notes.md
- research/specmquant_20260929/research_notes.md (outside assigned sources)
- research2/specmquant_20260929/briefing/briefing.html
- research2/specmquant_20260929/briefing/briefing.md
- research2/specmquant_20260929/briefing/part6_related_work.html
- research2/specmquant_20260929/briefing/part6_related_work.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2502.10424 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2502.10424 (lab/fetch.py); nothing was read.
