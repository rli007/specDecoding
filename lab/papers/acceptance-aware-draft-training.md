---
key: acceptance-aware-draft-training
title: Acceptance-Aware Draft Model Training for Speculative Decoding
authors: Tianhua Xia, Mugilan Ganesan, Yifei Feng et al.
year: 2026
id: arXiv:2609.24150
url: https://arxiv.org/abs/2609.24150
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters
one_line: Proposes draft-model training losses that directly optimize expected acceptance length, separately for greedy and sampling verification.
---

## What it does

Argues that cross-entropy and KL-divergence draft training do not directly optimize acceptance length, and that greedy and sampling verification differ. Proposes an EAL loss for greedy verification and a WTV loss for sampling, optionally combined with a GRPO stage using simulated acceptance length as reward. Reports consistent acceptance-length gains over KL-based training.

## Setup

Not recorded.

## Numbers

- none recorded (open the full text before quoting a number)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Acceptance-Aware Draft Model Training [outside assigned sources]; Acceptance-aware draft training
- As recorded (venue, year): 'September 21 preprint' (docs notebook); 'September 21 preprint' (notebook)
- Repo says: 'Direct acceptance-length objectives tailored to greedy versus sampling verification'; notebook: 'EAL/WTV losses directly optimize greedy/sampling acceptance'.
- Repo says: 'EAL/WTV losses directly optimize greedy/sampling acceptance with sequential dependencies'; 'Optimize acceptance rather than KL is already taken' (notebook). 'Direct acceptance-length objectives tailored to greedy versus sampling verification' (Part 6).
- How the repo got this: part6: 'The linked primary pages were checked'.
- How the repo got this: no per-paper statement; file-level: 'the literature search establishes close overlap, not a guarantee of novelty'; 'The linked primary pages were checked'.

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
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
- 2026-12-01: arXiv returned this title for 2609.24150 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2609.24150 (lab/fetch.py); nothing was read.
