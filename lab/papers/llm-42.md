---
key: llm-42
title: LLM-42: Enabling Determinism in LLM Inference with Verified Speculation
authors: Raja Gond, Aditya K Kamath, Ramachandran Ramjee et al.
year: 2026
id: arXiv:2601.17768
url: https://arxiv.org/abs/2601.17768
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: acceptance, background, quantization
one_line: It enforces deterministic LLM inference by verifying speculative tokens under a fixed-shape reduction schedule and rolling back inconsistent ones.
---

## What it does

The abstract describes LLM-42, a scheduling-based approach that decodes tokens on a non-deterministic fast path and enforces determinism with a lightweight verify-rollback loop. The verifier replays candidate tokens under a fixed-shape reduction schedule, commits consistent tokens, and rolls back the rest. The authors report that it mostly reuses existing kernels and adds overhead only in proportion to traffic that requires determinism.

## Setup

Not recorded.

## Numbers

- none recorded (open the full text before quoting a number)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: LLM-42 [outside assigned sources]; LLM-42
- As recorded (venue, year): not recorded
- Repo says: 'Uses shape-consistent verification and rollback to address floating-point nondeterminism under changing execution shapes.'
- Repo says: 'Shape-consistent verification and rollback address floating-point nondeterminism'; 'do not claim that numerical determinism itself is new'.
- How the repo got this: part6: 'The linked primary pages were checked'.
- How the repo got this: File-level: 'The searches did not identify an exact match'; 'The linked primary pages were checked'.

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_novelty_brief_2026-09-23.md
- docs/sd_quant_hardware_novelty_followup_2026-09-23.md
- research2/specmquant_20260929/briefing/briefing.html
- research2/specmquant_20260929/briefing/briefing.md
- research2/specmquant_20260929/briefing/part6_related_work.html
- research2/specmquant_20260929/briefing/part6_related_work.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2601.17768 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2601.17768 (lab/fetch.py); nothing was read.
