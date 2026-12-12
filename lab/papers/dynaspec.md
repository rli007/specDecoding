---
key: dynaspec
title: DynaSpec: Context-aware Dynamic Speculative Sampling for Large-Vocabulary Language Models
authors: Jinbin Zhang, Nasib Ullah, Erik Schultheis et al.
year: 2025
id: arXiv:2510.13847
url: https://arxiv.org/abs/2510.13847
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters
one_line: Replaces a fixed draft vocabulary shortlist with a context-dependent one while the target still verifies over the full vocabulary.
---

## What it does

DynaSpec uses lightweight meta-classifiers to route each context to a small set of coarse token clusters, and the union of the selected clusters forms the drafter's shortlist. The target model still verifies over the full vocabulary, so the method stays exact. Routing is overlapped with draft computation on parallel streams to cut overhead.

## Setup

Not recorded.

## Numbers

- 98.4% vs 93.6%: share of full-vocabulary mean accepted length recovered for Llama-3-8B, DynaSpec vs fixed-shortlist baselines (abstract) (abstract claim)
- 2.23x vs 1.91x: throughput gain, DynaSpec vs static approaches, on the dataset with rare tokens (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: DynaSpec [outside assigned sources]; DynaSpec
- As recorded (venue, year): not recorded
- Repo says: 'Selects a context-dependent draft vocabulary shortlist, with the target still checking the full vocabulary.'
- How the repo got this: part6: 'The linked primary pages were checked'.
- How the repo got this: File-level: 'The linked primary pages were checked' (Part 6).

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
- research/specmquant_20260929/research_notes.md
- research/specmquant_20260929/research_notes.md (outside assigned sources)
- research2/specmquant_20260929/briefing/briefing.html
- research2/specmquant_20260929/briefing/briefing.md
- research2/specmquant_20260929/briefing/part6_related_work.html
- research2/specmquant_20260929/briefing/part6_related_work.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2510.13847 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2510.13847 (lab/fetch.py); nothing was read.
