---
key: carryover-drafting
title: Carryover Drafting: Recycling Rejected States for Speculative Decoding
authors: Jahyun Koo, Sunghyeon Woo, Jaeeun Kil et al.
year: 2026
id: arXiv:2609.14717
url: https://arxiv.org/abs/2609.14717
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: drafters, rows
one_line: Carryover Drafting reuses rejected verifier hidden states as temporary context so a speculative drafter can improve its next draft.
---


## What it does

Carryover Drafting recycles hidden states from rejected drafted tokens as temporary KV context for a speculative drafter. A single learned embedding distinguishes these rejected states from committed context, and a parallel draft-verify-draft training scheme exposes the drafter to inference-aligned rejected states. The abstract reports gains over DFlash and a DSpark-derived drafter across two target models.

## Setup

Not recorded.

## Numbers

- 6.5-14.7%: improvement in average acceptance length over the corresponding baselines (abstract claim)
- 7.9-14.4%: end-to-end vLLM speedup over the corresponding baselines (abstract claim)
- 28.8%: speedup gain reaching on translation (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Carryover Drafting [outside assigned sources]; Carryover Drafting
- As recorded (venue, year): not recorded
- Repo says: 'trains a drafter to use rejected target hidden states as temporary, explicitly marked context'; 'The paper explicitly leaves extension to multiple rejected tree branches open.'
- Repo says: 'conditions the next drafter on rejected target hidden states in temporary draft context' (batch1). 'The paper explicitly leaves extension to multiple rejected tree branches open' (useful_compute_directions).
- Numbers the repo attributes to it (unverified): '6.5-14.7%' useful-length gains and '7.9-14.4%' throughput gains over its own baselines
- Numbers the repo attributes to it (unverified): 'reports 6.5-14.7% acceptance improvements and 7.9-14.4% end-to-end speedups over its own baselines' (batch1; same ranges in useful_compute_directions).
- How the repo got this: no statement

## Cited in

- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/useful_compute_directions.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2609.14717 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
