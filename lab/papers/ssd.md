---
key: ssd
title: Speculative Speculative Decoding
authors: Tanishq Kumar, Tri Dao, Avner May
year: 2026
id: arXiv:2603.03251
url: https://arxiv.org/abs/2603.03251
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters, background
one_line: It parallelizes drafting with verification by predicting likely verification outcomes ahead of time.
---

## What it does

The abstract proposes speculative speculative decoding (SSD), which runs drafting in parallel with an ongoing verification. While verification is in progress, the draft model predicts likely verification outcomes and prepares speculations in advance. The named algorithm is Saguaro.

## Setup

Not recorded.

## Numbers

- 30%: average speedup of the implementation over optimized speculative decoding baselines (abstract claim)
- up to 5x: speedup over autoregressive decoding with open-source inference engines (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Speculative Speculative Decoding (SSD)
- As recorded (venue, year): ICLR 2026 (A. Kumar, T. Dao, J. May); ICLR 2026, 'Kumar/Dao/May' (memory)
- Repo says: CLAIMS: 'drafting during verification'. batch1 note: PEARL and SSD 'address waiting/dependencies'.
- Repo says: With PEARL: 'already draft during verification'; described as 'outcome-conditioned'.
- Numbers the repo attributes to it (unverified): memory note: outcome-conditioned overlap (SSD, Mirror-SD) 'up to ~+47%'
- Numbers the repo attributes to it (unverified): 'up to ~+47%' (shared with Mirror-SD, memory 09-23).
- How the repo got this: CLAIMS section D: found by web search, 'verify each before citing'. Memory: 'Web search on 2026-10-04'.
- How the repo got this: 'Web search on 2026-10-04'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-prior-art-free-rows-2026-10-04.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-quant-hw-directions-2026-09-23.md
- CLAIMS.md
- deliverables/dse_framing_20261027/diagnosis_2026-10-28.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/research_map_20261027/report_index.json (mirror)
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/roofline_progress_summary.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2603.03251 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2603.03251 (lab/fetch.py); nothing was read.
