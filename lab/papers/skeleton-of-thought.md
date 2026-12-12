---
key: skeleton-of-thought
title: Skeleton-of-Thought: Prompting LLMs for Efficient Parallel Generation
authors: Xuefei Ning, Zinan Lin, Zixuan Zhou et al.
year: 2023
id: arXiv:2307.15337
url: https://arxiv.org/abs/2307.15337
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: background, rows
one_line: Skeleton-of-Thought decreases LLM generation latency by drafting an answer skeleton and then filling its points in parallel.
---

## What it does

Skeleton-of-Thought first prompts an LLM to generate the skeleton of an answer, then completes each skeleton point in parallel through API calls or batched decoding. The authors report speed-ups across 12 LLMs and possible answer-quality gains on several question categories. The page's comments say the paper appeared at ICLR 2024.

## Setup

Not recorded.

## Numbers

- 12: number of LLMs across which the abstract reports speed-ups (no speed-up factor stated in the abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Skeleton-of-Thought (SoT) [outside assigned sources]; Skeleton-of-Thought (SoT)
- As recorded (venue, year): not recorded
- Repo says: 'parallelizes answer sections, but creates multiple decoding streams and changes answer construction'.
- Repo says: 'parallelizes answer sections, but creates multiple decoding streams and changes answer construction. It does not satisfy the strict one-stream objective' (batch1). Named as a source of parallel streams for the multi-stream idea (memory).
- How the repo got this: no statement
- How the repo got this: 'Web search on 2026-10-04'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-prior-art-free-rows-2026-10-04.md
- deliverables/research_map_20261027/report_index.json (mirror)
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/roofline_progress_summary.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2307.15337 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2307.15337 (lab/fetch.py); nothing was read.
