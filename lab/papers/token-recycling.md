---
key: token-recycling
title: Turning Trash into Treasure: Accelerating Inference of Large Language Models with Token Recycling
authors: Xianzhen Luo, Yixuan Wang, Qingfu Zhu et al.
year: 2024
id: arXiv:2408.08696
url: https://arxiv.org/abs/2408.08696
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: rows, drafters
one_line: It speeds up LLM decoding without training by recycling candidate tokens from earlier decoding steps in a draft-tree structure.
---

## What it does

Token Recycling is a training-free speculative decoding method. It keeps candidate tokens from the decoding process in an adjacency matrix, builds a BFS-style draft tree from them, and verifies the tree with tree attention. The abstract says it needs under 2 MB of extra storage.

## Setup

Not recorded.

## Numbers

- approximately 2x: speedup across all sizes of LLMs (the abstract does not name the metric) (abstract claim)
- <2MB: additional storage required (abstract claim)
- 30%: outperformance over existing train-free methods (metric not stated in the abstract) (abstract claim)
- 25%: outperformance over a widely recognized training method (metric not stated in the abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Token Recycling [outside assigned sources]; Token Recycling
- As recorded (venue, year): 'ACL 2025' (memory note); ACL 2025 (memory note of 2026-10-04)
- Repo says: 'reuses candidate transitions from earlier target work' (batch1 note).
- Repo says: 'reuses candidate transitions from earlier target work' (batch1); grouped with Graft as retrieved candidates that need no drafter pass.
- Numbers the repo attributes to it (unverified): none of its own
- How the repo got this: Memory: 'Web search on 2026-10-04'.
- How the repo got this: 'Web search on 2026-10-04'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-prior-art-free-rows-2026-10-04.md
- deliverables/research_map_20261027/report_index.json (mirror)
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/roofline_progress_summary.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2408.08696 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2408.08696 (lab/fetch.py); nothing was read.
