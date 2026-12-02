---
key: graft
title: Draft Less, Retrieve More: Hybrid Tree Construction for Speculative Decoding
authors: Yuhao Shen, Tianyu Liu, Xinyi Hu et al.
year: 2026
id: arXiv:2605.20104
url: https://arxiv.org/abs/2605.20104
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: rows, drafters
one_line: Graft prunes unreliable draft branches and grafts retrieved tokens into the freed slots of a fixed verification budget.
---


## What it does

The abstract says Graft prunes low-confidence draft branches and then fills the released slots with retrieved tokens, under a prune-then-graft mechanism. It calls the method training-free and lossless. The method keeps the verification budget of the dense tree.

## Setup

Not recorded.

## Numbers

- up to 5.41x: speedup on short-context benchmarks (abs page abstract) (abstract claim)
- up to 21.8%: average speedup improvement over EAGLE-3 on the large-scale Qwen3-235B (abs page abstract) (abstract claim)
- 3.22x: average decoding speedup on LLaMA3.1-8B, long-context (HTML v1 abstract only, not on abs page) (abstract claim)
- 16.6%: outperforms EAGLE3-64K on Qwen3-14B, long-context (HTML v1 abstract only, not on abs page) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Identity matches: the method is named Graft and couples pruning with retrieval. Two record details are not supported. (1) The record says the retrieved candidates 'need no drafter pass'. The HTML text I read says retrieval is much cheaper than a drafter pass, not that it needs none (per the extractor summary of Sec 4.2 and Sec 3.2). The paper also says 'Although our implementation uses EAGLE-3 ... as the base tree drafter'. (2) The 60-node budget is in the paper: per the model-extracted summary of the HTML's Sec 3.2, 'In our implementation with a 60-node verification budget, these stages keep 8, 24, and 40 draft nodes.' It is not in the abstract. The abs-page abstract also omits the long-context sentence that the HTML v1 abstract contains.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Graft [outside assigned sources]; Graft (retrieval)
- As recorded (venue, year): not recorded
- Repo says: batch1 note: 'specifically combines pruning and retrieval'. Memory: fills 'a fixed 60-node verify budget with retrieved candidates that need no drafter pass'. Oct 28 draft and diagnosis only name it ('PEARL, SSD, Mirror-SD, PARD, Graft own the territory').
- Repo says: With Token Recycling: 'fill a fixed 60-node verify budget with retrieved candidates that need no drafter pass (<2 MB table)' (memory). 'specifically combines pruning and retrieval' (batch1).
- Numbers the repo attributes to it (unverified): '5.9% average improvement over EAGLE-3 on Llama-3.1-8B in its short-context setup' (batch1 note); '+5.9% speed, +0.09 accepted tokens' (memory); '+6%' (roofline summary)
- Numbers the repo attributes to it (unverified): '+5.9% speed, +0.09 accepted tokens on Llama-3.1-8B' (memory 10-04); '5.9% average improvement over EAGLE-3 on Llama-3.1-8B in its short-context setup' (batch1); '+6% over EAGLE-3 on Llama-3.1-8B | Reported' (roofline_progress_summary).
- How the repo got this: Memory: 'Web search on 2026-10-04'. No full-read statement.
- How the repo got this: 'Web search on 2026-10-04'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-frontier-survey-2026-10-08.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-prior-art-free-rows-2026-10-04.md
- deliverables/dse_framing_20261027/diagnosis_2026-10-28.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/roofline_progress_summary.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2605.20104 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
