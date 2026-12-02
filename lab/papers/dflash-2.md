---
key: dflash-2
title: DFlash 2: Keep drafting parallel
authors: Inco AI (company blog; no individual authors shown; the BibTeX citation on the page also lists Inco AI)
year: 2026
id: none recorded (no arXiv id; https://inco.ai/blog/dflash2/ (useful_compute_directions); https://inco.ai/blog/dflash2/ (blog; no arXiv i…)
url: https://inco.ai/blog/dflash2/
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: drafters, rows
one_line: The blog post describes DFlash 2, a parallel speculative-decoding drafter that selects a coherent path through each position's top-16 candidates and adds a local convolution.
---


## What it does

The post presents DFlash 2 as the successor to DFlash. It keeps the top 16 candidates at each position, scores every adjacent candidate pair in parallel, and walks the scores to select one coherent draft path. A two-tap dynamic convolution is added to reduce late-position decay, and the post reports acceptance and throughput results for the Qwen3.8-27B and Muse Glimmer drafters.

## Setup

Not recorded.

## Numbers

- over 20% more output from every verification pass, for around 1% added cycle latency: gain over DFlash, opening summary (the post gives 16-25% across benchmarks) (abstract claim)
- 2.7-3.4x: throughput vs autoregressive decoding at batch size 1, SGLang, Qwen3.8-27B drafter (opening summary) (abstract claim)
- 5.70 vs 4.44 mean acceptance length: DFlash 2 vs official DFlash drafter, Muse Glimmer, Table 5 (not in opening summary) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: DFlash 2
- As recorded (venue, year): 'Inco AI, 2026-08-18' (memory note); 'Inco AI, 2026-08-18' (memory)
- Repo says: useful_compute_directions: 'keeps 16 candidates per position and scores adjacent candidate pairs in parallel using context-gated embeddings'. Memory: 'top-16 candidates/position + low-rank pair selector + 2-tap dynamic conv'; 'No 8B ckpt'.
- Repo says: 'top-16 candidates/position + low-rank pair selector + 2-tap dynamic conv' (memory). 'keeps 16 candidates per position and scores adjacent candidate pairs in parallel using context-gated embeddings. Only a walk through the resulting scores is sequential' (useful_compute_directions).
- Numbers the repo attributes to it (unverified): Memory: 'tau 5.46 GSM8K / 4.10 MT-Bench on Qwen3.8-27B, 3.43x'
- Numbers the repo attributes to it (unverified): 'tau 5.46 GSM8K / 4.10 MT-Bench on Qwen3.8-27B, 3.43x. No 8B ckpt.' (memory).
- How the repo got this: CLAIMS section D: found by web search, 'verify each before citing'. Memory: 'Web survey 2026-10-08'. Source is a blog post.
- How the repo got this: 'Web survey 2026-10-08'; blog link only. No full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/eagle-dflash-model-pairs-2026-11-28.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-frontier-survey-2026-10-08.md
- CLAIMS.md
- research/make_rows_pay_20261130/README.md
- research2/specmquant_20260929/briefing/useful_compute_directions.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-11-30: abstract page opened; title and identifier confirmed
