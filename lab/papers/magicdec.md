---
key: magicdec
title: MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding
authors: Ranajoy Sadhukhan, Jian Chen, Zhuoming Chen et al.
year: 2024
id: arXiv:2408.11049
url: https://arxiv.org/abs/2408.11049
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: background, drafters
one_line: Shows that speculative decoding with a sparse-KV draft model speeds up long-context, high-batch serving, and proposes a model to pick the drafting strategy.
---

## What it does

The abstract argues that speculative decoding can speed up high-throughput, long-context serving, contrary to the view that it helps only at small batch sizes. MagicDec uses a draft model with a sparse KV cache to address the KV bottleneck, which scales with sequence length and batch size. It also proposes a theoretical model for choosing the optimal drafting strategy.

## Setup

Not recorded.

## Numbers

- 2.51x: speedup for Llama3.1-8B at batch sizes 32 to 256, moderate to long sequences (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: MagicDec
- As recorded (venue, year): arXiv, 2024 (ISCA intro: '2024; revised 2025') (R. Sadhukhan et al.); not recorded
- Repo says: ISCA intro: 'shows that speculation can remain effective at large batches when long-context KV traffic becomes the limiting factor'. Oct 28 draft: MagicDec and SmartSpec 'trade batch against speculation length in serving'.
- Repo says: 'relevant for this draft-context idea at longer contexts; its high-batch gains are not the batch-one result sought here' (batch1). Batch-vs-speculation prior art (memory).
- How the repo got this: no statement
- How the repo got this: 'Web search on 2026-10-04'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-prior-art-free-rows-2026-10-04.md
- deliverables/dse_framing_20261027/diagnosis_2026-10-28.md
- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/roofline_progress_summary.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2408.11049 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2408.11049 (lab/fetch.py); nothing was read.
