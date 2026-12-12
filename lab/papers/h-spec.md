---
key: h-spec
title: H-Spec: Parallel Speculative Decoding Without a Drafter-Side KV Cache
authors: Weifan Jiang, Krishna Teja Chitty-Venkata, Megan Flynn et al.
year: 2026
id: arXiv:2609.24197
url: https://arxiv.org/abs/2609.24197
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters
one_line: Proposes a parallel block drafter for speculative decoding that reuses target KVs and avoids a separate drafter-side KV cache.
---

## What it does

H-Spec is a hybrid Mamba-attention parallel drafter. Its attention modules reuse target KVs in place, and its Mamba modules are initialized from projected last-token target hidden states, so no drafter-side KV cache is needed. The abstract reports gains over the best baseline across three target models and higher throughput under concurrent serving.

## Setup

Not recorded.

## Numbers

- 5.0--13.3%: improvement in mean accepted length over the best baseline (abstract) (abstract claim)
- 5.3--12.6%: improvement in batch-size-1 inter-token latency speedup over the best baseline (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: H-Spec [outside assigned sources]; H-Spec
- As recorded (venue, year): not recorded
- Repo says: 'A parallel drafter reuses target context without a separate drafter KV cache.' Memory: 'target KV reuse + Mamba'.
- Repo says: 'A parallel drafter can avoid a private draft KV cache using target context' (follow-up). 'no drafter-side KV cache (target KV reuse + Mamba)' (memory).
- Numbers the repo attributes to it (unverified): '+5-13% tau' (memory note)
- Numbers the repo attributes to it (unverified): '+5-13% tau' (memory).
- How the repo got this: part6: 'The linked primary pages were checked'. Memory: 'Web survey 2026-10-08'.
- How the repo got this: File-level: 'The searches did not identify an exact match' (follow-up); 'The linked primary pages were checked' (Part 6); 'Web survey 2026-10-08'. No full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-frontier-survey-2026-10-08.md
- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_novelty_brief_2026-09-23.md
- docs/sd_quant_hardware_novelty_followup_2026-09-23.md
- research2/specmquant_20260929/briefing/briefing.html
- research2/specmquant_20260929/briefing/briefing.md
- research2/specmquant_20260929/briefing/part6_related_work.html
- research2/specmquant_20260929/briefing/part6_related_work.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2609.24197 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2609.24197 (lab/fetch.py); nothing was read.
