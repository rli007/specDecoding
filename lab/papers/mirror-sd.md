---
key: mirror-sd
title: Mirror Speculative Decoding: Breaking the Serial Barrier in LLM Inference
authors: Nikhil Bhendawade, Kumari Nishu, Arnav Kundu et al.
year: 2025
id: arXiv:2510.13161
url: https://arxiv.org/abs/2510.13161
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters, background, hardware
one_line: Proposes Mirror-SD, which runs draft and target in parallel across GPU and NPU to speed up speculative decoding.
---

## What it does

Mirror-SD launches branch-complete rollouts from early-exit signals in parallel with the target's suffix, mapping computation across GPU and NPU accelerators. The draft speculates continuations for the target to verify while the target speculates correction paths for the draft. Speculative streaming lets the draft emit multiple tokens per step.

## Setup

Not recorded.

## Numbers

- 2.8x-5.8x: wall-time speedups across diverse tasks on SpecBench, server-scale models 14B to 66B (abstract) (abstract claim)
- 30%: average relative improvement over the strongest baseline, EAGLE3 (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Mirror-SD
- As recorded (venue, year): arXiv, 2025 (v2 Dec 2025) (N. Bhendawade et al.); memory note says 'Apple'; not recorded; 'Apple'
- Repo says: CLAIMS: 'drafting during verification'. Memory: 'draft on NPU while target on GPU, mid-depth early-exit top-8, branch-complete rollouts, lossless'.
- Repo says: 'draft on NPU while target on GPU, mid-depth early-exit top-8, branch-complete rollouts, lossless ... Analog of direction B' (draft-under-verify).
- Numbers the repo attributes to it (unverified): '+30% over EAGLE-3' (memory note)
- Numbers the repo attributes to it (unverified): '+30% over EAGLE-3' (memory 10-08); 'outcome-conditioned (Speculative Speculative Decoding ..., Mirror-SD ...) up to ~+47%' (memory 09-23).
- How the repo got this: CLAIMS section D: found by web search, 'verify each before citing'. Memory: 'Web survey 2026-10-08'.
- How the repo got this: 'Web survey 2026-10-08'; 'five literature agents' (09-23). No full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-frontier-survey-2026-10-08.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-quant-hw-directions-2026-09-23.md
- CLAIMS.md
- deliverables/dse_framing_20261027/diagnosis_2026-10-28.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2510.13161 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2510.13161 (lab/fetch.py); nothing was read.
