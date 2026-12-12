---
key: openpangu-npu-sd
title: Accelerating OpenPangu Inference on NPU via Speculative Decoding
authors: Yuntao Dai, Jing Wu, Hang Gu et al.
year: 2026
id: arXiv:2603.03383
url: https://arxiv.org/abs/2603.03383
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware, rows, quantization
one_line: This paper ports a Medusa-style multi-head speculative decoder with static tree attention to an NPU running OpenPangu-7B.
---

## What it does

The abstract presents an end-to-end speculative inference scheme for OpenPangu-7B on NPU hardware. It adapts and enhances Medusa with a lightweight multi-head prediction architecture and a static Tree Attention verification mechanism. The authors also analyze memory-bandwidth limits on long sequences.

## Setup

Not recorded.

## Numbers

- 1.35x: end-to-end speedup on NPU for short-sequence generation (HTML abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: OpenPangu NPU speculative decoding; OpenPangu
- As recorded (venue, year): arXiv, 2026; not recorded
- Repo says: Oct 28 draft: 'EAGLE-Pangu and the OpenPangu work port tree verification to Ascend NPUs with static masks and in-range gathers but do not price verification against tree size or precision'.
- Repo says: Named as the 'NPU point' for the ingest-law direction (GPU analog is SpecMQuant).
- Numbers the repo attributes to it (unverified): 'NPU point OpenPangu arXiv 2603.03383 1.32-1.77x' (memory note)
- Numbers the repo attributes to it (unverified): '1.32-1.77x'.
- How the repo got this: no statement; memory note describes 'five web searches' / 'five literature agents'
- How the repo got this: 'five literature agents'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-quant-hw-directions-2026-09-23.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2603.03383 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2603.03383 (lab/fetch.py); nothing was read.
