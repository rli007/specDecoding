---
key: pearl
title: PEARL: Parallel Speculative Decoding with Adaptive Draft Length
authors: Tianyu Liu, Yun Li, Qitan Lv et al.
year: 2024
id: arXiv:2408.11850
url: https://arxiv.org/abs/2408.11850
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters, background, hardware
one_line: The paper proposes PEARL, which overlaps the drafting and verification phases of speculative decoding to remove the target-draft waiting problem and adapt draft length.
---

## What it does

The abstract describes speculative decoding's mutual-waiting problem, where the target and draft models stall on each other. It proposes PEARL, which uses pre-verify during drafting and post-verify during verification to run the two phases in parallel with adaptive draft length.

## Setup

Not recorded.

## Numbers

- up to 4.43x: speedup over autoregressive decoding (abstract) (abstract claim)
- up to 1.50x: speedup over vanilla speculative decoding (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is the work our record describes, and the record's 'drafting during verification' matches the abstract's post-verify strategy. However, the abstract describes two strategies: pre-verify during the drafting phase and post-verify during the verification phase, so drafting overlaps verification in both directions. The record's note that PEARL is 'INTER-chip' is not stated on the abstract page, which describes a framework without hardware scope. Submitted 13 Aug 2024 (v1), revised 17 Feb 2025 (v3); page notes ICLR 2025.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: PEARL
- As recorded (venue, year): ICLR 2025 (Oct 28 draft; memory note); ICLR 2025 (memory)
- Repo says: CLAIMS: 'drafting during verification'. Oct 28 draft: PEARL, SSD and Mirror-SD 'overlap drafting with verification'. docs/paper_talk_notes.md (as characterised in the ISSCC 31.1 notes): 'parallel draft-and-verify, but INTER-chip'.
- Repo says: With SSD: 'already draft during verification' (memory). 'prior art PEARL [14]: parallel draft-and-verify, but INTER-chip' (talk notes, as cited by ISSCC 31.1). 'address waiting/dependencies' (batch1).
- Numbers the repo attributes to it (unverified): memory note: 'PEARL assume-accept ~+22%'
- Numbers the repo attributes to it (unverified): 'PEARL assume-accept ~+22%' (memory 09-23).
- How the repo got this: CLAIMS section D: 'found by web search on 2026-10-04, 10-08 and 11-12 ... verify each before citing'. Oct 28 draft: '[CITE: verify title]'. Memory: 'Web search on 2026-10-04'.
- How the repo got this: 'Web search on 2026-10-04'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-prior-art-free-rows-2026-10-04.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-quant-hw-directions-2026-09-23.md
- CLAIMS.md
- deliverables/dse_framing_20261027/diagnosis_2026-10-28.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/research_map_20261027/report_index.json (mirror)
- docs/paper_talk_notes.md
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/roofline_progress_summary.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2408.11850 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2408.11850 (lab/fetch.py); nothing was read.
