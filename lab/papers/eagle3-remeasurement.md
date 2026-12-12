---
key: eagle3-remeasurement
title: LK Losses: Direct Acceptance Rate Optimization for Speculative Decoding
authors: Alexander Samarin, Sergei Krutikov, Anton Shevtsov et al.
year: 2026
id: arXiv:2602.23881
url: https://arxiv.org/abs/2602.23881
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters
one_line: Proposes training losses that optimize draft models directly for acceptance rate instead of KL divergence.
---

## What it does

The paper proposes LK losses, training objectives that directly target speculative-decoding acceptance rate instead of the KL divergence used in standard draft training. It reports experiments across four draft architectures and six target models from 8B to 685B parameters, on general, coding and math domains. The authors say the losses add no computational overhead and can be plugged into existing speculator training frameworks.

## Setup

Not recorded.

## Numbers

- up to 8-10%: gain in average acceptance length over standard KL-based training (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is the arXiv record for 2602.23881, but it is primarily a paper proposing LK losses (training objectives that target acceptance rate), not a re-measurement of EAGLE-3. Its abstract does not mention EAGLE-3 or public checkpoints. The record's quoted phrase is not in the abstract. In the HTML full text (https://arxiv.org/html/2602.23881v2, the paper's own full-text link), the opening portion does not report a re-measurement. A model-extracted summary of the remaining text (which I did not read verbatim) says Appendix F, Table 4 compares against public HuggingFace EAGLE-3 checkpoints. So a public-checkpoint comparison appears to exist, but only in the appendix and as a secondary part of a training-objective paper.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: EAGLE-3 independent re-measurement (arXiv 2602.23881)
- As recorded (venue, year): not recorded
- Repo says: 'Independent EAGLE-3 re-measurements on public checkpoints ... consistent with ours.'
- Numbers the repo attributes to it (unverified): '3.1-3.5 accepted tokens on MT-Bench' (review)
- How the repo got this: no statement

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2602.23881 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2602.23881 (lab/fetch.py); nothing was read.
