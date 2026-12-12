---
key: ddte
title: Dynamic Delayed Tree Expansion For Improved Multi-Path Speculative Decoding
authors: Rahul Thomas, Teo Kitanovski, Micah Goldblum et al.
year: 2026
id: arXiv:2602.16994
url: https://arxiv.org/abs/2602.16994
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: acceptance, rows
one_line: This paper proposes delayed tree expansion and a neural selector to improve verification in multi-path speculative decoding.
---

## What it does

The paper evaluates multi-path speculative decoding verification strategies and finds Traversal Verification performs best across settings. It proposes delayed tree expansion, which drafts a single path and delays the i.i.d. branching point while preserving the target distribution. It also adds a dynamic neural selector that lets optimal-transport methods such as SpecInfer outperform Traversal Verification.

## Setup

Not recorded.

## Numbers

- 5%: higher average throughput of the neural-selector-enabled OT-based method over Traversal Verification, across models, datasets and sampling settings (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The paper is the one with the DDTE acronym in its title, but the record's description does not match the abstract. The abstract presents delayed tree expansion (a partial single path drafted before branching) plus a dynamic neural selector for OT-based verification. It does not mention UniVer, a 2-8% gain, or a gain only under sampling. The headline result is Traversal Verification dominating, and a SpecInfer-based selector beating it by about 5% average throughput.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: DDTE [memory note only]; DDTE
- As recorded (venue, year): not recorded
- Repo says: Named with Traversal Verification and UniVer as a tree verification rule giving 2-8% only under sampling.
- Repo says: Listed with Traversal Verification and UniVer: 'give only 2-8% and only under sampling; no gain for greedy.'
- Numbers the repo attributes to it (unverified): 2-8% (group statement)
- Numbers the repo attributes to it (unverified): '2-8%' (shared).
- How the repo got this: 'Web search on 2026-10-04'
- How the repo got this: 'Web search on 2026-10-04'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-prior-art-free-rows-2026-10-04.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2602.16994 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2602.16994 (lab/fetch.py); nothing was read.
