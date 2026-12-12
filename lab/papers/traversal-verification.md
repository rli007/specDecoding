---
key: traversal-verification
title: Traversal Verification for Speculative Tree Decoding
authors: Yepeng Weng, Qiao Hu, Xujie Chen et al.
year: 2025
id: arXiv:2505.12398
url: https://arxiv.org/abs/2505.12398
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: acceptance, rows
one_line: It proposes a leaf-to-root verification rule for speculative token trees that keeps valid draft subsequences and is proven lossless.
---

## What it does

Traversal Verification replaces top-down, layer-by-layer verification of a speculative token tree with leaf-to-root traversal, so that valid subsequences are not discarded when a parent node is rejected. The authors prove the output distribution matches the target model, so it is lossless. They report improved acceptance length and throughput across models and tasks.

## Setup

Not recorded.

## Numbers

- none recorded (open the full text before quoting a number)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is the Traversal Verification paper. The record's claims are not in the abstract: UniVer and DDTE are not mentioned, and the abstract gives no '2-8%' figure, no sampling-only limit and no 'no gain for greedy' result. The abstract instead claims the method 'consistently improves acceptance length and throughput over existing methods' without limiting this to sampling. The record's characterization therefore conflicts with the abstract's unqualified claim and needs checking against the full text.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Traversal Verification [memory note only]; Traversal Verification
- As recorded (venue, year): not recorded
- Repo says: Grouped with UniVer and DDTE: better tree verification rules 'give only 2-8% and only under sampling; no gain for greedy'.
- Repo says: 'Better tree verification rules (Traversal Verification 2505.12398, UniVer, DDTE 2602.16994) give only 2-8% and only under sampling; no gain for greedy.'
- Numbers the repo attributes to it (unverified): 2-8% (group statement)
- Numbers the repo attributes to it (unverified): '2-8%' (shared statement for the three rules).
- How the repo got this: 'Web search on 2026-10-04'
- How the repo got this: 'Web search on 2026-10-04'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-prior-art-free-rows-2026-10-04.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2505.12398 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2505.12398 (lab/fetch.py); nothing was read.
