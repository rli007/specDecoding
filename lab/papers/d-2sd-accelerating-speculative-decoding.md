---
key: d-2sd-accelerating-speculative-decoding
title: D^2SD: Accelerating Speculative Decoding with Dual Diffusion Draft Models
authors: Liyuan Zhang, Jiarui Zhang, Jinwei Yao et al.
year: 2026
id: arXiv:2606.04446
url: https://arxiv.org/abs/2606.04446
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: rows
one_line: Adds a second diffusion drafter that re-drafts from the most likely rejection points of a first draft and verifies the resulting prefix tree in one pass.
---

## What it does

D2SD organizes diffusion-drafter candidates into a confidence-guided prefix tree. The first drafter's per-position confidences identify the likely rejection boundary and select top-K prefixes, and a second variable-prefix drafter re-anchors at each selected prefix to propose alternative continuations in one batched pass. The shared-prefix candidates are verified jointly using cascade attention.

## Setup

Not recorded.

## Numbers

- none recorded (open the full text before quoting a number)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2606.04446 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2606.04446 (lab/fetch.py); nothing was read.
