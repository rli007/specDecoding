---
key: eagle-pangu
title: EAGLE-Pangu: Accelerator-Safe Tree Speculative Decoding on Ascend NPUs
authors: Chang Han, Yijie Hu, Jingling Liu
year: 2026
id: arXiv:2603.08088
url: https://arxiv.org/abs/2603.08088
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware, rows
one_line: EAGLE-Pangu ports tree-based EAGLE-3-style speculative decoding to Ascend NPUs with safer tree tensorization and cache handling.
---

## What it does

EAGLE-Pangu ports EAGLE-3-style tree speculative decoding to a Pangu teacher backend on Ascend NPUs. It contributes a branch/commit cache manager, accelerator-safe tree tensorization, and a fused-kernel-compatible verification path with an eager fallback. It is evaluated on 240 turns from MT-Bench and HumanEval-style prompts.

## Setup

Not recorded.

## Numbers

- 1.27x average, up to 2.46x at p99: end-to-end decoding throughput over teacher-only greedy decoding, fused-kernel path (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is the EAGLE-Pangu paper. The record's technical details (static masks, in-range gathers) do not appear in the abstract, which describes removing undefined negative indices by construction. The abstract also reports an ablation across tree budgets, so the record's claim that the work does not price verification against tree size cannot be checked against the abstract.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: EAGLE-Pangu
- As recorded (venue, year): arXiv, 2026
- Repo says: Ports tree verification to Ascend NPUs with static masks and in-range gathers; does not price verification against tree size or precision.
- How the repo got this: Oct 28 draft ref 35: '[CITE: verify title]'.

## Cited in

- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2603.08088 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2603.08088 (lab/fetch.py); nothing was read.
