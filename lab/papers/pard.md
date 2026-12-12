---
key: pard
title: PARD: Accelerating LLM Inference with Low-Cost PARallel Draft Model Adaptation
authors: Zihao An, Huajun Bai, Ziqiong Liu et al.
year: 2025
id: arXiv:2504.18583
url: https://arxiv.org/abs/2504.18583
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: drafters
one_line: The paper proposes PARD, a target-independent parallel-token-prediction draft method that adapts small autoregressive draft models to predict several tokens per pass.
---

## What it does

The abstract proposes PARD, a speculative decoding method whose single draft model can be applied across a family of target models without per-target training. It predicts multiple future tokens in one draft forward pass and adds a conditional drop-token (COD) mechanism to cut training cost.

## Setup

Not recorded.

## Numbers

- 3x: improvement in draft-model training efficiency of COD compared with traditional masked prediction training (abstract) (abstract claim)
- up to 3.67x: speedup on LLaMA3.1-8B in the vLLM framework (abstract) (abstract claim)
- 264.88 tokens per second: throughput on LLaMA3.1-8B in vLLM (abstract) (abstract claim)
- 1.15x: speedup of PARD over EAGLE-3 on LLaMA3.1-8B in vLLM (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is the work our record describes, but the record's description is incomplete. The abstract describes target-independence (one draft model across a family of targets) and parallel token prediction, and the record's 'parallel proposer' wording is consistent. The record's 'drafts K tokens in ONE pass using the same pair we profile (Llama-3.1-8B target, Llama-3.2-1B draft)' is not on the abstract page: the abstract mentions LLaMA3.1-8B only in the vLLM speedup and does not name the Llama-3.2-1B draft. Submitted 23 Apr 2025 (v1), latest v4 on 30 Nov 2025.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: PARD [outside assigned sources]; PARD
- As recorded (venue, year): 'ICLR 2026' (memory note); ICLR 2026 (memory)
- Repo says: batch1 note: 'adapts an ordinary small language model into a parallel proposer'. Memory: 'drafts K tokens in ONE pass using the same pair we profile (Llama-3.1-8B target, Llama-3.2-1B draft)'.
- Repo says: 'drafts K tokens in ONE pass using the same pair we profile (Llama-3.1-8B target, Llama-3.2-1B draft)' (memory). 'adapts an ordinary small language model into a parallel proposer' (batch1).
- Numbers the repo attributes to it (unverified): '3.67x on GPU' (memory; roofline summary 'Reported 3.67x on GPU; untested here')
- Numbers the repo attributes to it (unverified): '3.67x on GPU' (memory); 'Reported 3.67x on GPU; untested here' (roofline_progress_summary).
- How the repo got this: Memory: 'Web search on 2026-10-04'.
- How the repo got this: 'Web search on 2026-10-04'; no full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-prior-art-free-rows-2026-10-04.md
- deliverables/dse_framing_20261027/diagnosis_2026-10-28.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/roofline_progress_summary.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2504.18583 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2504.18583 (lab/fetch.py); nothing was read.
