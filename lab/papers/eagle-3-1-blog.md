---
key: eagle-3-1-blog
title: EAGLE 3.1: Advancing Speculative Decoding Through Collaboration Between the EAGLE Team, vLLM, and TorchSpec
authors: No individual authors listed; byline is "EAGLE Team, vLLM Team, and TorchSpec Team"
year: 2026
id: none recorded (https://vllm-project.github.io/2026/05/26/eagle-3-1.html)
url: https://vllm-project.github.io/2026/05/26/eagle-3-1.html
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: drafters, tooling
one_line: A joint EAGLE, vLLM and TorchSpec blog post announcing EAGLE 3.1, a normalization-based change to EAGLE 3's drafter with vLLM support.
---


## What it does

The post (no abstract; opening summary only) says the EAGLE, vLLM and TorchSpec teams jointly introduce EAGLE 3.1 as a step toward more robust, efficient and deployable speculative decoding. The Innovations section says the change adds normalization to the drafter's inputs and feeds post-norm hidden states forward, to address instability at deeper speculation depths. The post also says the change is merged into vLLM as a config-driven extension of EAGLE 3.

## Setup

Not recorded.

## Numbers

- up to 2x longer acceptance length vs EAGLE 3: long-context workloads (body, 'EAGLE 3.1 Innovations' section; not an abstract) (abstract claim)
- 2.03x higher per-user output throughput at concurrency 1: Kimi K2.6 EAGLE 3.1 draft on Kimi-K2.6-NVFP4, vLLM TP=4, GB200, SPEED-Bench coding (body, 'EAGLE 3.1 Integration with vLLM' section; early data point, not an abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Same work (a vLLM blog post announcing EAGLE 3.1), but the record is wrong in two respects. (1) It says there is no description of the method; the post describes it in the section 'EAGLE 3.1 Innovations': FC normalization after each target hidden state and before the FC layer, and feeding post-norm hidden states into the next decoding step. (2) The record's quoted phrase ('The latest implementation ecosystem also includes EAGLE-3.1 ...') does not appear in the fetched text.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: EAGLE-3.1 (vLLM blog post) [outside assigned sources]; EAGLE-3.1 (vLLM blog)
- As recorded (venue, year): blog post (URL dated 2026/05/26); blog post dated 2026/05/26 in the URL
- Repo says: 'The latest implementation ecosystem also includes EAGLE-3.1 ...'; no description of the method.
- Repo says: 'The latest implementation ecosystem also includes EAGLE-3.1 and AMD EAGLE-3/Quark quantization. Pin the current EAGLE-3 checkpoint for reproducibility, then add newer drafting methods as controls'.
- How the repo got this: no statement

## Cited in

- docs/sd_quant_hardware_research_notebook_2026-09-23.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-11-30: abstract page opened; title and identifier confirmed
