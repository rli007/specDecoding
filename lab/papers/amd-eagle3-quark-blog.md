---
key: amd-eagle3-quark-blog
title: EAGLE3 Speculative Decoding on AMD Instinct GPUs: Training and Serving with vLLM and AMD Quark
authors: Larry Li, Chao Li, Haichen Zhang, et al.
year: 2026
id: none recorded (https://vllm-project.github.io/2026/07/13/eagle-3-amd-instinct.html)
url: https://vllm-project.github.io/2026/07/13/eagle-3-amd-instinct.html
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: quantization, tooling, drafters
one_line: A vLLM blog post walking through training, quantizing and serving EAGLE3 speculative-decoding drafts on AMD Instinct GPUs.
---


## What it does

The opening section frames autoregressive decoding as the bottleneck for large MoE models such as Kimi-K2.5 and MiniMax-M2.5 and introduces EAGLE3 as the draft method. It says the post covers three parts: EAGLE3 draft training with vLLM, AMD Quark MXFP4/FP8 quantization, and ROCm/vLLM inference on AMD Instinct MI355X GPUs.

## Setup

Not recorded.

## Numbers

- none recorded (open the full text before quoting a number)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (Same work (the vLLM blog post the record names), but the record's description is incomplete. The page is a full walkthrough of EAGLE3 training with vLLM (on-policy data, hidden-state extraction, FSDP2 training, serve-eval) and serving on AMD Instinct MI355X with AMD Quark MXFP4/FP8 checkpoints, not only a name in an ecosystem list. The quoted phrase 'AMD EAGLE-3/Quark quantization' does not appear on the page.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: AMD EAGLE-3 / Quark quantization (vLLM blog post) [outside assigned sources]; AMD EAGLE-3 / Quark quantization (vLLM blog)
- As recorded (venue, year): blog post (URL dated 2026/07/13); blog post dated 2026/07/13 in the URL
- Repo says: Named as part of the implementation ecosystem ('AMD EAGLE-3/Quark quantization'); no description.
- Repo says: Listed with EAGLE-3.1 as part of 'the latest implementation ecosystem'.
- How the repo got this: no statement

## Cited in

- docs/sd_quant_hardware_research_notebook_2026-09-23.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-11-30: abstract page opened; title and identifier confirmed
