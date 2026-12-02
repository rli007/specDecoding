---
key: nvfp4-blog
title: Introducing NVFP4 for Efficient and Accurate Low-Precision Inference
authors: Eduardo Alvarez, Omri Almog, Eric Chung et al.
year: 2025
id: none recorded (https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)
url: https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/
identity: verified 2026-11-30
depth: abstract
checked: 2026-11-30
bears_on: quantization, background
one_line: It is NVIDIA's blog post introducing the NVFP4 4-bit format for Blackwell GPUs and comparing it with MXFP4 and FP8.
---


## What it does

The post is a vendor technical blog that introduces NVFP4, a 4-bit floating-point format with FP8 (E4M3) micro-block scales and an FP32 per-tensor scale, for Blackwell GPUs. It compares NVFP4 with MXFP4 and FP8 on accuracy, memory, and energy. The page has no author abstract.

## Setup

Not recorded.

## Numbers

- 1% or less: accuracy degradation vs FP8 on DeepSeek-R1-0528 benchmarks (body, Model performance section) (abstract claim)
- approximately 3.5x vs FP16 and 1.8x vs FP8: model memory footprint reduction (body, Memory section) (abstract claim)
- up to 25x (Blackwell) and 50x (Blackwell Ultra): energy efficiency per token vs NVIDIA H100 (body, FP4 energy efficiency section) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is NVIDIA's technical blog post (dated Jun 24, 2025), not a study. It does document NVFP4 on Blackwell (for example, 'NVFP4 implemented' in the Blackwell Tensor Core section). It does not mention Sphinx, NF4 or INT6, so the record's Sphinx comparison cannot be sourced from this page. The page's 'AI-Generated Summary' is machine-written, not an abstract.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: NVIDIA NVFP4 blog
- As recorded (venue, year): NVIDIA blog, June 2025
- Repo says: study_scope: 'NVIDIA documents NVFP4 hardware support on Blackwell.' 'The existing Sphinx NF4/INT6 path is distinct from NVFP4.'
- How the repo got this: no statement

## Cited in

- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/study_scope.md
- deliverables/research_map_20261027/experiment_plan.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-11-30: abstract page opened; title and identifier confirmed
