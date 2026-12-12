---
key: specmamba
title: SpecMamba: Accelerating Mamba Inference on FPGA with Speculative Decoding
authors: Linfeng Zhong, Songqiang Xu, Huifeng Wen et al.
year: 2025
id: arXiv:2509.19873
url: https://arxiv.org/abs/2509.19873
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: hardware
one_line: SpecMamba is an FPGA accelerator that runs Mamba inference with tree-based speculative decoding and a hardware dataflow co-design.
---

## What it does

The abstract says Mamba-style state space models need efficient edge inference, and that speculative decoding on SSMs faces hidden-state backtracking, tree-verification incompatibility and hardware mismatch. It presents SpecMamba, described as the first FPGA-based accelerator for Mamba with speculative decoding, with system, algorithm and hardware co-design on AMD VHK158 and VCK190 platforms. The page lists 'Accepted by ICCAD'25' in comments.

## Setup

Not recorded.

## Numbers

- 2.27x: speedup over GPU baselines (abstract claim)
- 2.85x: improvement compared to prior FPGA solutions (abstract claim)
- 5.41x and 1.26x: higher energy efficiency, respectively (the abstract pairs these with the GPU and prior-FPGA comparisons in that order) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2509.19873 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2509.19873 (lab/fetch.py); nothing was read.
