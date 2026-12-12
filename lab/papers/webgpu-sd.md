---
key: webgpu-sd
title: GPU-Resident Speculative Decoding for In-Browser LLM Inference with WebGPU
authors: Wei Song, Yuxin Cao, Ziqi Ding et al.
year: 2026
id: arXiv:2610.39761
url: https://arxiv.org/abs/2610.39761
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: acceptance, tooling
one_line: Describes a WebGPU runtime that runs speculative decoding on the GPU inside the browser and reports speedups over WebLLM.
---

## What it does

Presents a WebGPU runtime for in-browser LLM decoding with small-batch integer kernels for multi-token verification, a GPU-resident draft/verify/accept loop, and a draft-free context-mixing drafter with a device-aware controller. Evaluated on seven models (0.5B to 8B), 11 tasks and three client GPUs, it reports outputs matching the quantized greedy decoding of the runtime exactly.

## Setup

Not recorded.

## Numbers

- 3.5 to 5.4x: decoding speedup over WebLLM on a laptop GPU (abstract claim)
- 4.8 to 6.2x: decoding speedup over WebLLM on an integrated GPU (abstract claim)
- 4.8 to 8.6x: decoding speedup over WebLLM on a workstation GPU (abstract claim)
- 1.8 to 3.2x: further gain from the GPU-resident loop and speculation over optimized kernels, workstation (abstract claim)
- 10.2x: peak speedup with optional draft heads (abstract claim)
- 7 models, 11 tasks, 3 client GPUs: evaluation setup (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: WebGPU SD (arXiv 2610.39761)
- As recorded (venue, year): 'Oct 29'
- Repo says: Review: 'claims exact multi-token integer-kernel verification'.
- How the repo got this: Review lists it as a to-do: 'Read the kernel section of arXiv:2610.39761'.

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2610.39761 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2610.39761 (lab/fetch.py); nothing was read.
