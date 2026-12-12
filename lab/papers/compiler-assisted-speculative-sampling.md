---
key: compiler-assisted-speculative-sampling
title: Compiler-Assisted Speculative Sampling for Accelerated LLM Inference on Heterogeneous Edge Devices
authors: Alejandro Ruiz y Mesa, Guilherme Korol, Moritz Riesterer et al.
year: 2026
id: arXiv:2602.08060
url: https://arxiv.org/abs/2602.08060
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: quantization, hardware
one_line: It uses a cost model to decide when speculative sampling and heterogeneous CPU/GPU partitioning help LLM inference on an edge SoC.
---

## What it does

The paper proposes an analytical cost model that predicts when speculative sampling and heterogeneous CPU/GPU execution are jointly beneficial for edge LLM inference. The model guides coarse-grained partitioning of LLM subgraphs, and is validated on an edge SoC with a hexacore Cortex-A CPU and a Mali GPU.

## Setup

Not recorded.

## Numbers

- up to 1.68x: speedup on translation tasks on the edge device (abstract) (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is this work, and the hardware is as described: an edge device with a hexacore Cortex-A CPU and a Mali GPU. But the abstract does not say the work 'profiles quantized draft/target combinations'. It describes an analytical cost model that explores heterogeneous hardware configurations and guides coarse-grained partitioning of LLM subgraphs. Quantized draft/target models are not mentioned in the abstract; the full text was not checked.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Compiler-assisted speculative sampling [outside assigned sources]; Compiler-assisted speculative sampling
- As recorded (venue, year): AccML 2026
- Repo says: 'Profiles quantized draft/target combinations and heterogeneous CPU/GPU mappings'; Cortex-A/Mali edge platform.
- Repo says: 'Profiles quantized draft/target combinations and heterogeneous CPU/GPU mappings'; 'Cortex-A/Mali edge platform'; 'Its observed quantization acceptance collapse is not a universal law'.
- Numbers the repo attributes to it (unverified): 'reports up to 1.68x on translation'
- Numbers the repo attributes to it (unverified): 'reports up to 1.68x on translation'.
- How the repo got this: no per-paper statement

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_research_notebook_2026-09-23.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2602.08060 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2602.08060 (lab/fetch.py); nothing was read.
