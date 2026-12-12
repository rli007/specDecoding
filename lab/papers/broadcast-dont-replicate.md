---
key: broadcast-dont-replicate
title: Broadcast, Don't Replicate: Eliminating Weight HBM in Datacenter LLM Serving
authors: Hannah Atmer, Yuan Yao, Thiemo Voigt et al.
year: 2026
id: arXiv:2611.17097
url: https://arxiv.org/abs/2611.17097
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: hardware
one_line: It proposes an optical broadcast memory architecture that streams model weights from a central server to inference nodes to remove per-accelerator weight HBM in datacenter LLM serving.
---

## What it does

The abstract argues that replicating LLM weights across local DRAM of many accelerators is costly, and proposes Optical Broadcast Memory (OBM), a hierarchical Tap-and-Amplify fiber architecture in which a central memory server broadcasts weights that inference nodes tap passively. It says OBM removes the loop-length and fixed-slack limits of an earlier optical ring proposal and can serve MoE models. It is evaluated at datacenter scale and is said to be competitive or better in throughput and energy per token than an HBM-based system.

## Setup

Not recorded.

## Numbers

- 80,000: accelerators in the datacenter-scale evaluation (abstract claim)
- petabytes: HBM eliminated (stated qualitatively, no figure given) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2611.17097 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2611.17097 (lab/fetch.py); nothing was read.
