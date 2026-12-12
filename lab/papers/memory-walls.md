---
key: memory-walls
title: Combating the Memory Walls: Optimization Pathways for Long-Context Agentic LLM Inference
authors: Haoran Wu, Can Xiao, Jiayi Nie et al.
year: 2025
id: arXiv:2509.09505
url: https://arxiv.org/abs/2509.09505
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: hardware
one_line: It proposes PLENA, a co-designed hardware and software system for long-context agentic LLM inference, and compares its throughput and energy efficiency against GPUs and a TPU.
---

## What it does

The abstract argues that agentic LLM inference uses much longer contexts, which make workloads limited by a bandwidth wall and a capacity wall. It introduces PLENA, a hardware-software co-designed system with a flattened systolic-array architecture, asymmetric quantization support, native FlashAttention support, and a custom ISA, compiler, simulator and design-space exploration flow. It reports throughput and energy results against an A100 GPU and a TPU v6e for LLaMA agentic inference.

## Setup

Not recorded.

## Numbers

- 2.23x: throughput versus A100 GPU, under identical multiplier counts and memory configurations, LLaMA agentic inference (up to) (abstract claim)
- 4.70x: throughput versus TPU v6e, same setup (up to) (abstract claim)
- 4.04x: energy efficiency versus A100 GPU (up to) (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-12-01: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2509.09505 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2509.09505 (lab/fetch.py); nothing was read.
