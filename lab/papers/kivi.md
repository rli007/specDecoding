---
key: kivi
title: KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache
authors: Zirui Liu, Jiayi Yuan, Hongye Jin et al.
year: 2024
id: arXiv:2402.02750
url: https://arxiv.org/abs/2402.02750
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: quantization, verification, background
one_line: It is a tuning-free 2-bit quantization scheme for the KV cache that keys per channel and values per token to reduce serving memory.
---

## What it does

KIVI is a tuning-free 2-bit KV cache quantization method. The abstract's element-distribution study finds that keys should be quantized per-channel and values per-token. The authors report that it keeps near-identical quality for Llama, Falcon and Mistral models with lower peak memory and higher throughput.

## Setup

Not recorded.

## Numbers

- 2.6x less peak memory: including model weights, with almost the same quality for Llama, Falcon and Mistral (abstract) (abstract claim)
- up to 4x larger batch size: enabled by the memory reduction (abstract) (abstract claim)
- 2.35x to 3.47x throughput: on real LLM inference workloads (abstract) (abstract claim)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: KIVI [22]; KIVI
- As recorded (venue, year): 'ICML 2024' (index, readable, Oct 28 draft) vs 'arXiv:2402.02750, 2024' (ISCA intro); 2024
- Repo says: Oct index: 'Stores the KV cache (saved keys and values) in 2 bits.' 'Sphinx's KV cache format.' Nov 30 table: 'KIVI groups keys per channel and values per token, and keeps a recent residual region at full precision.' Name appears widely as Sphinx's KV scheme (files not enumerated).
- Repo says: 'Different key/value grouping and low-bit residual-cache organization' (notebook). 'motivates asymmetric K/V cache quantization, but a 2-bit cache changes the numerical target' (batch1). Sphinx KV cache: 'KIVI-style 2-bit storage, keys per-channel and values per-token' (docs/sphinx_hardware_parameters.md).
- Numbers the repo attributes to it (unverified): 2-bit KV cache
- Numbers the repo attributes to it (unverified): None from the paper. Sphinx deck: LongBench average 'BF16 44.5, KIVI 43.8, and ours 43.1' (docs/isscc_table_evidence_audit.md).
- How the repo got this: no statement

## Cited in

- deliverables/dse_framing_20261027/isca_isscc_introduction_v2.md
- deliverables/dse_framing_20261027/paper_draft_intro_methods_2026-10-28.md
- deliverables/dse_framing_20261027/paper_intro_methods_readable_2026-10-29.md
- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- deliverables/dse_framing_20261027/research_question_and_introduction.md
- deliverables/research_map_20261027/report_index.json (mirror)
- docs/repo_efficiency_audit_2026-09-07.md
- docs/sd_quant_hardware_research_notebook_2026-09-23.md
- docs/sphinx_hardware_parameters.md
- name appears in 63 .md/.py/.sh files of the assigned sources (not enumerated)
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2402.02750 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2402.02750 (lab/fetch.py); nothing was read.
