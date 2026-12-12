---
key: dynacore
title: A Shape-Adaptive Architecture with Disaggregated Quantization for Efficient LLM Serving
authors: Cong Guo, Chiyue Wei, Bowen Duan et al.
year: 2026
id: arXiv:2610.07443
url: https://arxiv.org/abs/2610.07443
identity: verified 2026-12-11
depth: abstract
checked: 2026-11-30
bears_on: hardware
one_line: DynaCore is a systolic-array LLM-serving architecture that reshapes its compute tile per batch and applies disaggregated quantization to prefill and decoding.
---

## What it does

The abstract presents DynaCore, a unified LLM-serving architecture that reshapes the systolic array's compute tile (its Minimum Efficient Unit) along all three GEMM dimensions. It adds Split-K reduction over the array, disaggregated quantization for prefill and decoding, and a runtime scheduler that picks an MEU per batch. It evaluates on real-world serving traces.

## Setup

Not recorded.

## Numbers

- 3.50x and 2.97x: TTFT improvement over quantization and reconfigurable accelerators, respectively, as stated in the abstract (abstract claim)
- 36.55x and 8.02x: TPOT improvement over quantization and reconfigurable accelerators, respectively, as stated in the abstract (abstract claim)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The arXiv ID resolves to a paper whose page title differs from the record's name. The abstract names its system DynaCore, so it is the work the record means. The abstract does support the record's reshaping of the systolic tile to raise weight delivery. It does not mention output-stationary dataflow, PE-row occupancy, HBM serving, or issuing several weight streams. The abstract's central mechanism is the Minimum Efficient Unit (MEU) reshaped along all three GEMM dimensions, with Split-K and disaggregated quantization.)

## What it means for us

Not assessed yet.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: DynaCore
- As recorded (venue, year): 'Oct 5' (review; bib key guo2026dynacore)
- Repo says: Review: 'output-stationary, PE-row occupancy, HBM serving; a different mechanism'; 'small-batch decode on a systolic array is bound by weight delivery into the array rather than by DRAM bytes, and reshapes tiles to issue several weight streams'.
- How the repo got this: Review: '(... a different mechanism, verified)'.

## Cited in

- deliverables/dse_framing_20261027/formal_intro_review_2026-11-03.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2610.07443 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-11: arXiv returned this title for 2610.07443 (lab/fetch.py); nothing was read.
