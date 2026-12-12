---
key: via-sd-verification-via-intra-model-rout
title: VIA-SD: Verification via Intra-Model Routing for Speculative Decoding
authors: Yuchen Xian, Yang He, Yunqiu Xu et al.
year: 2026
id: arXiv:2606.12243
url: https://arxiv.org/abs/2606.12243
identity: verified 2026-12-11
depth: abstract
checked: 2026-12-01
bears_on: verification
one_line: VIA-SD is a multi-tier speculative decoding verifier that routes draft tokens by confidence to direct acceptance, a slim submodel, or the full model.
---

## What it does

The abstract says many rejected draft tokens can be verified correctly by a slim submodel derived from the full verifier via intra-model routing. It proposes VIA-SD, a multi-tier framework that accepts high-confidence tokens directly, regenerates medium-confidence tokens with the slim verifier, and sends uncertain tokens to the full model.

## Setup

Not recorded.

## Numbers

- 0.10-0.22: reduction in rejection rates (across four representative tasks, per the abstract) (abstract claim)
- 10-20%: speedup over strong speculative decoding baselines (abstract claim)
- 2.5-3x: acceleration over non-drafting decoding (abstract claim)

## What it means for us

Not assessed yet.

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2606.12243 (lab/fetch.py); nothing was read.
- 2026-12-01: abstract page opened; the full text could not be read (Read verbatim: Abstract; 1 Introduction; 2 Related Work; 3 Methodology, 3.1 through 3.4; 3.5 VIA-SD Pipeline, cut off mid-sentence at "Step 1: Block drafting. At step t, the d" (about char 39956 of 156953). Then, from char 139956 to the end: the tail of Appendix H.1 (Gemma and T5 result analyses, a partial Table 9 for T5 S→XL), Appendix H.2 (ablations on alpha1/alpha2 and draft length gamma, Figures 6 to 9), and the page footer. NOT read verbatim: the middle of the page, about chars 39956 to 139956. That covers 3.5 onward, Section 4 Experiments (4.1 to 4.4, Tables 2 to 7), Section 5, Appendices A to G, and the start of Appendix H. Facts about those parts come from a model-extracted summary the fetch tool supplied, and are labeled "summary" below. Because the main experiments were never read verbatim, read is false.)
- 2026-12-11: arXiv returned this title for 2606.12243 (lab/fetch.py); nothing was read.
