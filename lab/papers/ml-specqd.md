---
key: ml-specqd
title: ML-SpecQD: Multi-Level Speculative Decoding with Quantized Drafts
authors: Evangelos Georganas, Dhiraj Kalamkar, Alexander Kozlov et al.
year: 2025
id: arXiv:2503.13565
url: https://arxiv.org/abs/2503.13565
identity: verified 2026-12-11
depth: read
checked: 2026-12-09
bears_on: quantization, drafters
one_line: Three levels: a tiny drafter feeds a 4-bit copy of the target, and the BF16 target checks the copy; exact output, on a memory-bound CPU.
---

## What it does

The target's weights are direct-cast to MXFP4, and that 4-bit copy drafts for the BF16 target. The copy's own writing is sped up by a much smaller drafter. The target verifies up to eight of the copy's tokens in one pass, so the output stays the BF16 model's. It is built on Hugging Face assisted decoding; trees are not mentioned.

## Setup

Intel Core Ultra 9 285K CPU, 24 cores, DDR5 measured at 104 GB/s. Llama2 7B chat with a 68M drafter on 100 HAGRID prompts; Qwen2.5-Coder 7B with a 0.5B drafter on 100 MBPP prompts. Greedy, 8 draft tokens, one prompt at a time.

## Numbers

- 2.22x multi-level, 1.81x with the 68M drafter alone, 1.86x with the 4-bit copy alone: speedup over BF16 greedy, Llama2 7B question answering (Table I)
- 2.72x multi-level, 2.64x with the 0.5B drafter alone, 2.03x with the 4-bit copy alone: speedup over BF16 greedy, Qwen2.5-Coder 7B code (Table II)
- 71.2% vs 41.7%: average acceptance of the 4-bit copy's draft tokens vs the 68M drafter's (Section IV-B)
- about 91% vs about 62%: acceptance of the 4-bit copy's draft tokens vs the 0.5B drafter's, code (Section IV-C)
- 3.76x: reduction in weight-read bandwidth from MXFP4 compared with BF16 (Section III-D3)
- 2.16x to 2.72x (26%): multi-level speedup on code when the 4-bit kernel uses int8 instead of FP32 multiply-adds (Table III)
- 0.65, against a default of 0.4: confidence threshold used where the two drafters have different tokenizers (the Qwen2.5 models) (Section IV-A)
- about 25%: extra memory for the 4-bit copy relative to a BF16 target (Section III-E)

## Limits the paper states

- Gains are largest when inference is limited by memory bandwidth (Section III-E).
- Gains may be marginal when the small drafter is already well accepted; the paper gives 10x smaller with 70% acceptance as the example (Section III-E).
- The 4-bit copy adds about 25% to memory (Section III-E).
- Attention cost at long context is left out of the analysis; it assumes context up to about 4K (Section III-B).

## Answers to our questions

- Is the output exactly the original model's? Claimed: the same output as BF16 inference. No test of exactness is reported. (Introduction, contributions)
- When does the original model run? After the 4-bit copy has drafted up to 8 tokens. The paper also sets a confidence threshold without explaining it; that it stops drafting early is our inference from Hugging Face. (Section IV-A)
- Does the check pass also verify a fresh draft tree? Not described. (Section III-C)
- Does it choose the quantization recipe? No; it uses MXFP4 direct-cast and leaves 1- and 2-bit to future work. (Sections III-D3 and V)
- May a near-tie word stand? No. (Section III-A)
- What hardware, and is it memory-bound? A desktop CPU at 104 GB/s; yes, and the memory-bound assumption is the basis of its argument. (Sections III-B and IV-A)

## What it means for us

This is the structure of card H32's exact checker: small drafter, 4-bit copy, unquantized check, argued from bandwidth. H32 cannot claim that structure. Not in this paper: verifying a fresh draft tree in the check pass, timing checks by accumulated flip risk, comparing 4-bit recipes by measured flips, and letting near ties stand. It already reasons that acceptance and size decide what a low-bit draft is worth, so claim only the measured comparison. It warns that gains shrink when the small drafter is accepted nearly as often as the 4-bit copy; our small drafter, DFlash, is a strong one.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: ML-SpecQD [outside assigned sources]; ML-SpecQD
- As recorded (venue, year): 2025
- Repo says: 'MXFP4 weight-only drafts with recursive speculation'.
- How the repo got this: no per-paper statement; table is headed 'Closest primary sources and their assumptions'
- How the repo got this: no per-paper statement

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_research_notebook_2026-09-23.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2503.13565 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-09: full text read at https://arxiv.org/html/2503.13565; a second reader confirmed 8 of 8 numbers and corrected the description; sections seen: all
- 2026-12-11: arXiv returned this title for 2503.13565 (lab/fetch.py); nothing was read.
