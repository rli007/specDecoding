---
key: revisiting-lossy-verification-in-specula
title: Revisiting Lossy Verification in Speculative Decoding: Mechanisms, Trade-offs, and Failure Modes
authors: Tianyu Wang, Yuxuan Zhou, Heng Li et al.
year: 2026
id: arXiv:2607.26627
url: https://arxiv.org/abs/2607.26627
identity: verified 2026-12-11
depth: read
checked: 2026-12-01
bears_on: acceptance
one_line: This paper analyzes lossy verification schemes for speculative decoding, sorts them into truncation-based and collaborative families, and diagnoses where their generation quality degrades.
---

## What it does

Corrected by the second reader: Main correction: the overshoot cap applies only where q >= p/l (Eq. 10 in Section 3.1), not to all q > p. The region p < q <= p/l is left at q. Section 3.1 says this explicitly. Other claims are supported. Taxonomy: Section 3.1 (Eqs. 7 to 12) and Section 3.2 (Definition 1). Truncation rules mostly inheriting the sampler's benefit: Section 5.1 ("largely driven by truncation itself"). Larger distortion under EAGLE-3 tree verification: Section 5.2 and Appendix G. BE as "comparatively hardware-agnostic proxy": Limitations section. Also, the tool summary that came with the fetch wrongly said authors and the Figure 1 caption were absent. The page prints the title "Revisiting Lossy Verification in Speculative Decoding: Mechanisms, Trade-offs, and Failure Modes" and authors Tianyu Wang, Yuxuan Zhou, Heng Li, Wenbin Wang, Zikai Xiao, Chunrui Zheng, Junyuan Shang (arXiv 2607.26627v2). Full text was read in four verbatim chunks (offsets 0, 39956, 79912, 119868, 139956), and the tables were checked against verbatim cells. No instructions addressed to the reader were found in the page text. (The first reader had written: The paper is an analysis, not a new method that skips computation. It groups lossy speculative-decoding verification into two families. Truncation-based verification (Medusa's typical acceptance, SpecCascade) accepts a draft token only if it lies in a truncation sampler's allowed set, such as min-p or eta-sampling (Section 3.2, Definition 1). Collaborative verification (CoS, DIVERSED, Fuzzy SD, Lenience, DistillSpec, Judge Decoding, AutoJudge) relaxes the acceptance rule so the output is a mix of draft and target distributions (Section 3.1, Eqs. 7 to 12). The paper's main finding is that for lenience-based relaxation most of the gain comes from capping draft probability in the overshoot region (q > p) at p/l, not from the interpolation in the underestimated region (Section 4.1, per the summary). Higher acceptance raises Block Efficiency (BE), which the paper uses as a hardware-agnostic speed proxy. The paper argues that truncation-based rules mostly inherit the benefit of the truncation sampler they are matched to, and that under EAGLE-3 tree verification they distort the distribution more (Section 5 and Appendix G, per the summary).)

## Setup

Target/draft pairs: Qwen2.5-72B-Instruct-GPTQ-Int8 with Qwen2.5-0.5B-Instruct-GPTQ-Int8 (both 8-bit GPTQ); Llama-3.1-8B-Instruct with Llama-3.2-1B-Instruct; EAGLE-3 with Llama-3.1-8B and Qwen3-8B (Appendix C, per the summary). Hardware: one H200 for Figure 1; two A100 80GB for most experiments; RTX A6000 for EAGLE-3 (Appendix C, per the summary). Serving stack: not stated. Baselines: lossless SD, Lenience, CoS, AutoJudge, typical acceptance, SpecCascade, min-p, eta-sampling, EAGLE-3 (Sections 4 to 5, Table 3, per the summary). Datasets: MATH (first 500), MBPP+ (378), INCLUDE (220), BFCL-v3 parallel_multiple (200) (Appendix C, per the summary). Decoding: temperature 0.7, EAGLE-3 block size 7 (Appendix C, per the summary). Also GSM8K and LiveCodeBench, used only to mine judge training data (Section 6 or Appendix F, per the summary).

## Numbers

- MBPP+ BE 5.59, Pass@1 75.93 (overshoot-ceiling rule, lambda=0.2) vs 9.15 BE and Pass@1 50.26 for adaptive interpolation alone: Block Efficiency and Pass@1 on MBPP+, Qwen pair; the ceiling-only rule keeps quality while interpolation alone collapses quality (Table 1, Section 4.1 (as reported in the model-extracted summary, not verbatim))
- MBPP+ Pass@1 75.66 (lossless SD, averaged over l): Lossless SD quality baseline on MBPP+, Qwen pair (Table 5, Appendix E (per the summary))
- MBPP+ BE 5.62 vs 5.42 lossless (+3.7%), Pass@1 75.66: Combined rule (truncation set plus overshoot cap) vs lossless SD, MBPP+ (Table 5, Appendix E (per the summary))
- MATH accuracy 83.10 (math-dominated 9:1 judge mixture) and 64.45 (code-dominated 1:9): Judge-based relaxation accuracy on MATH, averaged over threshold, Qwen pair (Table 2, Section 4.2 (per the summary))
- MATH: EAGLE-3 baseline 73.20; typical acceptance 69.84; min-p 76.88; SpecCascade 76.16: Accuracy on MATH under EAGLE-3 with Llama-3.1-8B, by verification rule (Table 3, Section 5.2 (per the summary))
- INCLUDE: EAGLE-3 baseline 35.50; typical acceptance 27.91; min-p 37.00: Accuracy on INCLUDE under EAGLE-3 with Llama-3.1-8B (Table 3, Section 5.2 (per the summary))
- MBPP+ Pass@1 56.88 (typical acceptance) vs 59.30 (EAGLE-3 baseline); typical acceptance is below baseline on all four benchmarks: Pass@1 under EAGLE-3, typical acceptance vs lossless baseline (Table 3, Section 5.2 (per the summary))
- Accuracy gap between lossless baseline and truncation-based verification: +0.38 pp on GSM8K rising to +6.67 pp on AIME: Gap between the true truncation-sampling baseline and SpecCascade, by task difficulty, Qwen/target with min-p (Figure 1, Section 1 (verbatim figure caption))
- Judge-data degradation at threshold 0.8, moving from 9:1 to 1:9 mixture: MBPP+ -29.6, BFCL -32.0, INCLUDE -40.0, MATH -14.0: Change in task score when the judge's training mix shifts, by benchmark (Section F.3, Table 6 (per the summary))
- Lenience BE gain over lossless: about +0.2 to +1.5 BE across both model pairs: Block Efficiency gain of Lenience over lossless SD (Appendix D, Figure 8 (per the summary; approximate, no table value given))
- About 5,000 A100 hours for Qwen experiments; about 200 A6000 hours for Llama: Compute cost of the study (Appendix C (per the summary))

## Limits the paper states

- Evaluation covers only four benchmarks with automatic answer checking, so open-ended generation and dialogue are excluded. The paper says this matters because truncation sampling was built for open-ended text (Limitations, per the summary).
- The unification covers verification only, not the full SD pipeline (draft design, candidate construction, tree expansion, scheduling) (Limitations, per the summary).
- Wall-clock speedup depends on hardware and serving stack. Block Efficiency is offered as a more hardware-agnostic proxy (Limitations, per the summary).
- The paper gives no latency breakdown, memory-traffic, or FLOP measurements in the text read (per the summary of Sections 4 to 6 and Appendices).

## Answers to our questions

- 1. Does the method avoid reading some model weights for some tokens, and does it report measured latency or memory traffic, or only FLOPs? Not applicable. The paper does not skip weight reads or units. It changes the token acceptance rule during verification. It reports Block Efficiency and decoding speed in tokens per second (DS). It reports no latency breakdown, memory traffic, or FLOPs in the text read. (Sections 1 and 3; Limitations and the reporting described in the model-extracted summary of Sections 4 to 6 and Appendices)
- 2. What agreement with the unmodified model does it report, and at what sparsity or skip fraction? No token-level match or perplexity against the unmodified target. Quality is task accuracy or Pass@1 compared with lossless SD on MATH, MBPP+, INCLUDE and BFCL. Sparsity does not apply to this paper. (Section 3.2 (benchmark choice, verbatim); Tables 1, 3, 5 (per the summary))
- 3. Are skipped units chosen before the layer's weights are read, or after part of the layer is computed? What does the predictor cost? Not applicable to skipped units. The learned components are the judge head (Judge Decoding and AutoJudge) and DIVERSED's adaptive lambda. No predictor cost is given in the text read. (Sections 3.1 and F.1 to F.2 (per the summary); no cost figures found)
- 4. Does it keep the model frozen, or does it need training or fine-tuning, and how much? Target and draft models are frozen. One judge head is trained for the AutoJudge-style method on mismatches mined from GSM8K (7,473 problems) and LiveCodeBench (880 problems), and its data mixture is swept. The training cost is not reported in the text read. (Section 3.1 and Appendix F (per the summary))
- 5. Is there a periodic or deferred full-model check that restores exact output, and how are rollbacks handled? Not stated. The text read describes only standard per-token rejection and resampling in SD. It describes no periodic full-model check and no rollback. (Sections 2.1 and 3 (verbatim) and the summary of later sections)
- 6. Is anything measured on a quantized model (8 bits or fewer) or on memory-bandwidth-bound hardware? Quantized: yes, at 8 bits. The Qwen pair is Qwen2.5-72B-Instruct-GPTQ-Int8 and Qwen2.5-0.5B-Instruct-GPTQ-Int8. The Llama and EAGLE-3 experiments use unquantized models as far as the text read shows. Memory-bandwidth-bound hardware: not stated. Hardware is H200, A100 80GB and RTX A6000. (Section 1, Figure 1 (H200); Appendix C (per the summary))

## The repo's earlier statements, checked against the paper

- **confirmed**: Analyzes lossy verification schemes for speculative decoding, sorting them into two families and diagnosing where their output quality degrades. (Sections 1 and 3 (verbatim) define two families, truncation-based verification and collaborative verification, and the abstract says the paper diagnoses a distributional-distortion pitfall in truncation-based methods. The quality-degradation diagnosis is in Section 5 (per the summary). The paper also says that for collaborative verification the key factor is overshoot suppression, not interpolation.)
- **corrected by the second reader**: the first reader's summary of the method (Main correction: the overshoot cap applies only where q >= p/l (Eq. 10 in Section 3.1), not to all q > p. The region p < q <= p/l is left at q. Section 3.1 says this explicitly. Other claims are supported. Taxonomy: Section 3.1 (Eqs. 7 to 12) and Section 3.2 (Definition 1). Truncation rules mostly inheriting the sampler's benefit: Section 5.1 ("largely driven by truncation itself"). Larger distortion under EAGLE-3 tree verification: Section 5.2 and Appendix G. BE as "comparatively hardware-agnostic proxy": Limitations section. Also, the tool summary that came with the fetch wrongly said authors and the Figure 1 caption were absent. The page prints the title "Revisiting Lossy Verification in Speculative Decoding: Mechanisms, Trade-offs, and Failure Modes" and authors Tianyu Wang, Yuxuan Zhou, Heng Li, Wenbin Wang, Zikai Xiao, Chunrui Zheng, Junyuan Shang (arXiv 2607.26627v2). Full text was read in four verbatim chunks (offsets 0, 39956, 79912, 119868, 139956), and the tables were checked against verbatim cells. No instructions addressed to the reader were found in the page text.)

## What it means for us

The paper says nothing about weight traffic, rows per pass, or drafting cost, so it gives no direct evidence on target-pass cost. Its quantized experiments use 8-bit GPTQ for the Qwen pair, not the group's 4-bit target, and it reports no latency or bandwidth numbers. For the acceptance rule, the main claim is that capping the draft probability where it overshoots the target (lenience, p/l) keeps quality, while the interpolation term alone collapses Pass@1. The paper also reports that truncation-based rules distort the distribution more under EAGLE-3 tree verification (Appendix G, per the summary).

## Source log

- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: arXiv returned this title for 2607.26627 (lab/fetch.py); nothing was read.
- 2026-12-01: full text read at https://arxiv.org/html/2607.26627v2; a second reader confirmed 11 of 11 numbers; sections seen: Verbatim text was read from the start of the page up to about character 39,956 of 186,285, and ends mid-Section 3.2. Abstract, 1 Introduction, 2 Preliminaries (2.1 to 2.3), 3 Unifying Lossy Verification (3.1, and 3.2 up to its opening) were read verbatim. The page was cut off there. The rest, from about character 39,956 to the end, was not read verbatim. It came back as a model-extracted summary, and that summary says the final 46,329 characters were not read at all. Sections seen only through that summary, in order: 4 Identifying the Key Factor in Collaborative Verification (4.1, 4.2); 5 Revealing the Pitfall in Truncation-Based Verification (5.1 Standard SD, 5.2 EAGLE-3); 6 Conclusion; Limitations; Ethics Statement; References; Appendices A (A.1 to A.3), B, C (Experimental Setup), D, E, F (F.1 to F.3), and G (cut off mid-proof). Appendix H (Extended Results) is referenced but not in the visible text. The summary also says the page starts mid-Figure 4 caption and lacks Sections 1 to 3. That conflicts with the verbatim text, which includes them. Re-fetching at offset 139956 would read only the last part, so I did not do it.
- 2026-12-11: arXiv returned this title for 2607.26627 (lab/fetch.py); nothing was read.
