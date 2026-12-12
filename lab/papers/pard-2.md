---
key: pard-2
title: PARD-2: Target-Aligned Parallel Draft Model for Dual-Mode Speculative Decoding
authors: Zihao An, Taichi Liu, Ziqiong Liu et al.
year: 2026
id: arXiv:2605.08632
url: https://arxiv.org/abs/2605.08632
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: drafters
one_line: The paper proposes PARD-2, a single parallel draft model that reweights training toward acceptance length and supports both target-dependent and target-independent speculative decoding.
---

## What it does

PARD-2 is a follow-on to PARD: an autoregressive draft model that predicts K future tokens in one forward pass by feeding mask placeholders after the prefix. Its training objective is reweighted by CAT (Confidence-Adaptive Token) optimization. Each token's weight is the cumulative product of the target model's confidence on the preceding ground-truth tokens, used as a stop-gradient weight, so later positions reached less often count less. The paper also adds a fused target-hidden-state feature (from several target layers, added to the draft input embeddings), trained with stochastic gating (probability 0.1 of dropping it) so one drafter can also run without target features. It adds a knowledge-distillation term. Speedup comes from fewer sequential drafting steps (one parallel draft pass) and from a higher accepted length, and the target model and acceptance rule are unchanged. Tree-based decoding is turned off for all methods in the reported runs.

## Setup

Targets: Llama-3.1-8B, Qwen3-8B, Qwen3-14B (target-dependent, Table 1); Qwen3-32B and Qwen3-14B/8B in target-independent mode with one drafter (Table 2). Draft length K=16 for PARD, DFlash and PARD-2 at inference; EAGLE-3 at K=8. Precision/quantization: not stated anywhere in the text (no 4-bit or quantized target). Training hardware: AMD MI300X GPUs, batch 64 (Sec 4.1); Table 6 lists AdamW, learning rates 1e-5 (Llama) and 3e-5 (Qwen), 4/2/2 epochs. Inference hardware: NVIDIA A100-40GB, TP=2 for Qwen3-32B, TP=1 otherwise (Sec 4.1). Serving stack: vLLM, tree decoding disabled for all methods. Baselines: autoregressive (AR), EAGLE-3 (Qwen3 uses third-party weights, Sec 4.2), DFlash, PARD. Training data: Magpie, Evol-CodeAlpaca, Nemotron-v2, Nemotron-v3. Evaluation: HumanEval, GSM8K, MATH-500, MT-Bench; thinking mode disabled; greedy decoding in Table 1. Metrics: speedup over AR, average accepted length tau, tokens per second.

## Numbers

- 5.81x average speedup (PARD-2), vs DFlash 4.61x and PARD 4.39x; EAGLE-3 1.93x: Qwen3-8B, greedy, average over HumanEval/GSM8K/Math-500/MT-Bench, target-dependent (Table 1 (also Sec 4.2 text))
- tau 6.98 (PARD-2) vs DFlash 5.58, PARD 5.56: Qwen3-8B average accepted length, greedy (Table 1)
- 5.19x average speedup (PARD-2) vs PARD 4.00x and EAGLE-3 2.76x: Llama-3.1-8B, greedy, average over four benchmarks, target-dependent (Table 1 and Sec 4.2 text)
- tau 6.95 (PARD-2) vs PARD 5.20, EAGLE-3 3.89: Llama-3.1-8B average accepted length (Table 1)
- 6.94x speedup, tau 9.19: Llama-3.1-8B, HumanEval, PARD-2 (the 'up to 6.94x' headline) (Table 1 and Abstract)
- 1.9x over EAGLE-3 and 1.3x over PARD: Abstract's Llama-3.1-8B gains. These match the ratio of average speedups in Table 1 (5.19/2.76 = 1.88; 5.19/4.00 = 1.30). They do not match the HumanEval ratios (6.94/3.34 = 2.08), so the abstract appears to use averages. This is my arithmetic, not a number printed by the paper. (Abstract; Table 1 (computed))
- 4.82x (PARD-2) vs 4.39x in table (4.38x in text) for PARD; tau 6.14 vs 5.56: Qwen3-8B, target-independent mode, one drafter, average (Table 2; Sec 4.2 text)
- 4.37x to 4.68x: Qwen3-32B target-independent, PARD vs PARD-2 average speedup (PARD-2 is the 4.68x) (Table 2 and Sec 4.2 text)
- tau 4.70 (PARD, k=8/8) to 5.79 (PARD+Target Feat+CAT, k=16/16): Ablation, average over only three benchmarks (HumanEval, GSM8K, MT-Bench), not four. Final row speedup 4.35 (Table 5 and Sec 4.3)
- CAT average speedup 4.36x, tau 5.79 vs best fixed decay (gamma=0.8) 4.23x, tau 5.61: Token-adaptive weighting vs position-decay weighting, same three benchmarks (Table 3 (caption); the text refers to it as Table 4)
- no gating: 4.55x, tau 6.10; rho=0.1: 4.53x, tau 6.06: Stochastic gating of target features, average over three benchmarks. The caption says rho=0.1 is optimal, yet the table shows no-gating slightly higher. Sec 4.3 text gives tau 5.62 vs 5.60, which does not match the table. (Table 4 and Sec 4.3)
- Throughput curves for batch sizes 1 to 64; no numeric values in text: Llama-3.1-8B and Qwen3-8B on vLLM; the paper says the gain is smaller at batch 64 due to higher GPU utilization (Figure 1; Sec 4.2 (Large Batch Sizes Study))

## Limits the paper states

- The paper has no limitations section. None of the visible text states a limitation of the method itself.
- The paper states that the speedup gain is smaller at batch size 64 because GPU utilization is higher (Sec 4.2).
- Results rely on tree-based decoding being disabled for all methods (Sec 4.1); behaviour with tree verification is not reported.
- EAGLE-3 on Qwen3 uses third-party trained weights, while the other methods use official weights (Sec 4.2).
- Internal inconsistencies: Sec 3.3 names three target layers (l, m, h), while Sec 4.1 says features are extracted from 4 layers. Table 4 and its caption disagree with the Sec 4.3 text (see numbers). Table 3 vs Table 4 numbering for the decay comparison is inconsistent.
- Quality or distribution equivalence is not measured separately; the paper relies on the lossless property of speculative decoding and reports speed and acceptance length only.
- Ablation models are trained for 30k steps (Sec 4.3); the paper does not report variance or seeds.

## Answers to our questions

- 1. Passes over target weights per round; any reduction of target work per accepted token? Not stated as a number. The method does not change the target: Sec 4.1 says it preserves the original target model and exact acceptance rule. The target runs in standard verification. Target hidden states are read once during prefill from the last prompt token's representation (Sec 3.4). No skipped layers, sparsity, lower precision, or partial/periodic verification is described. (Sec 4.1 (Metrics); Sec 3.4)
- 2. Candidates checked per verification pass, and how chosen? The draft is a single chain of K=16 tokens at inference (Sec 4.2), predicted in one drafter pass. Tree decoding is disabled (Sec 4.1), so no tree of candidates is used. The paper does not state a verifier row count per pass. The chain length K is the only candidate set described; there is no selection step. (Sec 4.1 (Implementation Details); Sec 4.2)
- 3. Lossless or approximate; how measured and how much lost? Described as lossless: the paper says PARD-2 preserves the original target model and exact acceptance rule (Sec 4.1), and the conclusion calls it lossless acceleration. No output-quality evaluation is reported. Only speedup and accepted length are measured. (Sec 4.1 (Metrics); Sec 6)
- 4. Drafter size, passes per round, extra parameters, drafting cost vs target? Drafter parameter count: not stated. Architecture: a standalone autoregressive draft model that predicts K tokens in one pass using mask placeholders (the PARD design, Sec 2.2). Extra parameters: a lightweight projection fusing target hidden states into one vector added to the input embeddings (Sec 3.3); its size is not given. Drafting cost relative to the target: not stated, and no drafting-time breakdown is given. (Sec 2.2; Sec 3.3; Sec 4.1)
- 5. Target models, quantization, hardware; any Llama-3.1-8B result or 4-bit target result? Targets: Llama-3.1-8B, Qwen3-8B, Qwen3-14B (target-dependent), and Qwen3-8B/14B/32B (target-independent). Llama-3.1-8B results are present (Table 1). No quantization or 4-bit target is described. Hardware: AMD MI300X for training; NVIDIA A100-40GB for inference (Sec 4.1). (Sec 4.1; Table 1; Table 2)
- 6. Headline gain over strongest baseline, and which baseline? Headline: up to 6.94x speedup on Llama-3.1-8B (HumanEval). The strongest baseline on Llama-3.1-8B in Table 1 is PARD, at 4.00x average (PARD-2 5.19x, so 1.3x; the abstract also gives 1.3x). On Qwen3-8B the strongest baseline is DFlash at 4.61x average (PARD-2 5.81x, about 1.26x, computed). DFlash is not in the Llama table. (Abstract; Table 1)
- 7. Does verification cost grow with tokens verified, or is it a flat cost? Not stated. The paper gives no cost model for verification as a function of tokens. Throughput is reported as measured numbers on vLLM across batch sizes (Figure 1), not a model of verification cost. (Sec 4.2 (Large Batch Sizes Study); Figure 1)

## The repo's earlier statements, checked against the paper

- **partly wrong**: our description of the paper (The page is the work our record describes, but the record's description is incomplete or misleading in places. The abstract says PARD-2 builds on PARD and reweights tokens with Confidence-Adaptive Token (CAT) optimization, consistent with the record's acceptance-length objective. The abstract does not describe 'prefix confidence weighting' in those words, and it states the objective shifts from token accuracy to overall acceptance length, which is compatible with the record's 'consecutive acceptance' note. It also describes a single draft supporting target-dependent and target-independent modes, which the record does not mention. The abstract's headline numbers are GPU-based (vLLM-style lossless acceleration), not stated as GPU-only. The record's 'K=16' and checkpoint name amd/PARD2-Llama-3.1-8B are not on this abstract page. Submitted 9 May 2026 (v1 only).)
- **confirmed**: stronger one-pass drafters, GPU numbers only (One-pass: the drafter predicts K tokens in a single forward pass, built on PARD (Sec 2.2, Sec 3). The paper's evidence is GPU-only: training on AMD MI300X, inference on NVIDIA A100-40GB (Sec 4.1). Its 'stronger' claim is measured against EAGLE-3, DFlash and PARD on its own benchmarks.)
- **confirmed**: explicitly trains toward consecutive acceptance using prefix confidence weighting (CAT (Sec 3.2) weights each token by the cumulative product of target confidences on the preceding prefix (Eq. 10), used as a stop-gradient weight in the loss (Eq. 11). The paper's stated aim is maximizing consecutive token acceptance.)
- **confirmed**: 1-pass K=16 parallel draft, acceptance-length objective (CAT) (Training and inference draft length K=16 (Sec 4.1; Table 6). Single-pass drafting per Sec 2.2. CAT is the acceptance-length-oriented objective (Sec 3.2, Sec 6).)
- **not in the paper**: checkpoint amd/PARD2-Llama-3.1-8B (The paper gives a code link (github.com/AMD-AGI/PARD, Abstract) and does not name a checkpoint or model-hub ID. I did not open the code link, as it was not in the task.)

## What it means for us

PARD-2 is a one-pass parallel chain drafter (K=16, tree decoding off) that leaves the target and exact acceptance rule unchanged, so every round still uses one full verification pass of the target, and the paper gives no basis for a cheaper or fewer-pass target. The paper reports no quantized or 4-bit target, no drafting cost relative to the target, and no model of verification cost versus tokens verified, so its speedups cannot be carried over to a bandwidth-bound accelerator with 64-row trees and a 4-bit target without measurement.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: PARD-2
- As recorded (venue, year): not recorded; memory note says 'AMD'; not recorded; 'AMD'
- Repo says: CLAIMS: 'stronger one-pass drafters, GPU numbers only'. batch1 note: 'explicitly trains toward consecutive acceptance using prefix confidence weighting'. Memory: '1-pass K=16 parallel draft, acceptance-length objective (CAT)'; checkpoint amd/PARD2-Llama-3.1-8B = 1.498B params.
- Repo says: '1-pass K=16 parallel draft, acceptance-length objective (CAT)'; 'Highest-upside UNTESTED lever for Sphinx' (memory). 'explicitly trains toward consecutive acceptance using prefix confidence weighting' (batch1).
- Numbers the repo attributes to it (unverified): Memory: 'Llama-3.1-8B HumanEval tau 9.19 / 6.94x vs EAGLE-3 4.55 / 3.34x; Qwen3-8B avg tau 6.98'
- Numbers the repo attributes to it (unverified): 'amd/PARD2-Llama-3.1-8B = 1.498B params (Llama-3.2-1B base). Llama-3.1-8B HumanEval tau 9.19 / 6.94x vs EAGLE-3 4.55 / 3.34x; Qwen3-8B avg tau 6.98' (memory).
- How the repo got this: Memory: 'MT-Bench tau not extracted'; 'Web survey 2026-10-08'. CLAIMS section D: found by web search, 'verify each before citing'.
- How the repo got this: 'Web survey 2026-10-08'; 'MT-Bench tau not extracted'. No full-read statement.

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-frontier-survey-2026-10-08.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-quant-hw-directions-2026-09-23.md
- CLAIMS.md
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2605.08632 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2605.08632v1 (read in two parts: characters 0-39956, then from offset 39956 to the end); a second reader confirmed 12 of 12 numbers; sections seen: Full text read. Headings in order: Abstract; 1 Introduction; 2 Preliminaries (2.1 Speculative Decoding, 2.2 Parallel Draft Models); 3 Method (3.1 Observation, 3.2 Confidence-Adaptive Token Optimization Strategy, 3.3 PARD-2 Training, 3.4 Dual-mode inference); 4 Experiments (4.1 Experimental Setup, 4.2 Experimental Results, 4.3 Ablation Studies); 5 Related Work; 6 Conclusion; References; Appendix A (Table 6). The first read was cut at character 39956, in the last row of Table 5; the second read began there. One cell is split across the cut ("2." then "86"), so the last Table 5 row's MT-Bench speedup is reassembled as 2.86 (inferred from the split). Note: the model-written summary attached to the first fetch said Sections 1-4 and the abstract were missing. That is wrong: the verbatim text contains them. Figure 1 and Figure 2 are referenced, but their numeric content is not in the text. Page ends with LaTeXML boilerplate.
- 2026-12-11: arXiv returned this title for 2605.08632 (lab/fetch.py); nothing was read.
