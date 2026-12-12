---
key: adaptivespec
title: Margins, Not Windows: Training-Free Per-Step Lossy Speculative Decoding
authors: Oszkár Urbán, Young D. Kwon, Stylianos I. Venieris et al.
year: 2026
id: arXiv:2609.02897
url: https://arxiv.org/abs/2609.02897
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: acceptance
one_line: Proposes AdaptiveSpec, a training-free speculative decoding method that accepts near-miss draft tokens by a target probability-ratio margin and adapts the draft tree per step.
---

## What it does

AdaptiveSpec is a training-free change to EAGLE-3 with two per-step adaptations. Verify side: at the first mismatch position, a drafted token is promoted (accepted) when the ratio of the target's probability on the draft token to the target's top-1 probability is at least a threshold kappa (Eq. 1, Sec. 3.2; kappa = 0.2 in all lossy results, Table 1). Draft side: a Draft Confidence Score, DCS = p_draft(top1) x RAR (rolling acceptance rate, EMA alpha = 0.3), divided by d (d = 0.5 in the chosen setting) and saturated at 1, selects per step an EAGLE-3 triplet (n_steps, top-k, ndt) by interpolating between (3,4,4) and (7,1,8) (Sec. 3.3). Confident steps get a deep, narrow chain; uncertain steps get a wide, shallow tree. Because the triplets span different total node counts, the paper says draft compute shrinks on weak-draft steps. A circuit breaker reverts to the starting shape after five consecutive zero-accept steps. Each triplet's CUDA graph is pre-captured at startup and swapped in during decoding (Sec. 3.3). The paper says the margin rule reads only target probabilities the verify pass already computes, with no lookahead and no trained module (Sec. 3.2, 3.4). Nothing in the seen text reduces the target's own per-pass cost; the gains come from more accepted tokens per pass and from tree shape.

## Setup

Targets, each paired with a public EAGLE-3 drafter (Sec. 4.1; pairings in Appendix A, which was not read verbatim): Llama-3.1-8B-Instruct, DeepSeek-R1-Distill-Llama-8B, Qwen3-8B. Precision/quantization: not stated in the text read (summary also reports none). Hardware: single NVIDIA A100 80 GB, batch size 1, greedy decoding T=0 for main results (Sec. 4.1). Serving stack: SGLang, benchmarked with the SpecForge framework (Sec. 4.1). Baselines (Sec. 4.1): vanilla autoregressive decoding (speedup reference); EAGLE-3 static lossless with (3,1,4); a re-implemented TALON (dynamic tree, lossless); a re-implemented FLy (lossy, static tree, window reduced from w=6 to w=3). The authors state TALON and FLy are not supported in SGLang, so they re-implemented both. Datasets: GSM8K, MATH-500, HumanEval.

## Numbers

- 2.82x vs 1.81x (+56%), accuracy recovery 103%: Speedup over vanilla AR, AdaptiveSpec Combined vs EAGLE-3 (3,1,4), Llama-3.1-8B, HumanEval, greedy batch 1; the paper's headline peak (Table 1; Sec. 4.2)
- 2.43x (tau 4.32, 94% recovery) vs EAGLE-3 1.93x (tau 2.83) and FLy 2.17x (tau 4.06, 95%): Llama-3.1-8B, GSM8K: Combined vs EAGLE-3 and vs FLy, the strongest single baseline in that cell (Table 1)
- 3.20x vs EAGLE-3 2.28x; FLy 3.07x: DeepSeek-R1-Distill-Llama-8B, GSM8K: Combined vs EAGLE-3 and vs FLy (Table 1)
- 2.97x vs EAGLE-3 2.15x (tau 5.01 vs 3.02): DeepSeek-R1-Distill-Llama-8B, MATH-500: Combined vs EAGLE-3 (Table 1)
- 1.74x vs EAGLE-3 1.56x, accuracy recovery 82%: Qwen3-8B, MATH-500: Combined; one of the lower-recovery lossy cells (Table 1)
- 1.95x vs EAGLE-3 1.68x (tau 3.17 vs 2.39), recovery 99%: Qwen3-8B, GSM8K: Combined vs EAGLE-3 (Table 1)
- Average over 3 tasks: Llama 2.47x vs 1.71x; Qwen3 1.84x vs 1.58x; DeepSeek 2.97x vs 2.16x (text gives +44%, +16%, +38%): Per-model averages, Combined vs EAGLE-3 (Sec. 4.2 (Combined paragraph))
- Strict averages: EAGLE-3 1.82x (tau 2.59) to Dynamic-only 2.21x (tau 3.61), +21.4%, 100% recovery; Lossy-only 2.10x (tau 3.78), 93% recovery; Combined 2.42x (tau 4.08), 95% recovery: 2x2 ablation averaged over GSM8K, MATH-500 and HumanEval, static vs dynamic tree and strict vs lossy verification (Table 2; Sec. 4.3)
- Llama-3.1-8B, Dynamic strict: 2.23x, tau 3.69; Static strict 1.71x, tau 2.49: Effect of tree shaping alone on Llama, averaged over three tasks (Table 2)
- Qwen3-8B, Lossy-only (static tree) MATH-500: 1.34x, 82% recovery; FLy 1.26x, 82%: Lossy-only vs FLy on the weakest recovery cell for Qwen3 (Table 1)
- FLy window w=3 (original w=6), about 40% of draft depth: Implementation choice for the FLy re-implementation (Sec. 4.1 (Implementation details))
- Llama-3.1-8B at T=1: AdaptiveSpec leads EAGLE-3 by +16% (GSM8K), +41% (MATH-500), +17% (HumanEval); GSM8K 1.91x vs 1.65x: Temperature 1 result; the lead numbers come from the summary, the GSM8K pair from the summary of Appendix E (Sec. 4.3 and Table 10, App. E (summary-only, not read verbatim))

## Not confirmed

A second reading could not find these on the page. Do not quote them.

- Combined vs strongest baseline per model (average of 3 tasks): Llama 2.47x vs FLy 2.20x; Qwen3 1.84x vs TALON 1.60x; DeepSeek 2.97x vs FLy 2.65x: Gap to the strongest baseline (computed by this reader from Table 1 cell values; the paper gives only the EAGLE-3 comparison as headline) (Table 1 (computed))

## Limits the paper states

- Stated in the text read verbatim: the authors say the lookahead window of FLy is structurally incompatible with EAGLE-3 because its accepted length is short compared with the long chains FLy assumes (Sec. 2 and 4.1). Verbatim, they report that accuracy recovery is below 100% for lossy rows (82-96% in Table 1 for lossy configurations) and that the threshold kappa trades throughput for recovery (Table 1 caption; Sec. 4.2). Verbatim, the authors note that TALON and FLy had to be re-implemented on SGLang and that FLy's window was changed to w=3 (Sec. 4.1).
- Summary-only (Sec. 7 Limitations, not read verbatim): the margin rule does not preserve the target distribution in the formal sense of Leviathan et al.; accuracy retention is empirical and may vary on tasks not evaluated; only the EAGLE-3 drafter was tested, with diffusion drafters such as DFlash and DDTree not evaluated.
- Summary-only (App. D, not read verbatim): batch size 16, EAGLE-3 is ahead on MATH-500 from batch 4 upward and marginally ahead on GSM8K and MATH-500 for Qwen3-8B, so the gain is not uniform across batch sizes.

## Answers to our questions

- 1. Passes over target weights per round; does the method reduce target work per accepted token? Each round is one EAGLE-3 draft plus one target verification pass (Sec. 2). The method does not skip layers, sparsify, lower precision, or verify periodically; it still uses one target pass per round. The gain is more accepted tokens per pass (tau up to 4.32 vs 2.83 on Llama GSM8K, Table 1). The paper also says draft compute can shrink on weak-draft steps (Sec. 3.3). (Sec. 2 (Speculative decoding); Sec. 3.3; Table 1)
- 2. How many candidate tokens does one verification pass check, and how are they chosen? The verify-time token budget ndt ranges over the EAGLE-3 triplet range (3,4,4) to (7,1,8), so ndt is 4 to 8 tokens per step. The triplet is picked per step from DCS = p_draft(top1) x RAR, divided by d = 0.5 and saturated at 1 (Eq. 2, Sec. 3.3). The baseline EAGLE-3 uses (3,1,4). The paper does not give an average verified-token count per step. (Sec. 3.3; Sec. 4.1 (Baselines); Table 6 (App. C, summary-only for the d search))
- 3. Is output identical to target output, or approximate? How is quality measured and how much is lost? Approximate (lossy). A mismatched draft token is accepted when p_target(draft)/p_target(top1) >= kappa, kappa = 0.2 in all lossy results (Eq. 1, Sec. 3.2; Table 1). Quality is measured as task accuracy retained relative to lossless EAGLE-3 (3,1,4) on GSM8K, MATH-500 and HumanEval. Retention for AdaptiveSpec Combined in Table 1 ranges from 82% (Qwen3 MATH-500) to 103% (Llama HumanEval); the averages are 94-96% (Abstract, Sec. 4.2 and Table 2). The summary-only section states the scheme is not formally distribution-preserving. (Sec. 3.2; Sec. 4.1 (Metrics); Table 1; Table 2; Abstract)
- 4. Drafter size, passes per round, extra parameters, and drafting cost relative to the target? The drafter is the public EAGLE-3 draft for each target (Sec. 4.1, Appendix A). The method adds no trained module and no new parameters, and the policy uses signals the decode loop already produces (Sec. 3.4). Drafter size, parameter count, and drafting cost in ms or as a fraction of the target are not stated in the text read. Per-triplet CUDA graphs are pre-captured at startup (Sec. 3.3). (Sec. 3.3; Sec. 3.4; Sec. 4.1; Appendix A (not read verbatim))
- 5. Which target models, quantization formats and hardware were measured? Any Llama-3.1-8B or 4-bit result? Targets: Llama-3.1-8B-Instruct, DeepSeek-R1-Distill-Llama-8B, Qwen3-8B (all 8B). Hardware: one NVIDIA A100 80 GB. Quantization: none stated in the text read; no 4-bit target result was seen. Llama-3.1-8B results are in Table 1 and Table 2 (bf16 or other precision not stated). (Sec. 4.1 (Models; Evaluation); Table 1; Table 2)
- 6. Headline gain over its strongest baseline, and which baseline is it? The headline is up to +56% over EAGLE-3 (Llama HumanEval, 2.82x vs 1.81x) and 16-45% average per target model (Sec. 4.2; intro contribution 3). The paper frames gains against EAGLE-3, not the strongest baseline. Computed by this reader from Table 1: per-model averages of Combined vs the best baseline are 2.47x vs FLy 2.20x (Llama), 1.84x vs TALON 1.60x (Qwen3), and 2.97x vs FLy 2.65x (DeepSeek). Strongest baseline varies by model. (Sec. 4.2; Table 1; intro contribution 3 (the average-vs-baseline figures are this reader's computation))
- 7. Does the paper say how verification cost grows with tokens verified, or treat verification as one flat cost? Not stated in the text read. The paper does not give a verify-cost model or per-token verify latency. It states the triplet controls per-step compute (Sec. 2), and it ties larger trees to pre-captured CUDA graphs per triplet (Sec. 3.3). The per-step cost model is left implicit. (Sec. 2; Sec. 3.3; no cost model in the text read)

## The repo's earlier statements, checked against the paper

- **confirmed**: AdaptiveSpec accepts near-misses using a target probability ratio. (Eq. 1 (Sec. 3.2) defines margin(j) = p_target(draft_j) / p_target(top1_j) at the first mismatch position and accepts the draft token when margin >= kappa (kappa = 0.2 in Table 1). Caveat: the summary-only text says the page gives no probability-ratio formula; that is wrong, since Eq. 1 is in the verbatim text. The paper calls the rule lossy, not distribution-preserving, and the summary says the same (Sec. 7, summary-only).)

## What it means for us

["The paper's verify step is still one target pass per round; AdaptiveSpec does not cut target weight traffic per pass or per round, and it does not touch precision. Its gain is more accepted tokens per pass (for example tau 4.32 vs 2.83 on Llama GSM8K) at a 94% accuracy-retention cost on that cell (Table 1).","The acceptance rule needs only the target's probabilities at the first mismatch position, which the verify pass already computes, so it adds no target passes. Its tree policy uses EAGLE-3 triplets with 4 to 8 verify tokens per step, well under the 64-row range the group cites. The paper reports no quantized target, no hardware other than one A100 in bf16-class settings, and no verify-cost model, so these numbers do not transfer directly to the group's setup."]

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: AdaptiveSpec
- As recorded (venue, year): not recorded
- Repo says: 'AdaptiveSpec accepts near-misses using a target probability ratio.'
- How the repo got this: no per-paper statement (Nov 30 update header only)

## Cited in

- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2609.02897 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2609.02897v2; a second reader confirmed 12 of 13 numbers; sections seen: Read verbatim, in order: Abstract; 1 Introduction; 2 Related work (Speculative decoding; Adaptive draft trees; Lossy verification); 3 Method (Problem formulation; 3.1 Overview; 3.2 Margin-based lossy verification; 3.3 Dynamic draft tree-shaping; 3.4 AdaptiveSpec); 4 Experiments (4.1 Setup: Models, Evaluation, Metrics, Baselines, Implementation details; 4.2 Main results with its three sub-findings and Table 1; 4.3 Ablation study with Table 2, then Hyperparameter search up to "gives the"). The page was cut off there (39,956 of 81,062 characters). Everything after that point comes only from a model-extracted summary, not verbatim text: rest of 4.3 (batch size, T=1, run variance), 4.4, 5 Conclusion, 6 Future work, 7 Limitations, references, Appendices A-G. Note: that summary says the page starts mid-Section 4 and lacks the Abstract, Introduction, Method and 4.1; the verbatim text shows those sections are present, so the summary's coverage claim is wrong. Numbers and claims below cite verbatim sections unless marked as summary-only.
- 2026-12-11: arXiv returned this title for 2609.02897 (lab/fetch.py); nothing was read.
