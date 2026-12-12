---
key: deepseek-v4-tree-adaptation
title: Adapting Tree-Structured Speculative Decoding to DeepSeek-V4 for Efficient Inference
authors: Changxu Liu, Zhaogeng Li
year: 2026
id: arXiv:2609.24698
url: https://arxiv.org/abs/2609.24698
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: rows, quantization
one_line: The paper adapts tree-structured speculative decoding to DeepSeek-V4-Flash by keeping branch-level verification and compressed-state updates consistent.
---

## What it does

The paper adapts tree-structured speculation (EAGLE/MTP-style drafting) to DeepSeek-V4-Flash, whose CSA/HCA attention compresses context online across positions. A draft step expands the accepted prefix into a tree, pruned to a verification-token budget D. One target pass then verifies all tree tokens with branch-aware causal masking, so each candidate attends only to the accepted context and its own ancestors. Because compressed states diverge across branches, speculative branch states are kept in a scratch pad (Sec. 4.2) and not written to the persistent cache. After verification, only the accepted path's token, KV and CSA/HCA states are committed (Sec. 4.1, 4.4). Optimizations include skipping refresh when there is one chain or the accepted chain is already cached, delaying C128 cache writes, and device-side metadata (Sec. 4.3). Reported gains come from more accepted tokens per verification round at the same budget, minus the tree's bookkeeping overhead.

## Setup

Target: DeepSeek-V4-Flash only (Sec. 5.1). Draft: an EAGLE/MTP-style drafting component; its size, architecture and parameter count are not stated. Precision or quantization of target and draft: not stated anywhere. Hardware: "eight-GPU NVIDIA machine" (Sec. 5.1); GPU model not named. Serving stack: SGLang, integrated into its existing speculative pipeline (Sec. 4.4). Baseline: linear speculation (top-k=1) at the same verification budget D (Sec. 5.1). Budgets D=5 to 8; batch sizes 1 to 64; datasets GSM8K, MBPP, ShareGPT. Configurations are named "draft steps / top-k / budget", e.g. s4_k2_d5. No comparison to EAGLE-3, DSpark or other external methods was measured; DSpark appears only in Sec. 6 as a complementary idea.

## Numbers

- 2.842 (linear, s7_k1_d8) vs 3.406 (tree, s5_k2_d8): Accepted length, GSM8K, D=8, DeepSeek-V4-Flash; tree vs matched-budget linear (Table 1, Section 5.2)
- 2.393 (linear, s7_k1_d8) vs 2.839 (tree, s5_k2_d8): Accepted length, ShareGPT, D=8, tree vs matched-budget linear (Table 1, Section 5.2)
- +11.0% (D=5), +14.4% (D=6), +17.1% (D=7), +18.6% (D=8): Relative gain in accepted length of tree over matched linear, averaged over batch sizes and datasets (Section 5.2, item 1 (Figure 3 shows the plotted values; I did not read them))
- up to about 18.5%: Decode throughput of tree over matched linear (peak; s3_k2_d6 at bs=4 on ShareGPT) (Section 5.3, item 4; Section 7; Abstract)
- +3 to 5% (D=5), +8 to 9% (D=6), about +9 to 10% (D=7 and D=8): Average decode-throughput gain of tree over linear, by budget (Section 5.3, item 1)
- +13% (s3_k2), +9% (s4_k2), +4% (s5_k2): Average throughput gain at D=6, by draft-step configuration (fewer steps gave more gain) (Section 5.3, item 2)
- +8% (bs=1), +11% (bs=4), +7% (bs=64): Throughput gain at D=6 by batch size (inverted-U) (Section 5.3, item 3)
- less than 0.04: Variation in accepted length from bs=1 to bs=64 for a fixed configuration and dataset (Table 1 caption; Section 5.2, item 2)
- within about 2%: Difference in accepted length between shallow-wide and deep-narrow configurations at fixed budget (e.g. s3_k2, s4_k2, s5_k2 at D=6) (Section 5.2, item 3)
- D=5 to 8; batch 1 to 64: Verification budgets (verified tokens per round) and batch sizes measured (Section 5.1)
- 2.836 (linear) vs 3.135 (tree, s3_k2_d5): Accepted length, GSM8K, D=5 (Table 1, Section 5.2)
- 2.669 (linear) vs 3.044 (tree, s4_k2_d6): Accepted length, MBPP, D=6 (Table 1, Section 5.2)

## Limits the paper states

- The paper has no dedicated limitations section. Limits come from the discussion and body: the general-purpose multi-GPU setup is "not tuned for high-concurrency serving", which adds fluctuation at large batch sizes (Sec. 5.3, item 3).
- Absolute accepted-length values depend on hardware, model and draft quality, so the paper leans on trends rather than absolute numbers (Sec. 5.1).
- Only DeepSeek-V4-Flash was tested. Results are on one model family, and the paper says it is not evaluating other targets.
- The gain is tied to the budget: beyond D of about 6 to 7, throughput plateaus while accepted length keeps rising (Sec. 5.3, Sec. 6). Too shallow a tree hurts acceptance, and the best depth depends on draft strength (Sec. 5.3, Sec. 6).
- Tree pruning uses only accumulated scores; branch depth and inter-candidate dependencies are not used (Sec. 6, Adaptive Tree Shaping).
- Overhead grows with cross-branch state divergence and is largest under compressed attention such as CSA (Sec. 6). The paper says dynamic tree shapes conflict with CUDA Graph replay and preallocated memory (Sec. 3.3, 4.3). Hardware-aware budget tuning is outside its scope (Sec. 3.3).
- No output-quality or losslessness evaluation is reported; only accepted length and throughput are measured (Sec. 5.1).

## Answers to our questions

- 1. Passes over target weights per round; does it reduce target work per accepted token? One round is one speculative forward with three stages: draft extend, draft decode, and target verify (one target verification pass per round; Sec. 4.1, 4.4). Target work per accepted token is not reduced by any mechanism the paper describes: no layer skipping, sparsity, lower precision, or partial or periodic verification. The paper's only stated mechanism is more accepted tokens per verification round, which amortizes target passes (Sec. 5.3, item 3, at small batch sizes). It also describes cache-side savings: skipped refreshes and delayed C128 writes (Sec. 4.3). These reduce cache traffic, not target passes. (Sec. 1 (paragraph on accepted tokens per cycle), Sec. 4.1, Sec. 4.3, Sec. 5.3 item 3)
- 2. How many candidate tokens does one verification pass check, and how are they chosen? The number of verified tokens equals the budget D, which the paper sweeps from 5 to 8. The draft tree is built from top-k branching over a set number of draft steps, then pruned to keep the most promising nodes within the budget (Sec. 2.1). Pruning uses accumulated scores only (Sec. 6). Configurations are named draft steps / top-k / budget, e.g. s4_k2_d5 (Sec. 5.1). Linear and tree configurations at the same D verify the same number of tokens. (Sec. 2.1 (budget-aware pruning), Sec. 4.1, Sec. 5.1, Sec. 6 (Adaptive Tree Shaping))
- 3. Is the output identical to the target's greedy or sampled output (lossless), or approximate? Not stated. The paper measures accepted length and decode throughput only. It gives no acceptance rule (greedy or sampling), no output-equivalence check, and no quality metric. The verification is described as target-model causal verification (Sec. 3.1, 4.1). (Sec. 5.1 (metrics); not stated elsewhere)
- 4. Drafter size, passes per round, extra parameters, and drafting cost relative to the target. Not stated. The drafter is described only as a lightweight EAGLE/MTP-style component (Sec. 2.1, 2.2). Its size, parameter count, and extra parameters are not given. The paper says draft extend and draft decode are serial steps, and its throughput analysis attributes the gain from fewer steps to fewer serial draft forward passes (Sec. 5.3, item 2). Drafting cost relative to the target is not quantified. (Sec. 2.1, Sec. 4.1, Sec. 5.3 item 2)
- 5. Which target models, quantization formats and hardware were measured? Any result on Llama-3.1-8B or a 4-bit target? Target: DeepSeek-V4-Flash only. Quantization: not stated. Hardware: an eight-GPU NVIDIA machine (GPU model not named). Serving stack: SGLang. No Llama-3.1-8B result and no 4-bit result appear anywhere in the paper. DeepSeek-V4.1-Flash is mentioned only as a later model with the same compression path, not evaluated (Sec. 6). (Sec. 4.4, Sec. 5.1, Sec. 6 (Tree-Verify Side paragraph))
- 6. Headline gain over its strongest baseline, and which baseline is that? Headline: up to about 18.5% decode throughput over linear speculation (top-k=1) at the same budget, peak at s3_k2_d6, bs=4, ShareGPT. Accepted length gain at D=8 is +18.6% relative. The baseline is matched-budget linear speculation, the only baseline measured. The paper does not compare against EAGLE-3, DSpark, or any other external method, so there is no 'strongest baseline' in the external sense. (Abstract; Sec. 5.2 item 1; Sec. 5.3 item 4; Sec. 7)
- 7. Does the paper say how verification cost grows with the number of tokens verified at once, or does it treat verification as one flat cost? It does not treat verification as flat, but gives no measured cost curve. Sec. 2.1 says an excessively large verification set increases arithmetic work and can shift target verification from memory-bound to compute-bound. Sec. 3.3 says the budget must stay bounded so extra candidates do not add disproportionate computation. Sec. 5.3 attributes the batch-size pattern to this shift. The overhead that grows with branch count is described qualitatively (Sec. 6), and the throughput-versus-budget numbers are the only quantitative evidence (Sec. 5.3). (Sec. 2.1, Sec. 3.3, Sec. 5.3 item 3, Sec. 6)

## The repo's earlier statements, checked against the paper

- **confirmed**: DeepSeek-V4 tree adaptation [outside assigned sources] (The paper is titled "Adapting Tree-Structured Speculative Decoding to DeepSeek-V4 for Efficient Inference" (arXiv:2609.24698v1) and covers tree speculation on DeepSeek-V4-Flash.)
- **confirmed**: DeepSeek-V4 tree adaptat: 'Branch-aware verification, temporary compressed-state isolation, and accepted-path refresh for tree speculation with compressed attention.' (The three mechanisms match. The paper's Abstract names them as "branch-aware causal verification, temporary state isolation, and accepted-path state refresh", and the compressed-attention context is CSA/HCA. Wording differs slightly: the paper does not use the phrase 'compressed-state isolation', but Sec. 4.2 describes isolated compression states for each candidate chain, so the meaning holds.)

## What it means for us

The paper's target-side mechanism is one verification pass per round over a budget of 5 to 8 tree tokens, on DeepSeek-V4-Flash in SGLang. It reports accepted-length gains of about 11 to 19% over matched linear speculation (D=5 to 8) and throughput gains up to about 18.5%, with throughput plateauing past D of about 6 to 7. Nothing here covers rows near 64, 4-bit weights, drafting cost, or a losslessness check, so none of those carry over to the group's hardware without their own measurement.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: DeepSeek-V4 tree adaptation [outside assigned sources]; DeepSeek-V4 tree adaptation
- As recorded (venue, year): not recorded
- Repo says: 'Branch-aware verification, temporary compressed-state isolation, and accepted-path refresh for tree speculation with compressed attention.'
- Repo says: 'Branch-specific compressed states and accepted-path refresh' (follow-up); 'Branch-aware verification, temporary compressed-state isolation, and accepted-path refresh for tree speculation with compressed attention' (Part 6).
- How the repo got this: part6: 'The linked primary pages were checked'.
- How the repo got this: File-level only: 'The searches did not identify an exact match' (follow-up); 'The linked primary pages were checked' (Part 6). No full-read statement.

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_novelty_brief_2026-09-23.md
- docs/sd_quant_hardware_novelty_followup_2026-09-23.md
- research2/specmquant_20260929/briefing/briefing.html
- research2/specmquant_20260929/briefing/briefing.md
- research2/specmquant_20260929/briefing/part6_related_work.html
- research2/specmquant_20260929/briefing/part6_related_work.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2609.24698 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2609.24698v1 (read in two parts: the first fetch stopped at character 39956 of 58897; a second fetch with offset 39956 returned the remainder verbatim); a second reader confirmed 12 of 12 numbers; sections seen: Read in full, verbatim, across both fetches: Abstract; 1 Introduction; 2 Background (2.1 Linear and Tree-Structured Speculative Decoding; 2.2 DeepSeek-V4 Inference Architecture); 3 Challenges (3.1 Branch-Aware Causal Verification and Isolation; 3.2 Compressed-State Consistency and Accepted-Path Refresh; 3.3 Execution Overhead and Optimized-Inference Compatibility); 4 Our Approach (4.1 Three-Stage Speculative Forward; 4.2 Temporary Branch States and Compressed-State Handling; 4.3 Performance Optimization; 4.4 Integration into SGLang); 5 Experiments (5.1 Setup and Metrics; 5.2 Accepted Length, with Table 1; 5.3 Decode Throughput); 6 Discussion and Future Work (four unnumbered subsections); 7 Conclusion; References [1]-[13]. Nothing was left unread. The first fetch's model-generated summary wrongly said Sections 1-5 were absent; I used the verbatim text instead. Figures 1-4 are images; I read only their captions and the text describing them, not the plotted values. Author line as printed on the page: Changxu Liu (Baige AI Team, Baidu Inc.; Fudan University) and Zhaogeng Li.
- 2026-12-11: arXiv returned this title for 2609.24698 (lab/fetch.py); nothing was read.
