---
key: sparse-verification
title: Accelerate Speculative Decoding with Sparse Computation in Verification
authors: Jikai Wang, Jianchao Tan, Yuxuan Hu et al.
year: 2025
id: arXiv:2512.21911
url: https://arxiv.org/abs/2512.21911
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: verification
one_line: This paper sparsifies attention, feed-forward and MoE computation during the verification step of speculative decoding to reduce its cost without retraining.
---

## What it does

The method sparsifies the target model's verification pass only, at inference time, with no retraining and no architecture change. For attention, it splits the KV cache into blocks per KV head, scores each block with the query of the first draft token (Eq. 5), keeps the top-N blocks plus the first and last blocks, and uses those blocks for every draft token; a piecewise budget (Eq. 6) skips eviction below a length threshold L0 and then scales the retained blocks with a sparsity coefficient rho. Inter-layer reuse computes a Jaccard similarity of block masks between adjacent layers on calibration data, runs retrieval only on K anchor layers, and reuses the nearest preceding anchor's blocks elsewhere (Eq. 7-9). For FFN, channels whose activation magnitude is below a threshold tau are dropped from the up and down projections (Eq. 12-14). For MoE, a token may skip up to m of its k routed experts, using calibration-derived thresholds (Eq. 15-16). The paper's stated mechanism is fewer multiplications and FLOPs per verification pass (Table 1 gives FLOP formulas with sparsity terms); it does not report measured latency or throughput in the text I read. The hybrid in 4.4 combines attention, FFN and MoE sparsity.

## Setup

Target and draft by experiment. 4.1 (sparse attention): target Llama3.1-8B-Instruct, EAGLE-3 drafter, tree-structured drafts with 60 candidate tokens, LongBench tasks GovReport, 2WikiMQA, HotpotQA, LCC and RepoBench-P, rho = 0.1, L0 in {1K, 2K, 4K}, run on 8 NVIDIA H800-80G GPUs. 4.2 (sparse FFN): target Qwen3-30B-A3B, EAGLE-3 drafter, datasets GovReport, 2WikiMQA, HotpotQA, GSM8K, MATH, CollegeMath (LCC and RepoBench-P dropped because the model "performs poorly on code"), tau in {0.01, 0.05, 0.1}. 4.3 (sparse MoE): target DeepSeek-R1 (8 experts per token), MTP heads as the draft, draft length 4, skip budget m in {2, 3, 4}, same datasets as 4.2. 4.4 (hybrid): DeepSeek-R1 with MTP, L0 = 4K, 30 of 61 layers as anchors, tau = 0.05, m = 3. Precision or quantization: not stated anywhere I read. Serving stack: not stated. Hardware: stated only for 4.1. Baselines: the comparison is against "Strict", which the paper defines as standard speculative decoding with full-attention, strict verification; no other sparse-verification method is compared. Metrics: ROUGE, F1, accuracy, edit similarity, and mean acceptance length alpha.

## Numbers

- Strict GovReport ROUGE 34.18 (sa 0); SA at L0=4K 33.50 at sa 0.34; SA at L0=2K 31.86 at sa 0.60; SA at L0=1K 30.62 at sa 0.75: Llama3.1-8B-Instruct, EAGLE-3 tree with 60 candidates, sparse attention vs strict verification, GovReport ROUGE. Sparse attention has no measured speedup here; sa is the attention sparsity (Table 2, Section 4.1)
- Strict 2WikiMQA F1 39.20; SA L0=4K 39.32 at sa 0.39; SA L0=1K 38.86 at sa 0.77: Llama3.1-8B-Instruct, sparse attention vs strict, 2WikiMQA F1 (Table 2, Section 4.1)
- Strict LCC edit similarity 54.24; SA L0=4K 55.10 at sa 0.41; Strict RepoBench-P 21.76; SA L0=4K 22.23 at sa 0.45: Llama3.1-8B-Instruct, sparse attention vs strict, code tasks (edit similarity) (Table 2, Section 4.1)
- ROUGE/F1 drops typically within 0.3-1.0 points at moderate sparsity (L0=4K): Sparse attention vs strict verification, Llama3.1-8B-Instruct, LongBench (author's wording of the Table 2 gap) (Section 4.1 text)
- Strict GovReport ROUGE 32.67; SFFN tau=0.1 gives 33.51 at sf = 0.64; Strict GSM8K accuracy 90.0; SFFN tau=0.1 gives 91.0: Qwen3-30B-A3B, EAGLE-3, sparse FFN vs strict verification (sf = mean FFN sparsity) (Table 3, Section 4.2)
- Strict Math accuracy 65.6; SFFN tau=0.1 gives 63.6; Strict CollegeMath 23.8; SFFN tau=0.1 gives 24.8: Qwen3-30B-A3B, sparse FFN vs strict verification, math tasks (Table 3, Section 4.2)
- Up to nearly two-thirds of FFN activations pruned, with no systematic degradation: Sparse FFN on Qwen3-30B-A3B, across datasets (paper's wording) (Section 4.2 text)
- Strict GSM8K 98.0; SMoE m=2 (se = 0.11) 98.0; m=3 (se = 0.16) 97.0; m=4 (se = 0.22) 95.0; Strict CollegeMath 58.0; m=4 gives 52.0: DeepSeek-R1, sparse MoE expert skipping vs strict verification (se = mean sparsity of activated experts) (Table 4, Section 4.3)
- Strict mean acceptance length alpha: GSM8K 2.84, CollegeMath 2.89; Hybrid: GSM8K 2.81, CollegeMath 2.89. Hybrid CollegeMath accuracy 58.0 to 53.0: DeepSeek-R1 with MTP, draft length 4, hybrid of 3 sparsities (attention L0=4K, FFN tau=0.05, MoE m=3) vs strict (Table 5, Section 4.4)
- Strict alpha: GovReport 2.44, 2WikiMQA 2.71, HotpotQA 2.67; Hybrid: 2.42, 2.70, 2.66: DeepSeek-R1 with MTP, hybrid vs strict mean acceptance length on long-context QA and summarization (Table 5, Section 4.4)
- Average overlap of retrieved KV blocks between tokens in the same step exceeds 0.8 in most layers: Llama3.1-8B, tree draft with 60 tokens, block-retrieval overlap across draft tokens (Section 2.2 text and Figure 2 (image, values not visible))
- Full attention FLOPs 6BTd^2 + 4BT^2d vs sparse attention 6BTd^2 + 4B(1-s_a)T^2d; dense FFN 6BTd*d_f vs sparse FFN 2BTd*d_f(3-2s_f); MoE 4BTkd*d_e + 2BTdE vs sparse MoE 4BT(1-s_e)kd*d_e + 2BTdE: Analytic FLOPs per module with sparsity terms (T is sequence length, not number of draft tokens) (Table 1, Section 1)
- Section 3.2 says verification time does not grow noticeably with KV cache length below threshold L0 (observation, no number given): Verification cost vs cache length (observation) (Section 3.2 text)
- Anchor layers: 30 of 61 DeepSeek-R1 layers: Inter-layer retrieval reuse setting in the hybrid run (Section 4.4 text)

## Limits the paper states

- The paper says sparsifying the target during verification 'introduces distributional shifts' between draft and target, which can lower token acceptance; it calls the acceptance-length reduction 'consistent but negligible' (Section 4.5).
- Inter-layer reuse 'introduces mild information loss' on QA datasets (Section 4.1).
- Expert skipping at m=4 degrades performance, 'particularly on math-heavy tasks' (Section 4.3).
- Math tasks are more sensitive than summarization or QA; CollegeMath drops in the hybrid (Section 4.4).
- The sparsity dimensions are 'not strictly independent'; hybrid results do not improve monotonically (Section 4.4).
- The Conclusion's only stated caveat is the need for 'careful control of acceptance behavior', with 'only a moderate impact on acceptance length under appropriate sparsity levels'.
- Not stated by the paper but relevant to us: no measured latency or throughput appears in the visible text; all efficiency evidence is FLOP formulas (Table 1). No quantized target, no 4-bit result, and no hardware beyond 8x H800 for Section 4.1.

## Answers to our questions

- Q1: passes over target weights per round, and does it reduce target work per accepted token? The number of target passes per round is not stated; the method does not reduce the number of passes. It reduces the work inside one verification pass: sparse attention over blocks, FFN channel skipping, and expert skipping, plus reuse of block selection across layers (Sections 3.1-3.5). It is not partial or periodic verification, and no lower-precision method is described. The savings are counted as FLOPs (Table 1), not as bytes read from memory, so the paper does not show whether weight traffic falls. Per accepted token, the paper reports acceptance length only (Tables 2 and 5), not a per-token cost. (Sections 3.1-3.5, Table 1, Section 4.5)
- Q2: how many candidate tokens per verification pass, and how are they chosen? Tree-structured drafts with 60 candidate tokens (Section 2.2 analysis and Section 4.1 setup), verified in parallel. The paper does not describe how its own tree is built beyond naming EAGLE-3 as the drafter (Sections 4.1-4.2). In Section 4.3-4.4 the draft is MTP with draft length 4. For sparse attention, the first draft token's query selects the KV blocks, and the other draft tokens reuse that selection (Section 3.1, Section 2.2). (Section 2.2, Section 3.1, Sections 4.1-4.4)
- Q3: lossless, or approximate; how is quality measured and how much is lost? Approximate, not lossless. The method changes the target's computation, and the paper says this introduces distributional shifts that can lower acceptance (Section 4.5). Quality is measured against the 'Strict' baseline (standard full verification) using task scores (ROUGE, F1, accuracy, edit similarity) and mean acceptance length. Losses are small on most tasks at moderate sparsity (Sections 4.1-4.4) and larger on math (Table 4 and Table 5 CollegeMath 58.0 to 53.0 in hybrid). The paper does not report an output-match rate against the target's greedy or sampled output. (Section 4.1-4.5, Tables 2-5)
- Q4: drafter size, passes per round, extra parameters, drafting cost relative to target? Not stated. Sections 4.1-4.2 use EAGLE-3 without giving its size; Sections 4.3-4.4 use DeepSeek-R1's MTP heads as the draft (draft length 4). Passes per round, extra parameters and drafting cost are not given. The paper notes only that the draft is trained against a non-sparse target, so sparsifying the target can break alignment (Section 4.5). Drafting is not treated as a cost in the paper. (Sections 4.1, 4.3, 4.4, 4.5)
- Q5: which target models, quantization formats, hardware; any Llama-3.1-8B or 4-bit result? Targets: Llama3.1-8B-Instruct (Section 4.1 sparse attention only), Qwen3-30B-A3B (Section 4.2 sparse FFN), DeepSeek-R1 (Sections 4.3-4.4, sparse MoE and hybrid). Quantization: not stated. Hardware: 8 NVIDIA H800-80G GPUs for Section 4.1; not stated for others. Yes, there is a Llama3.1-8B result, but only for sparse attention on LongBench (Table 2). There is no 4-bit result in the visible text. (Section 4.1, Section 4.2, Sections 4.3-4.4, Table 2)
- Q6: headline gain over its strongest baseline, and which baseline? Not stated. The paper reports no speedup or latency gain. Its comparisons are quality and acceptance length against 'Strict' full verification, and it names no other sparse baseline. The efficiency claim is in the abstract and conclusion ('favorable efficiency-accuracy trade-offs'), without a number. (Abstract, Sections 4.1-4.5, Conclusion)
- Q7: does the paper model how verification cost grows with tokens verified at once, or treat it as one flat cost? Not modeled. Table 1 gives FLOP formulas in sequence length T, batch B, hidden size d and sparsity terms, with no draft-token count term. The introduction and Related Work say that longer drafts add verification cost, especially for long contexts (Section 5), but no formula or measurement across draft lengths is given. Section 3.2 says verification time does not grow noticeably with KV length below L0. (Table 1, Section 1, Section 3.2, Section 5)

## The repo's earlier statements, checked against the paper

- **confirmed**: Wang et al. sparsify attention, feed-forward channels, and experts during verification. (The paper sparsifies attention (Section 3.1), FFN channels (Section 3.4) and MoE experts (Section 3.5) during the verification stage (Abstract, Conclusion). The first author is Jikai Wang (abs page, 9 authors). The paper's own 'Wang et al., 2024' citation is a different paper (OPT-tree), so 'Wang et al.' here refers to this paper's first author.)
- **not in the paper**: Listed as a direct baseline for a cheaper verifier. (The paper does not call itself or any other method a baseline for a cheaper verifier. Its only comparison point is 'Strict' standard speculative decoding with full verification (Tables 2-5). Other sparse methods it cites (Kwon et al., Yuan et al.) are described as requiring retraining or architectural change, and the paper does not compare against them.)

## What it means for us

The paper's savings are inside one verification pass (attention blocks, FFN channels, expert skips), measured as FLOP formulas, with no measured latency; it does not reduce the number of target passes or the 60-row tree, and it does not say whether skipped channels reduce bytes read from memory, so it does not show gains for a design that streams all weights once per pass. The output is approximate, not lossless: quality losses are small on summarization and QA but larger on math, and acceptance length falls only slightly. The attention savings are shown only on Llama3.1-8B with long contexts (LongBench), and the paper gives no 4-bit or quantized result, so what survives quantization is unknown from this paper.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Sparse verification (Wang et al.)
- As recorded (venue, year): not recorded
- Repo says: 'Wang et al. sparsify attention, feed-forward channels, and experts during verification.' Listed as a direct baseline for a cheaper verifier.
- How the repo got this: no per-paper statement (Nov 30 update header only)

## Cited in

- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2512.21911 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2512.21911v1 (read in two parts: characters 0-39956 verbatim, then from 39956 to the end; also https://arxiv.org/abs/2512.21911 for title, authors and version); a second reader confirmed 14 of 14 numbers; sections seen: The full HTML text was read, and it is not cut off. Section headings in order: Abstract; 1 Introduction; 2 Preliminary (2.1 Speculative Decoding, 2.2 KV Cache Eviction in Sparse Verification); 3 Sparse Verification (3.1 Sparse Attention, 3.2 Piecewise Budget Control, 3.3 Inter-layer Retrieval Reuse, 3.4 Sparse Feedforward Network, 3.5 Sparse Mixture of Experts); 4 Experiments (4.1 Performance of Sparse Attention, 4.2 Performance of Sparse FFN, 4.3 Performance of Sparse MoE, 4.4 Hybrid Sparse Methods, 4.5 Impact on Acceptance Length); 5 Related Work; 6 Conclusion; References. Figures 1 and 2 are images and their content was not visible; Tables 1-5 are text and were read. Note on the first fetch: its model-generated summary of the tail said sections 1-4 were missing and gave no numbers. That summary is wrong. The verbatim text in the same fetch contains sections 1-4 in full, and the numbers below come from that verbatim text. Items in the summary that are not in the verbatim text (for example the claim that the paper's own list of cited sources contains other items) were not used. The page contains no instructions addressed to the reader. The abs page shows the arXiv title, 9 authors (first author Jikai Wang, Soochow University and Meituan), submitted 26 Dec 2025, v1 only, marked "Pre-print".
- 2026-12-11: arXiv returned this title for 2512.21911 (lab/fetch.py); nothing was read.
