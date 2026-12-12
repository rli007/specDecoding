---
key: dominotree
title: DominoTree: Conditional Tree-Structured Drafting with Domino for Speculative Decoding
authors: Saw S. Lin, Jyh-Shing Roger Jang
year: 2026
id: arXiv:2607.08642
url: https://arxiv.org/abs/2607.08642
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: rows, drafters
one_line: The paper proposes DominoTree, which builds a best-first speculative draft tree with Domino's path-dependent correction over top-M candidates.
---

## What it does

DominoTree builds a draft tree on the released Domino-b16 drafter, with no retraining. It keeps DDTree's best-first heap (pop the highest cumulative log-probability node, then push its children), but scores each child with Domino's GRU correction run on that node's own path state, so the score is path-dependent. To keep this affordable, the correction is applied only to the top-M (M=64) marginal tokens per depth, and each node keeps k=8 children; the backbone is computed once per round, so only the GRU and correction run per node. A depth-synchronous "frontier" builder computes the same tree without per-pop host synchronization, using a fixed-shape ledger and one top-B selection at the end (Section 3.3; build time 0.88 ms vs 5.80 ms per round at budget 32, Table 3). The tree is verified in one target pass with an ancestor-only attention mask, as in SpecInfer/DDTree, and the longest accepted root-to-leaf path is committed. The speedup comes from more accepted tokens per round (Table 1, tau 8.98 and 10.43) at a cost of more verified rows, and it is not from reduced target work per pass. For the hybrid Qwen3.6-27B, tree-aware recurrent verification is also needed (Section 4.5.4).

## Setup

Targets: Qwen3-4B and Qwen3-8B (Section 4.1), and Qwen3.6-27B, a hybrid Gated-DeltaNet/attention model (Section 4.5.4). Drafters: released Qwen3-4B-Domino-b16 and Qwen3-8B-Domino-b16 (block size 16, prefix length 1); Qwen3.6-27B uses Huang2020/qwen3.6-27b-domino. Precision: verification is bf16 (Sections 2.1, 4.4, 4.5.4). No quantization (no 4-bit, INT8 or FP8 target) is described in the pages I read. Hardware: Qwen3-4B research runs on RTX 5080 (16 GB); Qwen3-8B research on one H100 (80 GB); SGLang serving on one RTX 5090 (32 GB) without tensor parallelism for 4B/8B; Qwen3.6-27B serving on one H200 (141 GB). Research harness: HuggingFace Transformers, batch size 1. Serving: an out-of-tree plugin for stock SGLang. Baselines in the research harness: AR, DFlash, DDTree, CaDDTree (reference harness, commit a88f3f3), and the Domino chain (released decoder). Baselines in SGLang: AR, DFlash (block 16), EAGLE-3, Domino chain (run through their plugin), and DominoTree; for 27B also MTP. Datasets: GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, MT-Bench and Alpaca (Section 4.1), with up to 2048 new tokens and 50 prompts per dataset; HELMET ∞Bench-Sum and Multi-LexSum at 8K-32K for long context (Section 4.5.3).

## Numbers

- 5.33x (overall mean; DDTree 4.61x, CaDDTree 4.50x, Domino 4.45x, DFlash 4.10x): Speedup over AR at temperature 0, Qwen3-4B, DominoTree budget 32, mean over eight datasets, research harness (Table 1)
- 6.89x (overall; DDTree 5.75x, CaDDTree 5.76x, Domino 5.46x, DFlash 4.40x): Speedup over AR at temperature 0, Qwen3-8B, DominoTree budget 128, mean over eight datasets, research harness (Table 1)
- tau 8.98 (4B) and 10.43 (8B); DDTree tau 7.57 (4B) and 8.25 (8B): Mean accepted tokens per round, temperature 0, overall (Table 1)
- +15.77% vs DDTree and +19.81% vs Domino (Qwen3-4B); +20.44% vs DDTree and +27.15% vs Domino (Qwen3-8B); CIs exclude zero: DominoTree throughput change over each baseline at temperature 0, overall, paired bootstrap (Table 2)
- Build 5.80 ms to 0.88 ms per round (6.6x); throughput 331.1 to 404.8 tok/s at budget 32: Python reference builder vs frontier builder, Qwen3-4B, temperature 0 (Table 3 and Section 4.3 (text: 22% end-to-end throughput gain at budget 32))
- 4.11x (4B) and 4.83x (8B) vs AR; Domino chain 3.54x and 4.46x; EAGLE-3 1.31x and 1.62x; Qwen3.6-27B: DominoTree 4.58x vs chain 4.54x: SGLang serving, batch size 1, temperature 0, overall, one RTX 5090 (27B on H200) (Table 5)
- 1.17x (4B) and 1.09x (8B) the chain's speed at temperature 0: DominoTree vs Domino chain, SGLang batch size 1, averaged over datasets (Section 4.5.1)
- DominoTree verifies 33 tokens per round vs 16 for the chain; a DominoTree round is 10% longer than a chain round on 4B and 17% on 8B: Verification size and round-time difference in SGLang batch-1 serving (Section 4.5.1 and Table 5 caption)
- Goodput vs chain: +6.2% at c=2, +0.2% at c=4, -19.3% at c=8, -28.1% at c=16 (Qwen3-4B); acceptance about 28% above the chain: Concurrency sweep, SGLang (Section 4.5.2 and Table 7)
- 1.59x AR at 8K on Qwen3-4B (EAGLE-3 1.18x); Qwen3-8B 1.71x; Qwen3.6-27B 2.11x at 8K, 1.50x at 32K (MTP 1.51x at 32K): Speedup on HELMET summarization, batch size 1, temperature 0 (Table 8 and Section 4.5.3)
- Budget 16/32/64: +20.21% / +28.73% / +13.06% vs Domino chain; tau 7.73 / 8.69 / 9.40; verification 16.8 ms per round at budget 32 and 21.3 ms at budget 64: Node-budget ablation, Qwen3-4B, temperature 0, research harness (verification times from the text) (Table 10 and Appendix A.1 text)
- Median prefix agreement with AR: 306 tokens with tree-aware recurrent verification vs 46 without (chain 333); mean accepted length 9.59 on vs 9.58 off: Qwen3.6-27B tree-aware recurrent verification check (Section 4.5.4)

## Limits the paper states

- Frontier builder is implemented only in the research harness and in SGLang; porting to vLLM or TensorRT-LLM is future work (Section 6, Implementation scope).
- The GRU input table is not supported under tensor parallelism (Section 3.3; Section 6).
- Fixed node budget; the adaptive-budget port of CaDDTree's rule runs to its cap because the corrected drafter's path probabilities over-credit acceptance (Section 6; Appendix A.3).
- Budgets are platform- and model-specific, not per-workload optima; no joint sweep of budget and branching factor across tree methods (Section 6, Operating points).
- Under saturated load (c=8 to 32 on RTX 5090) the chain delivers more goodput; the crossover depends on hardware, model, context and workload (Section 6; Section 4.5.2).
- Serving was measured only on SGLang, on single GPUs without tensor parallelism, and long context only at batch size 1 (Section 6, Serving scope).
- Gains are smaller on Qwen3.6-27B: DominoTree ties MTP at 32K and loses goodput to the chain under saturation (Section 6).
- The served Domino baseline runs the official drafter through the authors' own plugin, not Domino's released serving fork; integration overhead is charged to the baseline (Section 4.1).
- Long-context gains shrink with length; the Domino drafter was trained to about 3,072 tokens, below every HELMET bin (Section 6).
- Acceptance advantage is not significant on Qwen3-8B at 32K for throughput (Section 6).
- Matching budgets does not isolate the score alone, since DDTree and DominoTree use different drafters and harnesses; Table 15 holds these fixed (Section 6).
- Near-exact bf16 ties can break differently from plain AR decoding (Sections 2.1, 4.4).
- No quantization study is reported in the pages read.

## Answers to our questions

- 1. Passes over target weights per round, and any reduction of target work per accepted token One target forward pass verifies the whole tree per round (tree attention, Section 3.4). The paper does not reduce target work per pass: no skipped layers, sparsity, lower precision, or partial/periodic verification is described. The design instead raises accepted tokens per round (tau 8.98/10.43 in Table 1) at the cost of more verified rows; Section 4.5.4 says verification 'dominates every round'. Section 4.3 says verification costs five to seven times drafting per round on Qwen3-4B. (Sections 2.1, 3.4, 4.3, 4.5.1, 4.5.4; Table 5 caption)
- 2. Candidate tokens per verification pass and how they are chosen Node budget B (tree nodes, the verified rows): 32 for Qwen3-4B and 128 for Qwen3-8B in the research harness; 32 for 4B/8B and 15 for Qwen3.6-27B in SGLang (33 verify slots vs the chain's 16 at budget 32). Nodes are chosen by a best-first heap on cumulative corrected log-probability. Each node expands its top k=8 children, and the correction is applied only to the top M=64 marginal tokens per depth. (Sections 3.1, 3.2, 4.1, 4.5.1, 4.5.4; Table 5 caption; Table 1 caption)
- 3. Lossless or approximate; how is quality measured and how much is lost Lossless by construction: the target verifier is unchanged, so each committed token is one the target would emit, up to floating-point tie-breaking in bf16 ('lossless up to floating-point tie-breaking', Section 2.1). Section 4.1 says every method is lossless at every temperature. No quality metric or loss is reported beyond acceptance and speed. The one empirical check is the Qwen3.6-27B prefix-agreement test (median 306 tokens vs chain 333; 46 with tree-aware verification off), and the paper says this is a relative check, not a claim of byte-identical output. (Sections 2.1, 4.1 (Temperatures), 4.4, 4.5.4)
- 4. Drafter size, passes per round, extra parameters, drafting cost relative to target The drafter is Domino's released head, not new training. DFlash backbone: one non-causal pass per round, shared across branches. Domino's extra parts: a single-layer GRU over the sampled path, plus a correction MLP with a rank-256 bottleneck (W1) projecting to the full vocabulary (W2). The paper does not give a parameter count. Per node, the GRU and the top-M correction slice run; the W2 projection is restricted to M=64 rows. Drafting cost is small: build time 0.88 ms per round at budget 32 (frontier builder) vs verification 16.8 ms per round at budget 32 (Appendix A.1 text). Section 4.3 gives verification as 5-7x drafting on Qwen3-4B. (Sections 2.2, 2.3, 3.1, 3.2, 4.3; Table 3; Appendix A.1 text)
- 5. Target models, quantization, hardware; any result on Llama-3.1-8B or a 4-bit target Targets: Qwen3-4B, Qwen3-8B, and Qwen3.6-27B (hybrid Gated-DeltaNet/attention; needs tree-aware recurrent verification). Quantization: none stated; verification in bf16. Llama-3.1-8B: not seen in the pages I read verbatim. 4-bit target: not mentioned in the verbatim text read. Hardware: RTX 5080 (16 GB) for Qwen3-4B research runs; H100 (80 GB) for Qwen3-8B research runs; RTX 5090 (32 GB) for SGLang serving of 4B/8B; H200 (141 GB) for Qwen3.6-27B serving. (Sections 4.1 (Models and hardware), 4.5 intro, 4.5.4)
- 6. Headline gain over the strongest baseline, and which baseline In the research harness at temperature 0, the strongest baseline is DDTree (4B: 4.61x vs DominoTree 5.33x; 8B: 5.75x vs 6.89x). Table 2 gives +15.77% (4B) and +20.44% (8B) over DDTree. The abstract gives 11-20% over the stronger of DDTree and CaDDTree across temperatures. In SGLang at batch size 1 the strongest baseline is the Domino chain: DominoTree is 1.17x (4B) and 1.09x (8B) faster, per Section 4.5.1. The abstract's peak is 8.77x at 8B on one dataset. (Table 1, Table 2, Abstract, Section 4.5.1)
- 7. Does verification cost grow with tokens verified, or is it treated as flat? Mixed. Section 3.4 says the tree-attention cost is 'nearly flat as the tree grows' and that this is 'inherited, not engineered here' (from DDTree/SpecInfer). But the paper also measures growth: verification is 16.8 ms per round at budget 32 and 21.3 ms at budget 64 (Appendix A.1), and Section 4.5.4 says verification's 'cost grows faster than the acceptance it buys' when the tree widens. Section 4.5.3 says verification cost grows with context. No functional form of cost vs tokens is given. (Section 3.4, Section 4.5.3, Section 4.5.4, Appendix A.1 text)
- OUR QUESTIONS 1-7 answered above; the 'Llama-3.1-8B' and '4-bit' questions are answered as not stated in the pages I read (see question 5). See above. (See above)

## The repo's earlier statements, checked against the paper

- **confirmed**: DominoTree [outside assigned sources] (The arXiv ID 2607.08642 page has the title 'DominoTree: Conditional Tree-Structured Drafting with Domino for Speculative Decoding'. The authors are Saw S. Lin and Jyh-Shing Roger Jang. The bracketed note on the source is ours; the paper itself does not carry it.)
- **confirmed**: DominoTree: 'a recurrent path state with correction restricted to candidate shortlists' (The abstract describes 'a training-free best-first tree scored by Domino's path-dependent causal correction, restricted to top-M candidates'. Section 2.3 and Section 3.1 say the GRU state S_{i-1} is carried per path, so a recurrent path state. Section 3.2 restricts the correction to the marginal top-M tokens per depth (M=64). The phrase in the claim matches; the paper does not use the word 'shortlist'.)

## What it means for us

The method gives more accepted tokens per round from one target pass by verifying a tree of 32 rows at 4B and 128 at 8B in the research harness, or 33 slots in SGLang versus the chain's 16. It does not reduce target weight passes or target work per accepted token, and the paper reports that verification dominates each round and grows as the tree widens (budget 64 costs more than it gains, Appendix A.1). Drafting adds per-node GRU and correction work on top of one shared backbone pass, with build time 0.88 ms per round at budget 32 on the frontier builder. The paper reports no quantized target: its verification is bf16 on Qwen3-4B, Qwen3-8B and Qwen3.6-27B, so the effect on acceptance or verification cost of a 4-bit target is not stated.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: DominoTree [outside assigned sources]; DominoTree
- As recorded (venue, year): not recorded
- Repo says: 'a recurrent path state with correction restricted to candidate shortlists'.
- Repo says: 'a related alternative: a recurrent path state with correction restricted to candidate shortlists'.
- How the repo got this: no statement

## Cited in

- research2/specmquant_20260929/briefing/useful_compute_directions.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2607.08642 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2607.08642v4 (read at offsets 0, 39956 and 79912; the text from about character 119868 onward was read only as a model-extracted summary); a second reader confirmed 12 of 12 numbers; sections seen: Read verbatim, in order: Abstract; 1 Introduction (Contributions); 2 Background (2.1 Speculative decoding, 2.2 DFlash, 2.3 Domino, 2.4 DDTree, 2.5 CaDDTree); 3 Methodology (3.1 Conditional-scored best-first heap, 3.2 Candidate restriction with Algorithm 1, 3.3 Host-synchronization-free frontier construction, 3.4 Tree-attention verification); 4 Experiments (4.1 Setup, 4.2 Main results with Tables 1-2, 4.3 Builder cost with Tables 3-4, 4.4 Losslessness, 4.5 Serving on SGLang with 4.5.1 Tables 5-6, 4.5.2 Table 7, 4.5.3 Tables 8-9, 4.5.4 27B hybrid target); 5 Related Work; 6 Limitations and Future Work; 7 Conclusion; Acknowledgments; Generative AI declaration; Data availability; References; Appendix A.1 (Tables 10-12) and A.2 (Table 13) in full; Appendix A.3 cut off mid-sentence about the calibration rule. Not read verbatim: the rest of A.3, and Appendices B, C, D and E (Tables 14-19), which I saw only as a model-extracted summary. Those summary-only items are flagged below. The 0-39956 and 39956-79912 pages were verbatim; the summary attached to each call was not used for any claim below except where flagged.
- 2026-12-11: arXiv returned this title for 2607.08642 (lab/fetch.py); nothing was read.
