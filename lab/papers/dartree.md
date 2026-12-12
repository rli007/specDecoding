---
key: dartree
title: DARTree: Speculative Diffusion Decoding with Autoregressive Draft Trees
authors: Tianyi Li, Yaxin Luo, Xinyi Shang et al.
year: 2026
id: arXiv:2608.13524
url: https://arxiv.org/abs/2608.13524
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: rows, drafters
one_line: DARTree extends a pretrained autoregressive correction head to draft trees for diffusion-based speculative decoding without training.
---

## What it does

Corrected by the second reader: The sentence on speed gain needs narrowing. The paper attributes the speedup to more accepted tokens per round (tau), and it reports lower tree-construction latency than sequential correction with heap (Table 2: about 28.5 ms vs 62.7 ms per round on GSM8K). Against Domino-chain + DDTree, round times are about equal and not lower: 28.494 vs 28.285 ms on GSM8K and 28.805 vs 28.643 ms on HumanEval (DARTree is slightly higher), while MT-Bench is lower (29.098 vs 29.502 ms). The 'fewer target passes / less target work' caveat is supported by Appendix A (DARTree does not reduce total FLOPs and verifies a larger tree). Other summary claims are supported: DARTree reuses the released Domino correction head without training (Experimental Setup); DFlash predicts a 16-token block in parallel (Baselines); Algorithm 1 batches each depth with fixed width W; Eq. 5 with beta = -0.2 (Experimental Setup) gives a single global top-B selection; and the target verifies with a standard tree-attention pass (Methodology). (The first reader had written: DARTree is a training-free tree-construction method for speculative decoding that sits on top of an existing causally corrected block-parallel drafter (the released Domino correction head, reused without training). A DFlash-style drafter predicts a 16-token block in one forward pass; an autoregressive correction head then scores candidate tokens so that each branch is conditioned on its own prefix. Instead of DDTree's node-by-node best-first heap, which forces one correction-head call per node, DARTree expands a fixed width W of nodes at each depth and scores all branches of that depth in one batch, carrying correction states forward (Algorithm 1). After the full supertree is scored, a single global top-B selection by summed log-probability plus a depth bonus (beta = -0.2) gives the verification tree, which the target checks in one standard tree-attention pass. The speed gain comes from more accepted tokens per round (tau) at a lower drafting cost; the paper does not claim fewer target passes or less target work per token (Methodology; Section 5 Main Results; Appendix A).)

## Setup

Target models: Qwen3-4B and Qwen3-8B (Table 1); Tables 2-3 and 4 use Qwen3-4B only. Drafter: the Domino drafter (DFlash backbone plus an autoregressive causal correction head, released head used without retraining) for DARTree, and DSpark with its Markov correction head in Table 3. Drafter size and parameter count are not stated. Precision: Table 4 is BF16 under SGLang; no quantized (4-bit or other) run appears anywhere in the paper. Hardware: one NVIDIA RTX 6000 Ada GPU per experiment (Experimental Setup; Appendix E). Serving stack: HuggingFace Transformers for the main experiments (Table 1-3); SGLang for the concurrency study (Table 4), where DDTree and DARTree were reimplemented; Triton is used for candidate selection and mask construction. Baselines: AR, EAGLE-3 (Table 4 only), DFlash, Domino, DDTree, DSpark-Markov, and sequential correction with heap. Datasets: GSM8K, MATH-500, AIME25, HumanEval, MBPP, MT-Bench, Alpaca; generation capped at 2048 tokens; batch size 1. Settings: K = 64 candidate tokens per position; B = 64 verification budget; DARTree (fixed) uses 4 nodes per depth over 16 depths; DARTree (pruned) uses supertree width W = 12 and beta = -0.2 (Experimental Setup; Appendix D).

## Numbers

- 9.73x speedup, tau 12.97: DARTree (pruned), Qwen3-4B, GSM8K, T=0. Baselines on the same row: Domino 7.37x (tau 10.14), DDTree 6.62x (tau 8.47), DFlash 5.24x (tau 6.53). Text says tau is 98.6% above DFlash and 27.9% above Domino. (Table 1; Section 5 Main Results)
- 6.99x speedup, tau 9.81 (overall average): DARTree (pruned), Qwen3-4B, T=0, average over seven benchmarks. Domino 5.17x / tau 7.11; DDTree 5.79x / tau 7.78; DFlash 4.58x / tau 5.97. (Table 1, Overall column)
- 6.49x speedup, tau 9.91 (overall average): DARTree (pruned), Qwen3-8B, T=0, overall average. Domino 5.03x / tau 7.17. (Table 1, Overall column)
- 5.93x speedup, tau 8.48 (overall average): DARTree (pruned), Qwen3-4B, T=1 (sampling), overall average. Domino 4.23x / tau 5.78. (Table 1, Overall column)
- 5.20x speedup, tau 8.07 (overall average): DARTree (pruned), Qwen3-8B, T=1, overall average. Domino 3.86x / tau 5.60. (Table 1, Overall column)
- up to 28.9% (tau) and 46.8% (tau); up to 22.7% and 40.1% (speedup): Paper's own summary of DARTree (pruned) gains over DDTree and over Domino across configurations and benchmarks. The exact pair is not identified in the text. (Section 5 Main Results)
- tau 12.967, round time 28.494 ms, 9.77x vs. sequential correction with heap tau 12.840, round time 62.703 ms, 4.38x: Tree-construction ablation, Qwen3-4B, T=0, GSM8K. The text says sequential correction needs 'roughly 70 ms per round', which does not match the table value of 62.703 ms. (Table 2; Section 5 Tree-construction Strategy)
- tau 7.343, 4.56x vs. Domino-chain + DDTree tau 6.520, 3.98x; round time 29.098 ms vs. 65.828 ms for sequential correction with heap (tau 7.369, 2.01x): Ablation, Qwen3-4B, T=0, last block of Table 2 (labelled MT-Bench in the extracted text). The text says DARTree beats Domino-chain + DDTree on tau by up to 16.4%. (Table 2; Section 5 Tree-construction Strategy)
- DSpark-Markov tau 6.607, 5.54x -> + DARTree (pruned) tau 7.571, 5.61x: Correction-head transfer, Qwen3-4B, GSM8K, T=0. The HumanEval and MT-Bench rows are in the same table. (Table 3; Section 5 Correction-head Transfer)
- acceptance length +14.6% to +40.6%; speedup up to +34.3%: DARTree added to the DSpark Markov-head drafter across six dataset-temperature settings. (Section 5 Correction-head Transfer (text))
- DARTree (B=64, W=12) 987.5 TPS / 6.19x; Domino 923.4 / 5.79x; DDTree (B=64) 709.7 / 4.45x; AR 159.5 TPS: Concurrency C=2, Qwen3-4B, GSM8K, T=0, SGLang BF16, one RTX 6000 Ada. Aggregate completion TPS including prefill. (Table 4, Appendix B)
- DARTree adaptive B/W 2.25x vs. Domino 2.06x, DDTree adaptive 1.75x, DARTree fixed (B=64, W=12) 1.06x: Concurrency C=32, GSM8K, same setup. The paper says the benefit of a fixed large tree shrinks as concurrency rises. (Table 4, Appendix B)
- 'nearly half' of rounds accept almost the entire draft block: DARTree on GSM8K, position-wise acceptance (no table value given). (Section 5 Acceptance Patterns, Figure 5)

## Limits the paper states

- The paper says DARTree relies on a pretrained diffusion drafter with a causal correction head, so its training-free property 'does not directly apply to naive diffusion drafters' (Appendix A).
- Evaluation is limited to compatible models that are publicly available (Appendix A).
- DARTree does not reduce the total number of FLOPs; it spends extra computation to reduce latency. Tree verification of a large candidate tree costs more than non-tree methods (Appendix A).
- The paper is designed mainly for low-concurrency serving. As concurrency rises, the overhead of verifying a large tree becomes more costly; the fixed tree's advantage shrinks (Appendix B, Table 4). It may not suit every deployment (Appendix A).
- Future work: drafters with longer blocks, since many rounds reach the end of the draft block; and adaptive verification budget and tree shape (Appendix F).
- Only acceptance length and speedup are reported. No output-quality measurement is given.
- The main tables use HuggingFace Transformers; only the concurrency table uses SGLang.

## Answers to our questions

- Q1. Passes over target weights per round, and does the method reduce target work per accepted token? One round uses one standard target tree-verification pass: 'a single standard target-model tree-verification pass' (Section 3 Figure 3 caption; Methodology). The paper does not say the pass count is reduced, and gives no skipped layers, sparsity, lower precision, or partial or periodic verification. It says the gain comes from a higher tau, and that the method 'does not reduce the total number of FLOPs' (Appendix A). (Figure 3 caption; Methodology (intro to section); Appendix A)
- Q2. How many candidate tokens (tree nodes or rows) does one verification pass check, and how are they chosen? Verification budget B = 64 nodes by default (sweep to 192 in Figure 4(b)). Candidate-vocabulary cap K = 64 tokens per position. Supertree width W = 12 per depth (pruned variant) or 4 nodes per depth over 16 depths (fixed variant). Nodes are chosen by a global top-B selection on the summed corrected log-probability plus a depth bonus beta = -0.2 (Equation 5, Algorithm 1). Adaptive settings in Table 4 lower B from 64 to 16 and W from 12 to 3 as concurrency rises. (Experimental Setup; Methodology Algorithm 1 and Deferred Best-First Pruning; Influence of Hyperparameters; Appendix D; Table 4 caption)
- Q3. Lossless or approximate versus target output? How is quality measured and how much is lost? The abstract and introduction describe the method as giving 'lossless speedup'. The verification rules are stated: greedy matching at T=0, and at T=1 'accepts the longest sampled prefix in the draft tree and emits the target sample at the first mismatch'. This is the DFlash-style exact target-sample matching, not the rejection-sampling rule in Section 3 Preliminaries. No quality metric is reported and no output-quality loss is measured; the paper reports only tau and speedup. (Abstract; Introduction; Preliminaries (Speculative Sampling); Experimental Setup (Evaluation Details))
- Q4. Drafter size, passes per round, extra parameters, drafting cost relative to the target? Not stated. The drafter is the existing Domino block-parallel drafter (16-token block, one forward pass) plus its AR correction head, reused without training. Its size, parameter count and extra parameters are not given. The paper says the backbone runs once per round and that wider layers add little drafting latency, but gives no drafting-to-target cost ratio. Figure 1 has a latency breakdown, but it is an image and the values are not readable. (Methodology, Depth-Wise Parallel Supertree Construction; Baselines and Implementation; Figure 1 caption)
- Q5. Which target models, quantization formats and hardware were measured? Any Llama-3.1-8B or 4-bit result? Targets: Qwen3-4B and Qwen3-8B (Table 1). Tables 2-4 use Qwen3-4B. Precision: BF16 under SGLang (Table 4); quantization is not mentioned. Hardware: one NVIDIA RTX 6000 Ada per run. No Llama-3.1-8B result and no 4-bit result appear. (Experimental Setup; Table 1; Table 4 caption; Appendix E)
- Q6. Headline gain over the strongest baseline, and which baseline? The strongest baseline is Domino in most rows, with DDTree close behind on some. Table 1 headline (Qwen3-4B, GSM8K, T=0): DARTree (pruned) 9.73x vs Domino 7.37x, which is about 32% more speedup. Overall average (Qwen3-4B, T=0): 6.99x vs Domino 5.17x. The paper's text says tau is up to 46.8% above Domino and speedup up to 40.1% above Domino across configurations. (Table 1; Section 5 Main Results)
- Q7. Does verification cost grow with the number of tokens verified, or is it a flat cost? Not flat, but no formula is given. The paper says verifying a large candidate tree becomes 'more costly' as concurrency rises, and that speedup 'peaks around B=64-128 and falls at B=192'. This implies cost grows with budget, but no cost model or per-token verification cost is stated. (Appendix B; Section 5 Influence of Hyperparameters (Figure 4))

## The repo's earlier statements, checked against the paper

- **confirmed**: DARTree applies a pretrained autoregressive correction head along individual branches. (Confirmed in substance. DARTree 'extends a pretrained AR correction head from chains to trees' (Abstract). It 'carries path-specific correction across multiple branches' (Conclusion). The head is Domino's 'autoregressive correction head', reused 'without additional training' (Experimental Setup). The correction is applied per prefix in a batch at each depth (Algorithm 1). The paper's own wording is 'pretrained causally corrected block-parallel drafter' and 'pretrained correction module'.)
- **corrected by the second reader**: the first reader's summary of the method (The sentence on speed gain needs narrowing. The paper attributes the speedup to more accepted tokens per round (tau), and it reports lower tree-construction latency than sequential correction with heap (Table 2: about 28.5 ms vs 62.7 ms per round on GSM8K). Against Domino-chain + DDTree, round times are about equal and not lower: 28.494 vs 28.285 ms on GSM8K and 28.805 vs 28.643 ms on HumanEval (DARTree is slightly higher), while MT-Bench is lower (29.098 vs 29.502 ms). The 'fewer target passes / less target work' caveat is supported by Appendix A (DARTree does not reduce total FLOPs and verifies a larger tree). Other summary claims are supported: DARTree reuses the released Domino correction head without training (Experimental Setup); DFlash predicts a 16-token block in parallel (Baselines); Algorithm 1 batches each depth with fixed width W; Eq. 5 with beta = -0.2 (Experimental Setup) gives a single global top-B selection; and the target verifies with a standard tree-attention pass (Methodology).)

## What it means for us

The paper keeps one standard target tree-verification pass per round and changes only tree construction, so it gives no reduction in target passes or target work per token. Any gain for a one-pass-per-round weight stream comes from more accepted tokens per pass (tau 12.97 vs 10.14 for Domino on GSM8K, Table 1) and cheaper drafting (per-round time in Table 2), with the tree held at B = 64 nodes; the concurrency study (Table 4) shows the tree benefit shrinks as concurrency rises. The method needs a pretrained block-diffusion drafter with a causal correction head (Domino or DSpark-Markov), and the paper tests only BF16 on Qwen3-4B and Qwen3-8B, so nothing in it says how the method behaves with a 4-bit target.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: DARTree
- As recorded (venue, year): not recorded
- Repo says: 'DARTree applies a pretrained autoregressive correction head along individual branches.'
- How the repo got this: no per-paper statement. Update header only: 'This update covers primary papers available by November 30, including recent preprints.'

## Cited in

- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2608.13524 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2608.13524v1 (read in full in two WebFetch passes: the first from the start, the second from character offset 39956 of 76124; the abstract page was not needed); a second reader confirmed 13 of 13 numbers; sections seen: Read in full; the page was not cut off in the end. Section headings in order: Abstract; Introduction; Related Work (Speculative Decoding; Diffusion Language Models; Diffusion-Based Parallel Drafting); Preliminaries (Speculative Sampling; Parallel Drafting and Causal Correction; Tree Verification and DDTree); Methodology (Decoupling Causal Correction from Best-First Search; Depth-Wise Parallel Supertree Construction, with Algorithm 1; Deferred Best-First Pruning, with Lemma 1); Experiments (Experimental Setup; Main Results, with Table 1; Ablation Study: Tree-construction Strategy with Tables 2 and 3, Correction-head Transfer, Influence of Hyperparameters with Figure 4, Acceptance Patterns with Figure 5); Conclusion; References; Appendix A Limitations, B When Should We Use DARTree? (Table 4), C Proof of Lemma 1, D Additional Experiments (Figures 6-7), E Implementation Details, F Future Work (Figures 8-11). Figures 1-2 and the figure images are not readable as text, so their values are not reported. Note: the model-generated summary attached to the first fetch said the page began mid-Table 2 and lacked Methodology and Table 1. That is wrong; the verbatim text contains those sections, and this report relies on the verbatim text. The page contains no instructions to the reader. Quote budget: one short phrase used.
- 2026-12-11: arXiv returned this title for 2608.13524 (lab/fetch.py); nothing was read.
