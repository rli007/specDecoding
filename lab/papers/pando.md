---
key: pando
title: Pando: Noise-Coupled Parallel Draft Trees for Efficient Edge Speculative Decoding
authors: Joren Dumoulin, Hyoukjun Kwon, Subhankar Pal et al.
year: 2026
id: arXiv:2611.32269
url: https://arxiv.org/abs/2611.32269
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: rows, hardware
one_line: Pando builds noise-aware pruned draft trees on a parallel drafter to exceed chain-length limits for speculative decoding on edge devices.
---

## What it does

Corrected by the second reader: Most of the summary is supported by the verbatim text. Corrections: (a) The rank-256 Markov head is stated in Section 3.1 ('a rank-256 Markov model over the vocabulary'), so it is supported, not missing. (b) The speed gain from single-stream verification is supported by Section 2 ('We target single-stream inference'; verification reuses the loaded weights). (c) Target sampling for trees is stated in Section 2 and Section 3.4, while chains use rejection sampling (Section 4). (d) The cost model is parameterized by the ridge point for speedup (Section 4.3), but energy also depends on rho = eps_op/eps_byte, which is held fixed (0.5 pJ/op, 28 pJ/byte). The summary should say 'speedup depends only on the ridge point; energy additionally uses a fixed op-to-byte energy ratio'. (The first reader had written: Pando is a dynamic draft tree built on DSpark, a parallel drafter that emits a block of draft tokens in one backbone pass, plus a rank-256 Markov head that rescores each candidate against its parent token. One backbone pass proposes per-position candidates, the head expands the top-k nodes level by level, and the tree is pruned to N nodes by cumulative draft probability, so the verification pass checks up to N rows instead of a chain capped at the block length. The variant Pando+NC draws the target's Gumbel sampling noise before drafting and uses it both to rescore the tree (mixed with the unperturbed draft probability, lambda = 0.25) and to sample the target, so the tree keeps the branches the target is likely to draw. Verification uses target sampling, not rejection sampling, so the committed token is always the target's own draw. The speed gain comes from using the spare compute of a single-stream verification pass, which reuses the weights already loaded. The paper also builds an analytical roofline cost model normalized to one AR decode step, parameterized only by the device's ridge point, and uses it to predict speedup and energy reduction across devices.)

## Setup

Target: Qwen3-8B only. Drafters: DSpark (checkpoint deepseek-ai/dspark_qwen3_8b_block7, block of 7 draft tokens; the paper's chain baseline is 7 draft tokens, 8 nodes) and EAGLE-3 (checkpoint eagle3_qwen3_8b_ttt7), both from the DeepSpec release (References, verbatim; §4.2). Precision: the cost model uses bf16 weights and activations with a 512-token context (§4.3, verbatim). Quantization: none stated; no 4-bit or int4 result appears in the verbatim text. Hardware: single-stream decoding; the speed and energy results are modeled from measured acceptance over 11 LLM-oriented devices (Table 3, Appendix C, summary only), with an A100-SXM4-40GB timing check (Appendix D, summary). Energy constants: 28 pJ/byte for LPDDR5X and 0.5 pJ/op for bf16 (§4.3, verbatim). Serving stack: not stated. Baselines: AR decoding; DSpark's released 7-token chain (8 nodes); EAGLE-3 chains and dynamic trees (§4.2, §7). Datasets: nine benchmarks averaged with equal weight: AIME25, Alpaca, Arena-Hard, GSM8K, HumanEval, LiveCodeBench, MATH500, MBPP, MT-Bench (§4.2, verbatim). Each drafter was run at T=0 and T=1.

## Numbers

- 4.22x speedup, 3.77x energy reduction: DSpark released 7-token chain (8 nodes) vs AR decoding, greedy (T=0), Qwen3-8B, nine-benchmark average (Section 7.1)
- 5.27x speedup, 4.22x energy reduction (+25% and +12% over the chain): Pando 16-node tree vs AR decoding, greedy, Qwen3-8B (Section 7.1)
- 5.95x speedup (+41% over the chain); energy 3.07x at 64 nodes and 2.13x at 128 nodes: Pando 64-node tree vs AR decoding, greedy; energy falls as nodes grow (Section 7.1)
- 5.17x speedup, 4.13x energy reduction (6% above Pando on both): Pando+NC 16-node tree at T=1 (sampling) vs AR decoding, Qwen3-8B (Section 7.1)
- 4.14x speedup: EAGLE-3 dynamic tree of about 64 nodes vs AR decoding, greedy (Section 7.2)
- Pando 16-node: 27% faster and 72% more energy-efficient than the EAGLE-3 tree; Pando 64-node: 44% faster: Pando vs EAGLE-3 tree, greedy, Qwen3-8B (Section 7.2 (also Abstract, which gives the 16-node figures))
- DSpark chain 4.22x vs EAGLE-3 64-node tree 4.14x speed, but the chain is 54% more energy-efficient: Chain vs tree of the two drafters, greedy (Section 7.2)
- tau = 7.65 (Pando) vs 7.57 (EAGLE-3) at 128 nodes: Acceptance length at T=0 with 128 nodes, Qwen3-8B, nine-benchmark average (Section 5.1 (matches Table 1 in the summary))
- EAGLE-3 tree +6.2% and Pando +2.0% over the 8-node chain: Acceptance gain of an 8-node tree over a chain at T=0 (Section 5.1)
- +7.0% at 8 nodes and +7.3% at 16 nodes: Acceptance gain of noise coupling (Pando+NC over Pando) in a live decoding run (Section 5.2 (the run's details, six prompts and 64 tokens, come from the Appendix A summary))
- up to 8.4% acceptance-length increase (Abstract); up to 8% (Section 9): Noise coupling vs plain pruning, Qwen3-8B; the two places give slightly different figures (Abstract; Section 9)
- between 100 and 947 FLOP/byte (ridge points of the 11 devices); the speed-optimal budget saturates at about 64 FLOP/byte: Device ridge-point range, and the point where a larger verification budget stops helping (Section 4.3 (range); Sections 1 and 6.1 (saturation))

## Limits the paper states

- The verbatim body states no limitations section. Stated caveats: all costs are predictions from operator counts and peak specifications, not measurements (Appendix D, summary only). Measured A100 cost runs 5 to 18% above the model between 16 and 128 nodes (Appendix D, summary only). Bf16 logit differences can flip near-tied draws, so live Pando+NC output can differ from Pando; an fp32 audit matched (Appendix A, summary only).
- Scope, from the paper's own design: the only target is Qwen3-8B, and the only precision in the cost model is bf16. The noise-mixing lambda was chosen on the evaluation prompts (Appendix A, summary only, which says the curve is flat near its peak).
- The noise-coupled draw is a simplification: the mixture's Gumbel draw is independent of the target's noise on unexpanded tokens, which cannot enter the tree (Section 3.3, verbatim).
- The DSpark head sees only the parent token, so deeper levels add less than in EAGLE-3, which conditions on the full prefix (Section 5.1, verbatim).
- Energy is modeled, not measured, on the edge devices; the speed-optimal and energy-optimal budgets depend on the modeled roofline (Sections 4.3 and 6, verbatim).

## Answers to our questions

- 1. Passes over target weights per round, and any reduction of target work per accepted token One verification pass per round over N nodes. The paper models each iteration as one pass (Sections 2, 4.1, 6). It does not reduce target work per token: no layer skipping, sparsity, lower precision, or partial or periodic verification is stated. The method instead raises tau by verifying more rows per pass, and the gain comes from the idle compute the weight-bound pass leaves unused. (Section 1 and Section 2 (one pass per iteration); Section 4.1 (Eq. 5); Section 6 and 6.2 (cost depends on N and the ridge point); no skipping or lower-precision method appears in the verbatim text)
- 2. Candidate tokens (tree nodes or rows) checked per pass, and how chosen N nodes, with N tested at 8, 16, 32, 64 and 128 (Section 4.2, Table 1 and 2 summary). A tree is built by expanding the top-k nodes per level (k most probable children for each), then pruning to the N highest-scoring nodes by cumulative draft probability (Eq. 1). For Pando+NC the score uses the noise-coupled mixture of Eq. 4 with lambda = 0.25. (Section 3.1 (Eq. 1 and expansion and pruning steps); Section 3.3 (Eq. 4, lambda = 0.25); Section 4.2)
- 3. Lossless or approximate; how quality is measured and how much is lost Lossless by construction: the committed token is always the target's own draw (Gumbel-max sampling with pre-drawn noise), so the output keeps the target's distribution, and the paper says a speedup therefore needs no separate accuracy evaluation. Quality is not measured by task accuracy; the metrics are acceptance length tau, speedup and energy. Summary-only note from Appendix A: bf16 logit differences can change near-tied draws, and an fp32 audit matched. (Section 3.4 and Section 9 (lossless); Section 4.2 and 4.1 (metrics); Appendix A (bf16 caveat, summary only))
- 4. Drafter size, passes per round, extra parameters, and drafting cost relative to the target The drafter is DSpark: one parallel backbone pass returns a distribution per position, plus a small rank-256 Markov head that runs once per tree level over the k expanded nodes. The backbone's parameter count is not stated. EAGLE-3 needs one drafter pass per tree level. The paper says drafting is 'a small, constant fraction' of the iteration cost, with no numeric ratio to the target given. (Section 3.1 (rank-256 Markov head; backbone once per round; head once per level); Section 2 (block still requires about one pass); Section 6.2 (small constant fraction); Section 7.2 (EAGLE-3 one pass per level))
- 5. Target models, quantization formats and hardware measured; any result on Llama-3.1-8B or a 4-bit target Target: Qwen3-8B only (Section 4.2). Precision: bf16 weights and activations in the cost model (Section 4.3); no 4-bit or quantized target. Hardware: single-stream, modeled on 11 LLM devices; A100 timing check (Appendix D, summary). Llama-3.1-8B does not appear in the verbatim text, and the summary of the appendices also finds none. No 4-bit result appears. (Section 4.2; Section 4.3; Appendix C and D (summary only))
- 6. Headline gain over the strongest baseline, and which baseline The headline is 25% faster than DSpark's released chain (16-node Pando, greedy: 5.27x vs 4.22x), and 27% faster and 72% more energy-efficient than the EAGLE-3 tree (Abstract, Section 7.2). Among baselines the strongest speed is DSpark's chain at 4.22x (greedy). That chain is 0.08x faster than the EAGLE-3 64-node tree (4.14x). The 25% figure is against the DSpark chain, and the 27% and 72% figures are against EAGLE-3. (Abstract; Section 7.1; Section 7.2)
- 7. Does verification cost grow with tokens verified, or is it a flat cost? Not flat. The cost of each operator is the max of its compute and memory time (a roofline), and the paper sums over operators. Cost stays near one AR decode step while the pass is weight-bound, about up to 64 nodes; beyond that it becomes compute-bound, and each additional node adds activation traffic. Appendix C summary: 1.02x at 16 nodes on all listed devices, and 1.13x to 1.4x at 128 nodes. (Section 4.3 (Eq. 6 and 7); Section 6.1 (three regions); Appendix C (summary only, for the 1.02x to 1.4x figures))

## The repo's earlier statements, checked against the paper

- **confirmed**: Pando applies sampling-noise-aware pruning to parallel draft trees and models the edge hardware tradeoff. (Pando is a dynamic draft tree on the DSpark parallel drafter (Sections 1, 3.1). Sampling-noise-aware pruning is the noise-coupled variant, Pando+NC (Sections 3.2 to 3.3). The edge hardware tradeoff is modeled as a roofline over devices by ridge point, with energy (Sections 4.3, 6, 9). Note: plain Pando is not noise-aware; the noise-aware part is the NC variant. The hardware model is analytical, and the only measured check is on an A100 (Appendix D, summary).)
- **confirmed**: Pando's sampling-noise advantage needs a sampling workload. (Section 5.2 (verbatim): at T=0 the target's draw is the argmax, so the noise has no effect. Section 7.1 reports the Pando+NC gain at T=1 (16-node: 5.17x, 6% above Pando). The paper also says the noise coupling gains are largest at small budgets under sampling.)
- **corrected by the second reader**: the first reader's summary of the method (Most of the summary is supported by the verbatim text. Corrections: (a) The rank-256 Markov head is stated in Section 3.1 ('a rank-256 Markov model over the vocabulary'), so it is supported, not missing. (b) The speed gain from single-stream verification is supported by Section 2 ('We target single-stream inference'; verification reuses the loaded weights). (c) Target sampling for trees is stated in Section 2 and Section 3.4, while chains use rejection sampling (Section 4). (d) The cost model is parameterized by the ridge point for speedup (Section 4.3), but energy also depends on rho = eps_op/eps_byte, which is held fixed (0.5 pJ/op, 28 pJ/byte). The summary should say 'speedup depends only on the ridge point; energy additionally uses a fixed op-to-byte energy ratio'.)

## What it means for us

Pando, as printed, verifies one tree of N rows per round in a single target pass, with N tested from 8 to 128, and reports speed as the best tree at 16 rows and 64 rows. The paper also argues that tree verification stays weight-bound up to about 64 nodes on the devices it models, which matches the group's stated row-cost regime, but it does not measure any row cost on the group's hardware. Its acceptance rule is target sampling with pre-drawn noise, which is lossless for the target model, and the paper tests only bf16 Qwen3-8B, so nothing here shows what survives 4-bit quantization. Its drafter depends on a trained DSpark Markov head for the specific target (here DeepSpec checkpoints for Qwen3-8B), so any use with the group's target would need that head to exist for it.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: Pando
- As recorded (venue, year): not recorded
- Repo says: 'Pando applies sampling-noise-aware pruning to parallel draft trees and models the edge hardware tradeoff.' 'Pando's sampling-noise advantage needs a sampling workload.'
- How the repo got this: no per-paper statement (Nov 30 update header only)

## Cited in

- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2611.32269 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2611.32269v1; a second reader confirmed 12 of 12 numbers; sections seen: Read through the HTML page in two WebFetch calls (the first stopped at character 39956, the second read from that offset). Verbatim text: Abstract; 1 Introduction; 2 Background; 3 Noise-Coupled Parallel Tree Drafting (3.1 Drafting under a computational budget of N nodes; 3.2 Pruning is blind to the sample; 3.3 Noise-coupled scoring; 3.4 Losslessness; 3.5 Computational overhead); 4 Methodology (4.1 Speedup and energy reduction; 4.2 Acceptance measurement; 4.3 Computational cost model); 5 Acceptance Length Across Computational Budgets (5.1 Acceptance against the computational budget; 5.2 Noise-coupled pruning); 6 Computational Cost of Iterations (6.1 Three regions of the computational cost map; 6.2 System implications); 7 End-to-End Speedup and Energy (7.1 Speed and energy across computational budgets; 7.2 Comparison with an autoregressive drafter); 8 Related Work; 9 Conclusion; References (verbatim up to about 'Zhang et al. (2025)'). The body (sections 1 to 9) is complete. Not read verbatim: the rest of the reference list and Appendices A (Noise Coupling Details), B (Acceptance Length per Benchmark), C (Devices and Computational Cost of Verification) and D (Accuracy of the Computational Cost Model). For those I only have a model-extracted summary from the fetch tool, so any claim resting on them is marked as summary-based. The Table 1 and Table 2 values come from that summary, not from the printed table. The paper has no separate Limitations heading in the verbatim body. The page contained no instructions aimed at me.
- 2026-12-11: arXiv returned this title for 2611.32269 (lab/fetch.py); nothing was read.
