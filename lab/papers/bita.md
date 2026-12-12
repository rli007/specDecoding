---
key: bita
title: BiTA: Bi-Directional Tuning for Lossless Acceleration in Large Language Models
authors: Feng Lin, Hanling Yi, Hongbin Li et al.
year: 2024
id: arXiv:2401.12522
url: https://arxiv.org/abs/2401.12522
identity: verified 2026-12-11
depth: read
checked: 2026-12-01
bears_on: drafters, rows
one_line: Proposes BiTA, a parameter-efficient tuning module that lets an LLM draft and verify tokens in parallel for lossless speedup.
---

## What it does

Corrected by the second reader: Most of the summary is supported by the paper: frozen base model, trainable prompt and mask tokens, mask tokens predicting several future tokens, self-generated greedy training data, top-k candidates with only top-1 children expanded, tree attention with a mask-token group per node, greedy-identical output, and 'memory-bandwidth cost' as the stated bottleneck. Two points need fixing. (1) The paper says self-generated data makes the SAR output distribution 'closely aligns' with the AR outputs. It does not say the draft tokens 'match' the target's distribution. (2) 'Soft prompts applied in every transformer block' is not stated in the text I read. The paper describes 'deep soft prompting from prefix tuning' and 'prefix soft prompt tokens', so 'every block' is an inference, not a quoted fact. The claim that the paper measures no bandwidth is consistent with the text I read, which reports only speedup and tokens per second. (The first reader had written: BiTA is a plug-in for a frozen autoregressive LLM. It adds trainable prompt tokens (soft prompts applied in every transformer block, which the paper calls deep prompting) and trainable mask tokens; the mask tokens are trained to predict the next several future tokens in one pass, so the model emits draft candidates alongside its normal next-token output. Training uses the target model's own greedy answers to SFT-style questions, so draft tokens match the target's own output distribution. At inference, the draft candidates are arranged into a tree, with top-k predictions per mask token, but only children of the top-1 candidate are expanded. A tree-based attention mask lets the draft tokens, the mask groups and the current context be verified and extended in one forward pass, with a fixed mask-token group attached to each node. Accepted tokens are the greedy-matching prefix of the tree, so output matches greedy autoregressive decoding. The speedup comes from fewer forward passes per generated token; the paper says the bottleneck is "memory-bandwidth cost" rather than computation, which justifies the extra tokens per pass, but it measures no bandwidth directly.)

## Setup

Target models: LLaMA-2 chat 7B, 13B, 70B; Vicuna 7B, 13B, 33B; Falcon-40B-Chat. No separate draft model. Precision: not stated; no quantized model is evaluated. Hardware: NVIDIA A800 80GB; one GPU for models up to 13B, eight GPUs for larger; batch size 1 (Section 4.1.3). Serving stack: Hugging Face Transformers AR baseline for evaluation; Text Generation Inference used to generate training answers (Appendix A). Training: 4 servers with 8 A800 each, cosine LR from 3e-2, batch 128, 4 epochs (8 for Falcon), prompt tokens 16, mask tokens 3 (up to 13B) or 4 (larger), top-5 predictions per mask token (Section 4.1.2). Baselines: HF AssistGen, SpecDec, Self-SpecDec, Lookahead (Table 2); Medusa (Figure 7); straightforward and fully tree-based decoding (Tables 4 and 9). Datasets: training questions from LIMA, Alpaca-GPT4, CodeAlpaca, OpenPlatypus and a 50k subset of CIP; evaluation on XSum, MT-Bench, CIP test and HumanEval-X (Section 4.1.1).

## Numbers

- 2.72: MT-Bench greedy speedup (tokens/s vs AR baseline), BiTA on LLaMA-2-70B-Chat (Table 1 and Table 2)
- 2.38: MT-Bench greedy speedup, BiTA on LLaMA-2-7B (Table 1 and Table 2)
- 2.19 / 2.29 / 2.73: LLaMA-2-7B speedup on XSum / CIP / HumanEval-X, BiTA (Table 1)
- 1.82 / 2.38 / 2.23: LLaMA-2-7B MT-Bench: straightforward decoding / efficient tree (BiTA) / best fully tree (k=2) (Table 4, Section 4.3.4)
- 1.63 / 2.19 / 2.02: LLaMA-2-7B XSum: straightforward / efficient tree (BiTA) / best fully tree (k=2) (Table 4)
- 1.94 to 2.29 (CIP); 2.12 to 2.73 (HumanEval-X): LLaMA-2-7B: mask tokens only vs bi-directional tuning (mask plus deep prompts); shallow prompts give 2.01 and 2.31 (Table 3, Section 4.3.1)
- 1.95 to 2.19 (XSum); 2.00 to 2.38 (MT-Bench): LLaMA-2-7B: mask tokens only vs bi-directional tuning (Table 8 (Appendix C.2))
- 1.53 (HF AssistGen), 1.79 (SpecDec), 1.15 (Self-SpecDec, 70B): Competing speculative methods on MT-Bench, LLaMA-2-70B; SpecDec and AssistGen use LLaMA-2-7B as draft (Table 2, Section 4.2.2)
- 1.70 (7B), 1.22 (70B): A competing method on MT-Bench; its row label is cut off in the page, so it is unidentified (Table 2)
- 19% to 32%: Improvement of BiTA over Medusa on MT-Bench across Vicuna 7B/13B/33B; the paper says the gap may be unreliable due to differing settings (Section 4.2.2, Figure 7 (values not in text))
- 2.29 / 2.14 / 2.73 / 2.58: LLaMA-2-7B on CIP and HumanEval-X: efficient tree (BiTA) vs fully tree k=2 (Table 9 (Appendix C.3))
- 0.06% (7B), about 10x less (70B); the intro says as few as 0.01%: Share of total parameters that are trainable prompt and mask embeddings (Section 4.2.1; Section 1 contribution list)
- about 7 hours on 4 servers x 8 A800 (32 GPUs): Training time for a 7B base model (Section 4.1.2)
- approx. 150k (Falcon) and 300k (LLaMA-2/Vicuna) samples per epoch: Size of self-generated training set (Appendix A)

## Limits the paper states

- The paper has no dedicated limitations section in the text read. Its own caveats: the Medusa comparison 'may not be entirely reliable due to potential differences in experimental settings' (Section 4.2.2). More prompt tokens add 'a slight increase in computational complexity' (Section 4.3.2), and more mask tokens add 'heavier computational overhead, slowing down model inference' (Section 4.3.3).
- HF AssistGen and SpecDec could not be run for LLaMA-2-7B because no compact draft model with a similar distribution was found (Section 4.2.2).
- The 'lossless' claim is stated for greedy sampling only (Abstract; Table 1 caption; Section 4.1.3).
- Evaluation is at batch size 1 only (Section 4.1.3). No measurement under quantization, batching or memory-bandwidth limits is reported.
- Speedups are reported as ratios of tokens per second, not as separate latency, memory-traffic or FLOP numbers.

## Answers to our questions

- 1. Does the method avoid reading some of the model's weights for some tokens, and does it report measured latency or memory traffic, or only FLOP counts? No. The method does not skip weights, neurons, heads or layers. Every step runs the full frozen model over the query, accepted tokens, draft tree and mask tokens (Section 3.2; Algorithm 1). The paper reports only speedup as tokens per second relative to the AR baseline on A800 GPUs (Section 4.1.3). It reports no latency breakdown, no memory-traffic figure and no FLOP count. Its memory-bandwidth point is stated qualitatively (Section 3.2). (Section 3.2; Section 4.1.3; Section 4.3.2-4.3.3; Algorithm 1)
- 2. What agreement with the unmodified model does it report (token match, perplexity, task score), and at what sparsity or skip fraction? No separate agreement metric is reported. The paper claims outputs identical to the autoregressive model under greedy sampling (Abstract; contribution list in Section 1). No sparsity or skip fraction applies, because nothing is skipped. (Abstract; Section 1 (contribution list); Section 4.1.3)
- 3. Is the set of skipped units chosen before the layer's weights are read, or after part of the layer is computed? What does the predictor cost? Not applicable; the method skips no units. Draft candidates come from the top-k logits of the mask tokens within the same forward pass that verifies the previous candidates (Algorithm 1, lines 12 and 35). There is no separate predictor. The added cost is the extra prompt and mask tokens, described only qualitatively; no measured number is given. (Section 3.2; Algorithm 1; Section 4.3.2-4.3.3)
- 4. Does it keep the model frozen, or require training or fine-tuning, and how much? The base model stays frozen; only prompt and mask embeddings are trained (Section 3.1). Trainable parameters are about 0.06% of a 7B model and about 10 times fewer at 70B (Section 4.2.1). Training uses cosine LR starting at 3e-2, batch 128, 4 epochs (8 for Falcon), with about 7 hours for a 7B model on 32 A800 GPUs (Section 4.1.2). Training data are the target model's own greedy answers to SFT questions (Section 3.1; Appendix A). (Section 3.1; Section 4.1.2; Section 4.2.1; Appendix A)
- 5. Is there a periodic or deferred full-model check that restores the exact output, and how are rollbacks handled? No periodic or deferred check is described. Verification happens every step in the same pass. Rejected candidates and their successors are discarded, and the model's prediction at the last accepted position is used as the next token (Section 3.2; Algorithm 1, lines 14-34). The paper does not describe cache handling for rollbacks. (Section 3.2; Algorithm 1)
- 6. Is anything measured on a quantized model (8 bits or fewer) or on memory-bandwidth-bound hardware? Not stated. No quantized model is evaluated. Hardware is NVIDIA A800 80GB, with one GPU for models up to 13B and eight for larger models (Section 4.1.3). Precision of the evaluated models is not stated. The memory-bandwidth argument is qualitative only (Section 3.2); no bandwidth measurement is reported. (Section 4.1.3; Section 3.2)

## The repo's earlier statements, checked against the paper

- **confirmed**: BiTA is a parameter-efficient tuning module that lets an LLM draft and verify tokens in parallel for lossless speedup. (The base model is frozen and only prompt and mask embeddings are trained (Section 3.1; about 0.06% of 7B parameters, Section 4.2.1). Drafting and verification happen in one forward pass (Section 3.2). 'Lossless' is stated for greedy sampling only (Abstract).)
- **corrected by the second reader**: the first reader's summary of the method (Most of the summary is supported by the paper: frozen base model, trainable prompt and mask tokens, mask tokens predicting several future tokens, self-generated greedy training data, top-k candidates with only top-1 children expanded, tree attention with a mask-token group per node, greedy-identical output, and 'memory-bandwidth cost' as the stated bottleneck. Two points need fixing. (1) The paper says self-generated data makes the SAR output distribution 'closely aligns' with the AR outputs. It does not say the draft tokens 'match' the target's distribution. (2) 'Soft prompts applied in every transformer block' is not stated in the text I read. The paper describes 'deep soft prompting from prefix tuning' and 'prefix soft prompt tokens', so 'every block' is an inference, not a quoted fact. The claim that the paper measures no bandwidth is consistent with the text I read, which reports only speedup and tokens per second.)

## What it means for us

BiTA does not reduce the weights read per target pass; each pass still streams the full target, and it adds mask-token groups and draft rows. Using the paper's notation (Algorithm 1 uses M x (n*k+1) mask groups; Section 4.1.2 defaults k=5, n=3 or 4; Appendix B gives n mask tokens per candidate and the last token), my own arithmetic gives about 63 extra rows at n=3 and about 104 at n=4. This is derived, not reported by the paper. Drafting has no separate pass: draft tokens come from the mask-token outputs of the same forward pass, and the acceptance rule is greedy exact match along the top-1 chain. The paper measures nothing under quantization or bandwidth limits, so it does not show whether a 4-bit target changes these results.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: BiTA [outside assigned sources]; BiTA
- As recorded (venue, year): not recorded
- Repo says: 'uses frozen-model prompt/mask tokens and separates their attention from ordinary tokens'.
- How the repo got this: no statement

## Cited in

- research2/specmquant_20260929/briefing/spare_rows_research.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2401.12522 (lab/fetch.py); nothing was read.
- 2026-11-30: abstract page opened; title and identifier confirmed
- 2026-12-01: full text read at https://arxiv.org/html/2401.12522v2 (fetched in two parts: characters 0 to 39956, then from offset 39956 to the end of the page; the second part read verbatim); a second reader confirmed 14 of 14 numbers; sections seen: Read in full as verbatim page text across both parts, in order: Abstract; 1 Introduction; 2 Related Work (2.1 LLM Acceleration, 2.2 Speculative Decoding, 2.3 Prompt Tuning); 3 Method (3.1 Bi-directional Tuning, 3.2 Streamlined Generation & Verification); 4 Experiments (4.1.1 Datasets, 4.1.2 Implementation Details, 4.1.3 Evaluation Settings, 4.2.1 Speedup Across Diverse LLMs and Tasks, 4.2.2 Comparison with Speculative Decoding, 4.3.1 Impact of Prompting Design, 4.3.2 Speedup vs. Prompt Tokens, 4.3.3 Speedup vs. Mask Tokens, 4.3.4 Superiority of Efficient Tree-based Decoding); 5 Conclusion; References; Appendix A; Appendix B; Appendix C (C.1, C.2, C.3); Algorithm 1; end of page (LaTeXML footer). Not seen: the figures as images (Figures 1-10 were available only as captions or in-text descriptions). The first fetch's model-generated summary claimed the page began mid-Table 2 and lacked Sections 3 and 4.1-4.2; that is contradicted by the verbatim text, so I did not use the summary for any reported item. Table 2's row labels for Lookahead and the row ending in "b8)" are cut off in the page, so those baselines are unidentified.
- 2026-12-11: arXiv returned this title for 2401.12522 (lab/fetch.py); nothing was read.
