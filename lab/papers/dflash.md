---
key: dflash
title: DFlash: Block Diffusion for Flash Speculative Decoding
authors: Jian Chen, Yesheng Liang, Zhijian Liu
year: 2026
id: arXiv:2602.06036
url: https://arxiv.org/abs/2602.06036
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: drafters, rows
one_line: The paper introduces DFlash, a block-diffusion drafter that proposes a whole block in one pass, conditioned on target-model features.
---

## What it does

Corrected by the second reader: Keep the first five sentences, which the page supports (Sections 3.2, 4.1, 4.2, A.3, 5, 5.5.2). Drop or rewrite the last sentence. The page does not discuss the target's per-pass work, so 'does not reduce the target's own work per pass' is an inference, not a reported finding. Section 5.5.4 says large blocks 'can increase verification cost' in compute-bound settings, so verification cost depends on block size. Also, 'drafting time stays roughly flat as the block grows' should carry Section 3.2's qualifier 'for moderate block sizes', and the depth argument is about draft layers rather than block growth. (The first reader had written: DFlash is a speculative decoding framework in which a small block-diffusion drafter proposes a block of tokens in a single parallel forward pass, rather than running several sequential drafter steps (Sections 3.2 and 4.1). The drafter is conditioned on the target model's hidden features: states from five target layers are taken during the target's prefill pass, fused by one projection, and injected as extra Key and Value entries into every draft layer (KV injection, Section 4.1 and A.3). Each block starts from a clean anchor token, the target's bonus token from the previous verification, and the drafter predicts the following block_size minus 1 tokens in parallel (Section 4.2). The paper's speedup argument is that drafting time stays roughly flat as the block grows, so a deeper drafter can be afforded and its acceptance length rises (Sections 3.2 and 5.5.2). The target still runs standard speculative verification each round, and the paper does not reduce the target's own work per pass.)

## Setup

Targets: LLaMA-3.1-8B-Instruct (Table 5), Qwen3-4B, Qwen3-8B and Qwen3-Coder-30B-A3B (Tables 1 to 3), Qwen3.5-4B, 9B, 27B and 35B-A3B, Qwen3-Coder-Next, and GPT-OSS-20B and 120B (Table 11). Drafter: 5 layers (8 for Qwen3-Coder), block size 16 (10 for LLaMA-3.1), embedding and LM head shared with and frozen to the target (Sections 4.2 and 5). Precision: BF16 is mentioned only in the memory calculation for Qwen3.5-35B-A3B (A.3). No quantized or 4-bit target appears. Hardware: NVIDIA H200 for most experiments (Section 5); single B200 for SGLang runs (Sections 5.3, 5.5.1, A.4); hardware for the vLLM run (Table 12) is not stated. Serving stacks: Transformers backend (Tables 1 and 2, Figure 1), SGLang with FA4 backend (Table 3) and FlashInfer with Spec-v1 (Table 5), and vLLM (Table 12). Baselines: autoregressive decoding; EAGLE-3 with 16 or 60 draft tokens, 7 draft steps and top-k 10 (Section 5.1); EAGLE-3-5L (Table 9); MTP (Table 11). Training data: about 800K target-generated samples from Nemotron Post-Training Dataset V2 and CodeAlpaca (Section 5); 100K subsets for ablations; UltraChat and ShareGPT for LLaMA (Section 5.5.1). Evaluation: GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, MT-Bench and Alpaca, with greedy and temperature 1 (Tables 1 and 2).

## Numbers

- 4.86× (τ 6.49), vs EAGLE-3 (60) 2.02× (τ 3.40) and EAGLE-3 (16) 1.76× (τ 2.96): Average speedup over autoregressive decoding, greedy, Qwen3-8B, Transformers backend, thinking off, 7 benchmarks (Table 1)
- 4.03× (τ 5.48) vs EAGLE-3 (60) 1.88×: Average speedup, temperature 1, Qwen3-8B, same setup (Table 1)
- 4.17× to 4.64× (τ 5.17 to 5.82): Speedup with thinking mode enabled, greedy, Qwen3-8B, on GPQA, MATH-500 and AIME25 (4.64× on MATH-500 is the highest) (Table 2 (Section 5.2))
- Qwen3-8B Math500: 230 to 1175 tok/s at concurrency 1 (5.1×, τ 8.01); 2.8× at concurrency 32: Throughput and speedup on SGLang, FA4 backend, single B200, Qwen3-8B (Table 3 (Section 5.3))
- GSM8K 2.4× (τ 4.32) vs EAGLE-3 (60) 1.9× (τ 4.55); HumanEval 2.8× (τ 4.91): LLaMA-3.1-8B-Instruct, concurrency 1, SGLang FlashInfer, single B200, DFlash block size 10 vs EAGLE-3 with 10 or 60 draft tokens (Table 5 (Section 5.5.1))
- GSM8K at concurrency 32: DFlash 1.6× vs EAGLE-3 (60) 0.6×: Same LLaMA-3.1-8B-Instruct SGLang setting, high concurrency (Table 5 (Section 5.5.1))
- Math500 4.71× (τ 5.99) for 5 layers; 4.64× (τ 6.33) for 8 layers: Draft depth ablation, block size 16, Math500, the 5-layer model has the best average speedup (Table 6 (Section 5.5.2))
- Math500 4.64× (τ 6.33) at train and test block 16; 3.97× (τ 5.21) at block 8 for both: Training versus inference block size, 8-layer drafter, Math500 (Table 8 (Section 5.5.4))
- GSM8K on Qwen3-4B: KV injection 3.3× (τ 4.2); input fusion 2.9× (τ 3.5); EAGLE-3-5L 2.1× (τ 4.2): Target-feature injection ablation, 5-layer drafter, block size 8 (Table 9 (Section 5.5.5))
- Math500 3.73× (τ 4.61) without any target features: 5-layer block-diffusion drafter with no target conditioning, greedy, Qwen3-based setting (Table 10 (Appendix A.2))
- Qwen3.5-9B on SGLang, Math500: DFlash 3.5× (τ 7.3) vs MTP 1.7× (τ 6.7): Speedup on a newer target, concurrency 8, against the native MTP baseline (Table 11 (Appendix A.4))
- 849 tok/s at concurrency 1 (4.0×); 5096 tok/s (3.2×) at concurrency 8: DFlash throughput on Qwen3.5-9B under vLLM, Math500 (Table 12 (Appendix A.4))
- Math500 4.69× (τ 5.64) with random anchors vs 4.13× (τ 4.94) standard: Training block construction ablation, 3-layer drafter, block size 16 (Table 13 (Appendix A.5.2))

## Not confirmed

A second reading could not find these on the page. Do not quote them.

- 6.08× (τ 7.87) on MBPP? no: 6.08× on MATH-500 and 6.09× on Qwen3-4B HumanEval-level peak values; highest printed cell is 6.09×, Qwen3-4B, greedy, the task column for Code (MBPP) row: Peak per-task speedup, greedy, Qwen3-4B and 8B, Transformers backend (Table 1 and Section 5.1)

## Limits the paper states

- Large blocks can increase verification cost in compute-bound settings such as large batch sizes; the paper suggests a smaller block size there (Section 5.5.4).
- Adaptive block-size scheduling is left to future work (Section 5.5.4).
- Deeper drafters raise acceptance length but add drafting latency, so the best depth depends on the deployment (Section 5.5.2).
- In offline training, storage for cached target hidden states grows linearly with the number of extracted features (Section 5.5.3).
- Other diffusion-based speculative decoding methods were not compared because no open-source implementation was available (Section 5).
- EAGLE-3 with tree size 60 is not compatible with Spec-v2 scheduling in SGLang, so the LLaMA comparison uses Spec-v1 (Section 5.5.1).
- The paper has no dedicated limitations section. No quantized-target or accuracy-loss analysis is given.
- Ablations are run with greedy decoding on a single H200 unless stated otherwise (Section 5.5).

## Answers to our questions

- 1. Target passes per round, and does the method reduce target work per accepted token? Not stated as a count. Verification is the standard speculative verification step, and the paper describes no skipped layers, sparsity, lower precision, or partial or periodic verification. The reduction is on the drafting side: the drafter runs one parallel forward pass per block (Eq. 3). The target does one prefill pass for features and then verifies each round. (Sections 3.1, 3.2 (Eq. 3), 4.1; Section 5.5.4 mentions verification cost only in passing)
- 2. How many candidate tokens does one verification pass check, and how are they chosen? One block per round, of block_size positions: 16 for Qwen3 (10 for LLaMA-3.1, 8 in some ablations). The anchor is the bonus token, so the drafter predicts block_size minus 1 tokens. The paper describes the block as a chain, with no tree structure for DFlash. EAGLE-3 baselines use trees of 16 or 60. The exact number of rows the target checks per pass is not stated beyond that. (Section 4.2 (anchor sampling and block_size minus 1), Section 4.1, Section 5 (block sizes), Section 5.1 (EAGLE-3 tree sizes), Table 1 caption)
- 3. Is the output identical to the target's output (lossless), or approximate? If approximate, how is quality measured and how much is lost? The abstract calls it lossless acceleration. The conclusion says speculative verification gives a guarantee of output quality. No output-equality test is reported. Quality is measured only as average acceptance length tau and wall-clock speedup, at greedy (temperature 0) and temperature 1. No task-accuracy numbers appear in the text read. (Abstract; Section 6 (Conclusion); Section 5.1 and Table 1 (temperature 0 and 1))
- 4. What is the drafter (size, passes per round, extra parameters), and how much does drafting cost relative to the target? Five layers (8 for Qwen3-Coder), with 3, 5 and 8 compared. One forward pass per block. It shares the embedding and LM head with the target, which are frozen, and only the draft transformer layers train. The extra parameter is a projection W_c in R^{D x 5D}, about 42 MB for Qwen3.5-35B-A3B against a roughly 70 GB target. Total drafter parameter count is not stated. Drafting cost relative to the target is not quantified as a ratio; Figure 3 plots draft cost, but its values are not in the text read. Temporary activation during decoding at block size 16 is below 400 KB. (Section 4.2 (shared embedding and LM head), Section 5 (implementation), Section 3.2 and Figure 3 caption, Appendix A.3)
- 5. Which target models, quantization formats, and hardware were measured? Any result on Llama-3.1-8B or a 4-bit target? Yes, Llama-3.1-8B-Instruct is measured (Table 5, SGLang, single B200, block size 10, against EAGLE-3). Targets are Qwen3 4B/8B/Coder-30B-A3B, Qwen3.5 4B/9B/27B/35B-A3B, Qwen3-Coder-Next, and GPT-OSS-20B/120B. Hardware is H200 for most runs and B200 for SGLang runs; the vLLM hardware is not stated. No quantized or 4-bit target is measured. BF16 appears only in a memory estimate. Llama precision is not stated. (Section 5 (Models and Implementation), Sections 5.3, 5.5.1, Table 5, Table 11, Table 12, Appendix A.3, Appendix A.4)
- 6. What is the headline gain over its strongest baseline, and which baseline is it? Headline: over 6x lossless acceleration across models and tasks (abstract), and up to 6.1x on Qwen3-8B (Introduction, Figure 1, Transformers backend). Versus EAGLE-3, the abstract says up to 2.5x higher speedup. In Table 1 (Qwen3-8B, greedy), the average is 4.86x for DFlash against 2.02x for EAGLE-3 with 60 tokens, a ratio of about 2.4x. The text's '2.4x over EAGLE-3 (16)' matches the ratio to the 60-token setting; against the 16-token row (1.76x) the ratio is about 2.8x. The strongest baseline is EAGLE-3 with a tree of 60 tokens. (Abstract; Section 1 (Introduction, Figure 1); Section 5.1 and Table 1)
- 7. Does the paper say how verification cost grows with the number of tokens verified at once, or treat verification as one flat cost? No scaling analysis. The paper says that large blocks can increase verification cost in compute-bound settings such as large batch sizes, and that a smaller block can help there. Verification is written as a generic term T_verify in the latency model. Section 5.1 says DFlash has substantially lower verification overhead than EAGLE-3 with 60 tokens, with no number. (Section 5.5.4; Section 3.1 (Eq. 1); Section 5.1)

## The repo's earlier statements, checked against the paper

- **confirmed**: DFlash uses target features and a block diffusion drafter to propose a block in one pass. (Section 4.1: all masked positions in a block are decoded in one forward pass, and target context features condition the drafter (KV injection).)
- **confirmed**: The paper includes Llama-3.1-8B. (Table 5 (Section 5.5.1) on LLaMA-3.1-8B-Instruct, SGLang, single B200, block size 10, against EAGLE-3. No quantized or 4-bit result.)
- **confirmed**: Five-layer drafter. (Default is 5 layers (Section 5 Implementation; 8 for Qwen3-Coder, per the same section). Table 6 caption says the 5-layer model has the best average speedup. LLaMA uses block size 10.)
- **confirmed**: Exports features from five target layers. (Section 5 says target hidden features are extracted from 5 layers uniformly selected between the second layer and the third-to-last layer. Section 4.1 says these are extracted during the prefill pass. The paper says 'extracted', not 'exported'.)
- **not in the paper**: Method name is used throughout research/ (not enumerated). (This is a claim about the group's own repository, which the paper cannot confirm. The paper names the method DFlash and links a code repo at github.com/z-lab/dflash.)
- **corrected by the second reader**: the first reader's summary of the method (Keep the first five sentences, which the page supports (Sections 3.2, 4.1, 4.2, A.3, 5, 5.5.2). Drop or rewrite the last sentence. The page does not discuss the target's per-pass work, so 'does not reduce the target's own work per pass' is an inference, not a reported finding. Section 5.5.4 says large blocks 'can increase verification cost' in compute-bound settings, so verification cost depends on block size. Also, 'drafting time stays roughly flat as the block grows' should carry Section 3.2's qualifier 'for moderate block sizes', and the depth argument is about draft layers rather than block growth.)

## What it means for us

The paper's savings are on the drafting side: one parallel forward pass per block, with block 16 giving 15 predicted tokens after the anchor, instead of sequential drafter steps. Each round still runs one full target verification pass, and the paper reports no reduction in target weight streaming or per-token target work. The paper tests no quantized or 4-bit target (its only precision mention is BF16 in a memory estimate), so what survives quantization is not answered here. Verification cost is discussed only qualitatively, with a warning that large blocks raise it in compute-bound regimes, so it does not directly address the 64-row budget.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: DFlash
- As recorded (venue, year): 'ICML'26' (memory note only); ICML'26 (memory note sd-frontier-survey-2026-10-08.md)
- Repo says: batch1 note: 'uses target features and a block diffusion drafter to propose a block in one pass'; 'its paper includes Llama-3.1-8B', five-layer drafter, exports features from five target layers. Method name is used throughout research/ (not enumerated).
- Repo says: '5-layer drafter, KV injection of 5 target layers, block 16 (10 for Llama)' (memory). 'proposes a token block in one feature-conditioned draft pass' (docs 09-07). 'uses target features and a block diffusion drafter to propose a block in one pass' (batch1). 'The native checkpoint was trained with block size ten (nine future tokens)' (future_features README). SGLang's DFlash 'is chain-only' (scripts/sglang_tree_harness.py).
- Numbers the repo attributes to it (unverified): batch1 note: 'On the paper's B200/SGLang GSM8K comparison, DFlash's mean acceptance is 4.32 versus 4.55 for 60-token EAGLE'. useful_compute_directions: Llama useful lengths 4.32/4.91/3.73 (GSM8K/HumanEval/Alpaca) vs 4.55/4.65/4.07 for 60-node EAGLE. Memory: Qwen3-8B tau 4.2-7.9 vs EAGLE-3 2.8-3.2; block 16 (10 for Llama).
- Numbers the repo attributes to it (unverified): Checkpoint '= 1.049B params'; 'Qwen3-8B tau 4.2-7.9 vs EAGLE-3 2.8-3.2; on Llama tau ~parity with 60-node EAGLE-3 (4.32/4.91/3.73 vs 4.55/4.65/4.07)' (memory). 'useful lengths 4.32/4.91/3.73 on GSM8K/HumanEval/Alpaca versus 4.55/4.65/4.07 for 60-node EAGLE' (useful_compute_directions). 'On the paper's B200/SGLang GSM8K comparison, DFlash's mean acceptance is 4.32 versus 4.55 for 60-token EAGLE' (batch1).
- How the repo got this: CLAIMS section D: found by web search, 'verify each before citing'. Memory: 'Web survey 2026-10-08'. useful_compute_directions: 'This is a research synthesis ... No new GPU runs or implementations of the cited methods were performed for this note.'
- How the repo got this: 'Web survey 2026-10-08'; useful_compute_directions links the 'DFlash Llama evaluation' (arXiv html v2) and the checkpoint config.json. No full-read statement. The checkpoint itself was run in the repo (frozen control 3.567 tokens/round).

## Cited in

- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/MEMORY.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/dflash-tree-replay-data-2026-11-12.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/eagle-dflash-model-pairs-2026-11-28.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-frontier-survey-2026-10-08.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/sd-quant-hw-directions-2026-09-23.md
- /Users/rli7/.claude/projects/-Users-rli7-Desktop-specDecoding/memory/vllm-harness-sweep-2026-11-13.md
- CLAIMS.md
- docs/repo_efficiency_audit_2026-09-07.md
- docs/repo_review_throughput_2026-09-07.md
- docs/standard_sd_stopping_and_chip_plan_2026-09-07.md
- research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md
- research2/specmquant_20260929/briefing/roofline_progress_summary.md
- research2/specmquant_20260929/briefing/useful_compute_directions.md
- research2/specmquant_20260929/experiments/future_features/README.md
- scripts/sglang_tree_harness.py
- scripts/vllm_harness.py
- tools/README.md
- tools/dflash_tree_policies.py
- tools/dflash_tree_replay.py
- tools/future_feature_probe.py
- tools/sd_targets.py

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2602.06036 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2602.06036v2 (read in two calls: the start of the page, then the same URL with offset 39956 to reach the end; the full text was read verbatim, so no numbers rest on the model-extracted summary); a second reader confirmed 13 of 14 numbers; sections seen: Full verbatim text read, from the abstract through the references and Appendix A.5.2. Section headings in order: Abstract; 1 Introduction (with a Conflict of Interest note); 2 Related Work (2.1 Speculative Decoding, 2.2 Diffusion Language Models, 2.3 Diffusion-based Speculative Decoding); 3 Preliminaries (3.1 Speculative Decoding Speedup, 3.2 Autoregressive vs. Diffusion Drafting; Figure 3 caption only); 4 Method (4.1 Inference; 4.2 Training); 5 Experiments (5.1 Instruct Models; 5.2 Reasoning Models; 5.3 Performance on Serving Frameworks; 5.4 Long Context Adaptation; 5.5 Ablation Study with 5.5.1 Training Data, 5.5.2 Number of Draft Layers, 5.5.3 Number of Target Hidden Features, 5.5.4 Training-Inference Time Block Size, 5.5.5 KV Injection vs. Input Fusion); 6 Conclusion; Acknowledgements; Impact Statement; References; Appendix A (A.1 Training Implementation; A.2 Diffusion Drafter without Target Feature; A.3 KV Injection Mechanism and Memory Overhead; A.4 Results on More Models and vLLM; A.5 Further Ablations, A.5.1 Loss Decay and A.5.2 Random Sampling of Masked Blocks). Not cut off at the end. Figures 1, 2, 3, 4 and 5 are seen only as captions and text; their plotted values are not in the text. The first fetch's tail was a model-extracted summary, and it wrongly said the page starts mid-sentence. I re-read that tail verbatim, so no claim here rests on the summary. The page contained no instructions addressed to the reader.
- 2026-12-11: arXiv returned this title for 2602.06036 (lab/fetch.py); nothing was read.
