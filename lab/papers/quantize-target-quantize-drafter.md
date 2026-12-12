---
key: quantize-target-quantize-drafter
title: Quantize the Target, Quantize the Drafter: Efficient Inference with Qwen3.5-4B
authors: Jaeyeon Kim, Jewon Lee, Bo-Kyeong Kim
year: 2026
id: arXiv:2607.04244
url: https://arxiv.org/abs/2607.04244
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: quantization, drafters
one_line: It builds a quantized Qwen3.5-4B target with a quantized, sliding-window block-diffusion drafter for speculative decoding on an A10G.
---

## What it does

The target is Qwen3.5-4B. It is first post-training-quantized to INT4 (AWQ checkpoint, W4A16 format), then recovered with quantization-aware distillation (QAD) that keeps the original quantization grid and updates only the dequantized weights. A 5-layer block-diffusion DFlash drafter is trained in two stages: first from random init against the BF16 target, then fine-tuned against the INT4 target. The drafter reads hidden states from several target layers and predicts the masked positions of one 16-token block after an anchor token in a single forward pass. The drafter is then GPTQ-quantized to INT4 and given sliding-window attention (window 1024 or 2048) that limits attention cost while keeping the KV cache full. Speed comes from cheaper target weights (4-bit), a drafter that proposes a block per step, and a cheaper drafter step. The paper says verification is lossless, so the output matches the target's own decoding.

## Setup

Target: Qwen3.5-4B. The BF16 model is the teacher and baseline. The INT4 student is from the cyankiwi AWQ checkpoint and is served in W4A16 compressed-tensors format. Drafter: DFlash, 5 layers, hidden size 2,560, block size 16, about 537M BF16 parameters, later GPTQ INT4 (group size 128). Drafter SWA window 1024 or 2048. Quantization: target INT4 AWQ then QAD; drafter compared as RTN, AWQ and GPTQ INT4. Hardware: the competition runs on an AWS g5.xlarge with one NVIDIA A10G (24 GB). Table 1 reports the leaderboard result as the A10G evaluation setting. Tables 2 and 6 latencies were measured on an NVIDIA RTX 5000 Ada because an A10G was unavailable (Section 3.4). Serving stack: not stated. Baselines: the unoptimized BF16 Qwen3.5-4B, and the public Qwen3.5-4B-DFlash checkpoint with a BF16 target (acceptance 5.69, Table 4 footnote). Datasets: training data regenerated from Nemotron-Post-Training-Dataset-v2 (220K for QAD and Stage 1, 400K for Stage 2 and drafter PTQ calibration); QAD validation on SciQ, BoolQ, PIQA, HellaSwag; accuracy on MMLU-Pro, IFEval, GPQA-Diamond; acceptance length on GSM8K, HumanEval, LongBench v2 (64 prompts each, 256-token cap); latency on LongBench v2 (5 warm-up, 50 measured).

## Numbers

- 6.978x: Average speedup over the unoptimized BF16 baseline on the A10G evaluation setting (the leaderboard entry), Qwen3.5-4B (Table 1 (Section 2))
- 2.16x: Average speedup of the +INT4 target row (AWQ then QAD) over the BF16 baseline, on RTX 5000 Ada. The row sits before the drafter is added, but the paper does not state whether speculative decoding is on in this row (Table 2 (Section 2.2))
- 3.32x: Average speedup after adding the BF16 drafter (two-step training), cumulative ladder, RTX 5000 Ada (Table 2 (Section 2.2))
- 3.55x: Average speedup after adding the INT4 (GPTQ) drafter, cumulative, RTX 5000 Ada. Final ladder row is 3.57x with SWA (Table 2 (Section 2.2))
- 0.6610 (INT4 PTQ+QAD) vs 0.6804 (BF16); 0.6557 (INT4 PTQ): MMLU-Pro accuracy of the target. Required gate is 0.621 (Table 3 (Section 3.4))
- 0.8285 (INT4 PTQ+QAD) vs 0.8249 (BF16); 0.8046 (INT4 PTQ): IFEval accuracy of the target. Required gate is 0.814 (Table 3 (Section 3.4))
- 0.6626 +/- 0.0207 (INT4 PTQ+QAD) vs 0.6798 +/- 0.0210 (BF16): GPQA-Diamond accuracy, mean of five runs. Required gate is 0.630 (Table 3 (Section 3.4))
- 5.03 (Stage 2) vs 4.97 (direct INT4 training) vs 4.92 (Stage 1, BF16 target): Mean acceptance length of the drafter, averaged over GSM8K, HumanEval, LongBench v2, on the INT4 target for Stage 2 and direct training (Table 4 (Section 3.4 and Section 4))
- 5.69: Mean acceptance length of the public Qwen3.5-4B DFlash checkpoint with a BF16 target, averaged over three benchmarks (Table 4 footnote)
- 4.98 (INT4 GPTQ drafter) vs 5.03 (BF16 drafter); 4.91 (INT4 RTN): Mean acceptance length of the quantized drafter, averaged over three benchmarks (Table 5 (Section 4))
- Long (8192/256): 2290.0 ms (full attention) vs 1966.0 ms (SWA 2048), W4 target and drafter. Medium (2048/256) with SWA 1024: 1318.4 ms vs 1232.4 ms full attention: End-to-end latency. Shows SWA helps long input and hurts medium input in this setting (Table 6 (Section 3.4 and Section 4))

## Limits the paper states

- The paper has no dedicated limitations section. Stated constraints: the A10G was unavailable, so the latency ablations (Tables 2 and 6) were measured on an RTX 5000 Ada (Section 3.4).
- The exact official competition prompts are not public. Acceptance length was measured on GSM8K, HumanEval, and LongBench v2 with 64 prompts each and a 256-token cap, not on the official prompts (Section 3.4).
- Smaller SWA windows (512 or 256 tokens) are less effective because the reduced context can lower acceptance length (Section 4).
- The paper does not say whether the final quality numbers in Table 1 (MMLU-Pro 0.659, IFEval 0.845, GPQA-Diamond 0.667) were measured on the full speculative system or on the target alone. Table 3 reports only the target models.
- Observation, not stated by the paper: the BF16 baseline numbers differ across tables. Table 1 gives MMLU-Pro 0.690, IFEval 0.857, GPQA 0.700, and latencies 2582/5441/6576 ms. Table 3 gives 0.6804/0.8249/0.6798, and Table 2 gives 2487/5167/5692 ms. The paper does not reconcile these. Table 2's cumulative ladder tops out at 3.57x on RTX 5000 Ada, while the headline 6.978x is on A10G, and the paper does not explain the gap.

## Answers to our questions

- 1. Passes over target weights per round; does the method reduce target work per accepted token? Not stated: the paper gives no count of target passes per round. Target work per pass is reduced only by lower precision: the target is INT4 (W4A16). The paper describes no skipped layers, sparsity, or partial or periodic verification. The drafter proposes a block in a single forward pass, and the target verifies the proposal 'in parallel' (Section 2.2). (Sections 2.1 and 2.2; Section 3.1)
- 2. How many candidate tokens does one verification pass check, and how are they chosen? Not a tree in the paper. The drafter produces one linear block of 16 tokens (block size 16) after an anchor token. The drafter is conditioned on hidden states from several target layers. The paper does not say whether all 16 positions are verified in each pass, and it does not describe the verification or acceptance procedure. (Section 2.2; Section 3.2)
- 3. Is the output identical to the target's own output (lossless), or approximate? How is quality measured and how much is lost? The paper says the speculative decoding step is lossless ('speculative decoding step is lossless'). Quality is measured on MMLU-Pro, IFEval and GPQA-Diamond. Loss from quantization is shown on the target alone: INT4 PTQ+QAD versus BF16 gives MMLU-Pro 0.6610 vs 0.6804, IFEval 0.8285 vs 0.8249, GPQA-Diamond 0.6626 vs 0.6798. Quantization loss is not measured on the full system beyond Table 1. (Section 4 (Target-model QAD); Table 3; Section 3.4)
- 4. Drafter size, passes per round, extra parameters, and drafting cost relative to the target? 5-layer DFlash drafter, hidden size 2,560, block size 16, about 537M BF16 parameters. One forward pass per round for the block. Later GPTQ INT4 (group size 128) with a 1024 or 2048 SWA window. Drafting cost relative to the target is not given as a ratio. The paper says the drafter runs at every speculative step and that quantizing it improves overall speed (3.32x to 3.55x in Table 2). (Section 3.2; Section 3.3; Section 4 (Drafter PTQ); Table 2)
- 5. Which target models, quantization formats and hardware were measured? Any result on Llama-3.1-8B or a 4-bit target? Only Qwen3.5-4B. Target quantization: INT4 AWQ checkpoint with QAD, W4A16 format. Drafter quantization: INT4 RTN, AWQ and GPTQ. Hardware: A10G cited as the competition evaluation setting (Table 1 caption); latency ablations on RTX 5000 Ada. Llama-3.1-8B is not in the paper. Yes, there is a 4-bit target result (INT4 target). (Section 1; Section 2.1; Section 3.4; Table 1 caption; Table 2 caption; Table 5)
- 6. Headline gain over its strongest baseline, and which baseline? Headline: 6.978x average speedup over the unoptimized BF16 Qwen3.5-4B on the A10G setting. The only speed baseline in the paper is the unoptimized BF16 model; no other system is compared. The ladder in Table 2 reaches 3.57x on RTX 5000 Ada, and the paper does not reconcile it with the 6.978x headline. (Table 1; Table 2)
- 7. Does the paper say how verification cost grows with the number of tokens verified at once, or treat verification as one flat cost? Not stated. The paper gives no verification cost model and does not discuss how verification cost scales with tokens verified at once. (Section 2.2; Section 4)

## The repo's earlier statements, checked against the paper

- **confirmed**: Adapts a block drafter to a quantized target (Stage 2 fine-tunes the Stage-1 DFlash drafter on the QAD-applied INT4 target, using 400K regenerated conversations (Section 3.2; Section 2.2).)
- **confirmed**: quantizes the drafter (The drafter is quantized with GPTQ to group-wise symmetric INT4, group size 128 (Section 3.3; Section 2.3). Tables 5 and 2 report the effect.)
- **confirmed**: uses sliding-window attention on A10G (SWA is used with a 1024 or 2048 window on the drafter (Section 2.3; Section 3.3). A10G is the competition setting and the leaderboard framing (Section 1; Table 1 caption). The SWA latency numbers in Table 6 were measured on an RTX 5000 Ada, not the A10G (Section 3.4).)
- **confirmed**: The report's combined gain is not a quantization-only ablation (The 6.978x headline combines the INT4 target, the drafter, its quantization and SWA. Table 2 is a cumulative ladder, and its first added row (INT4 target, 2.16x) is the only quantization-only step. Table 2 does not say whether that row includes speculative decoding, and the 6.978x headline is not in the ladder.)

## What it means for us

["The paper's one 4-bit target result is a 2.16x average speedup from the INT4 target as the first ladder step (Table 2, RTX 5000 Ada), and its drafter is a linear 16-token block rather than a tree. Its lossless claim covers only the verification step, and it reports no verification cost model.", "Its drafter is about 537M BF16 parameters (5 layers), and quantizing that drafter to INT4 moved the Table 2 ladder from 3.32x to 3.55x, with acceptance length barely changed (4.98 vs 5.03, Table 5). SWA with a 1024 or 2048 window helped long input and hurt medium input (Table 6).", "Only Qwen3.5-4B was measured. The paper gives no serving stack and no drafting-to-target cost ratio, and its speedups are measured on an RTX 5000 Ada for the ablations and on an A10G only for the headline entry."]

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: 'Quantize the Target, Quantize the Drafter' [outside assigned sources]; Quantize the Target, Quantize the Drafter
- As recorded (venue, year): 2026 report
- Repo says: 'Adapts a block drafter to a quantized target, quantizes the drafter, and uses sliding-window attention on A10G'; 'The report's combined gain is not a quantization-only ablation.'
- How the repo got this: no per-paper statement

## Cited in

- deliverables/research_map_20261027/report_index.json (mirror)
- docs/sd_quant_hardware_research_notebook_2026-09-23.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2607.04244 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2607.04244v2; a second reader confirmed 11 of 11 numbers; sections seen: Full text read. The fetch returned 32,085 characters with no cut or summary note. Section headings in order: Abstract; 1 Competition Overview; 2 Our Approach (2.1 Target Model Optimization with QAD; 2.2 Speculative Decoding with DFlash; 2.3 Drafter Optimization with PTQ and SWA); 3 Experimental Setup (3.1 Target-Model QAD; 3.2 Drafter Training; 3.3 Drafter Optimization; 3.4 Evaluation); 4 Results; 5 Conclusion; Acknowledgments; References. Tables 1 to 6 are all present. The page also showed an ICML-style layout warning and a LaTeXML footer; these are rendering artifacts, not paper content. I also fetched the abstract page https://arxiv.org/abs/2607.04244 in parallel as a fallback. It was not needed, and I used it only to confirm the v2 date and the full-text link.
- 2026-12-11: arXiv returned this title for 2607.04244 (lab/fetch.py); nothing was read.
