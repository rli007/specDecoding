---
key: linearpatch
title: A Simple Linear Patch Revives Layer-Pruned Large Language Models
authors: Xinrui Chen, Haoli Bai, Tao Yuan et al.
year: 2025
id: arXiv:2505.24680
url: https://arxiv.org/abs/2505.24680
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: verification, acceptance
one_line: LinearPatch is a lightweight matrix-multiply patch that aligns activation statistics at the interface of a pruned layer to recover performance in layer-pruned LLMs.
---

## What it does

The paper is about layer pruning of standalone LLMs, not speculative decoding. Removing n consecutive layers leaves a hidden-state mismatch at the pruning interface, mainly a per-channel magnitude gap plus token-specific outliers. LinearPatch inserts one matrix P = H D H^T at that interface (Sec. 3.4, Eq. 9), where H is a Hadamard rotation and D a diagonal channel scale calibrated on 128 WikiText-2 sequences of length 2048 (Sec. 4.2). Because it is a single GEMM instead of three, it adds little inference cost (Sec. 3.4, Sec. 4.4). Optionally, P alone is fine-tuned with top-100 logit KL distillation on 5,000 WikiText-2 sentences, with all other weights frozen (Sec. 3.4, 4.2, App. F). The mechanism that cuts cost is the layer removal itself, which the paper keeps below 30% pruning. No tree, verification, acceptance, or quantization component appears.

## Setup

Target and models: LLaMA-2-7B and 13B, LLaMA-3-8B, Baichuan2-7B, DeepSeek-R1-Distill-Qwen-7B and Llama-8B (Sec. 4.1, Tables 1, 16). Table 7 links 'LLaMA-3-8B' to meta-llama/Llama-3.1-8B; the body text does not name Llama-3.1. Precision: no quantization experiments; the latency test uses float16 (Sec. 4.4). Hardware: a single NVIDIA V100 24GB; 30 seconds to initialize and about 30 minutes to fine-tune a 7B model (Sec. 4.2). Serving stack: none described; PPL and QA use lm_eval v0.4.4; MMLU uses the official code (App. B). Baselines: LLM-Pruner, SLEB, Shortened LLaMA (Taylor+), ShortGPT, LLM-Streamline (None or FFN+FT) (Sec. 4.1, Tables 1-4). Datasets: WikiText-2, C4, PTB perplexity; nine commonsense QA tasks; five-shot MMLU (App. B).

## Numbers

- 94.15% retained performance (QA): LinearPatch[L], training-free, LLaMA-3-8B with 5 of 32 layers pruned, vs LLM-Streamline (None) at 90.84%; LLM-Pruner 86.23%, SLEB 83.88% (Table 1; Sec. 4.3.1)
- 88.88% vs 83.80% (LLM-Pruner) and 83.66% (SLEB): QA retained performance, LinearPatch[L], LLaMA-2-7B with 7 of 32 layers pruned, training-free (Table 1; Sec. 4.3.1)
- 84.08% vs 80.29%: QA retained performance, LinearPatch[S/L] vs ShortGPT and LLM-Streamline (None), LLaMA-2-7B with 9 of 32 layers pruned; the text reports a 3.79 point gain (Table 1; Sec. 4.3.1)
- 93.45% vs 90.27% (ShortGPT): QA retained performance, LinearPatch[S/L] on LLaMA-2-13B with 8 of 40 layers pruned; the text says 'outperforming both baselines by 3.18%' (Table 1; Sec. 4.3.1)
- PPL avg 33.87 to 24.59; RP 86.06 to 88.88 range (7/32 rows): Average PPL over WikiText-2, C4, PTB for ShortGPT/LLM-Streamline (None) vs +LinearPatch, LLaMA-2-7B with 7 of 32 layers pruned, training-free (Table 2; Sec. 4.3.1)
- PPL avg 2840.38 to 236.49 (Taylor+); 2839.30 to 85.10 (LLM-Streamline None); 58.43 to 28.42 (ShortGPT): Average PPL, LLaMA-3-8B with 7 of 32 layers pruned, training-free (Table 2; Sec. 4.3.1; App. H.2)
- 95.16% RP (avg 70.01) vs 74.34% RP (avg 55.09): QA with 1 epoch of fine-tuning on 5,000 WikiText-2 sentences, LinearPatch[L]+FT vs LLM-Streamline+FT, LLaMA-3-8B with 5 of 32 layers pruned (Table 3; Sec. 4.3.2)
- PPL avg 17.27 vs 24.58: Average PPL, post-training, LinearPatch[L]+FT vs LLM-Streamline (FFN)+FT, LLaMA-2-7B with 7 of 32 layers pruned (Table 4 (PPL post-training table; the text cites 17.27 vs 24.58 in Sec. 4.3.2); Table 5 row for the same model)
- PPL avg 56.10 to 33.70 to 30.29 to 19.58; RP 80.29 to 83.56 to 84.08 to 88.15: Ablation: vanilla pruning, +d (channel scale), +P (Hadamard-diagonal-Hadamard patch), +FT; LLaMA-2-7B with 9 of 32 layers pruned (Table 6; Sec. 4.4 'The Ingredients of LinearPatch')
- KL on logits (symmetric P) PPL 19.58 and QA RP 88.15 vs feature-MSE distillation RP 84.74 (FFN) and 84.80 (symmetric P): Distillation target and loss ablation, LLaMA-2-7B with 9 of 32 layers pruned (Table 5; Sec. 4.4 'Tunable Parameters and Loss Functions')
- no per-round or per-token number; text claims 'virtually no latency' and 'no measurable overhead', with about 8x smaller parameters and around 190x faster than LLM-Streamline (FFN): Online inference overhead of the patch (batch 16, sequence 2048, 1000 iterations, hidden size 4096, float16); no table is given (Sec. 4.4 'Online Inference Overhead')
- 13.37% of parameters pruned (LinearPatch, LLaMA-3-8B, 5 of 32); 20.78% (LLaMA-2-7B, 7 of 32): Parameter ratio removed by layer pruning, i.e. the reduction in weights streamed per forward pass (Table 1 Ratio column)
- 63.84% weighted MMLU vs 62.40% (LLM-Streamline None): Five-shot MMLU, LLaMA-3-8B with 5 of 32 layers pruned, training-free (Table 17; App. I.2)

## Limits the paper states

- Stated in Sec. 6 (Limitation): layer pruning 'may unevenly degrade model performance across different tasks'; complex reasoning or context-dependent tasks could suffer, and future work should evaluate efficiency-versus-task trade-offs.
- Stated in Sec. 6 (Broader Impact): these methods 'do not address the social biases' in LLMs.
- Stated in Sec. 4.2: pruning ratios are restricted to below 30%, following prior work.
- Stated in Sec. 4.4 and Sec. 4.3: latency claims are verbal ('virtually no latency', 'no measurable overhead'); no latency table is given, and no batch, sequence, or GPU-level numbers for verification are reported.
- Scope of the evaluation (the paper's own setup, not a stated limitation): training-free results are for pruned standalone models only; the fine-tuned results use WikiText-2 calibration and distillation data; no speculative decoding, no quantized target, and no drafter experiments.

## Answers to our questions

- 1. Passes over target weights per round; does the method reduce target work per accepted token? Not stated for speculative decoding: the paper has no decoding rounds. The method is layer removal (n consecutive layers deleted, Sec. 3.1, Eq. 3), so each forward pass of the pruned model runs fewer layers. Table 1 gives the parameter share removed (13.37% for LLaMA-3-8B at 5/32). LinearPatch adds one GEMM at the pruning interface (Sec. 3.4). No sparsity, lower precision, or partial or periodic verification is described. (Sec. 3.1 (Eq. 3); Sec. 3.4; Table 1 Ratio column)
- 2. How many candidate tokens (tree nodes or rows) does one verification pass check, and how are they chosen? Not stated. The paper has no tree, no candidate tokens, and no verification pass. (not in the paper)
- 3. Is the output identical to the target's greedy or sampled output (lossless), or approximate? How is quality measured and how much is lost? Approximate, and not compared with any target's sampled or greedy output. Quality is measured by perplexity on WikiText-2, C4 and PTB, by retained performance (RP) on nine commonsense QA tasks, and by five-shot MMLU, each relative to the dense model. Losses: LinearPatch[L] at 5/32 on LLaMA-3-8B keeps 94.15% RP training-free (about 6 points lost) and 95.16% RP with fine-tuning (Table 1, Table 3). With 9/32 on LLaMA-2-7B it keeps 84.08% training-free and 88.15% with fine-tuning (Table 6). (Sec. 4.1 'Evaluation'; Table 1; Table 3; Table 6)
- 4. What is the drafter (size, passes per round, extra parameters), and how much does drafting cost relative to the target? No drafter. The only extra parameters are one C-by-C matrix P = H D H^T at the pruning interface, where C is the hidden size; no absolute count is given. The paper says it is about 8x smaller than LLM-Streamline's FFN (Sec. 4.4). Drafting cost relative to the target: not stated. Fine-tuning cost of P: about 30 minutes on one V100 for a 7B model, and about 30 seconds to initialize (Sec. 4.2, Sec. 3.4). (Sec. 3.4 Eq. 9; Sec. 4.2 'Resource Consumption'; Sec. 4.4 'Online Inference Overhead')
- 5. Which target models, quantization formats and hardware were measured? Any result on Llama-3.1-8B or a 4-bit target? Models: LLaMA-2-7B and 13B, LLaMA-3-8B, Baichuan2-7B, DeepSeek-R1-Distill-Qwen-7B and Llama-8B. Quantization: none measured; the Hadamard step is cited to quantization work (refs. 4, 45) but no quantized model is evaluated. Hardware: a single NVIDIA V100 24GB; the latency test uses float16. Llama-3.1-8B: the 'LLaMA-3-8B' entry links to meta-llama/Llama-3.1-8B in Table 7, but the text does not call it Llama-3.1. No 4-bit result. (Sec. 4.1; Sec. 4.2; Sec. 4.4; Table 7 (App. A); Table 16; Table 17)
- 6. What is the headline gain over its strongest baseline, and which baseline is that? On QA retained performance, the strongest baseline is LLM-Streamline (None), equal to ShortGPT in those rows. LinearPatch[L] reaches 94.15% vs 90.84% on LLaMA-3-8B at 5/32 (a 3.31 point gap, although the abstract says 'by 4%'). On LLaMA-2-7B at 9/32 it reaches 84.08% vs 80.29%, which the text calls a 3.79 point gain. (Abstract; Table 1; Sec. 4.3.1)
- 7. Does the paper say how verification cost grows with the number of tokens verified at once, or does it treat verification as one flat cost? Not stated. No verification cost is modeled. The latency test (batch 16, sequence 2048, 1000 iterations, hidden size 4096, float16) is described only in words and is not broken down by token count. (Sec. 4.4 'Online Inference Overhead')

## The repo's earlier statements, checked against the paper

- **confirmed**: LinearPatch aligns activations where layers have been removed. (The abstract says the method fuses a Hadamard transform and channel-wise scaling 'into one matrix multiply at the pruning interface' to 'align activation statistics'. Sec. 3.2 and 3.4 match this. The paper names the issue 'the mismatch of activation magnitudes at the pruning interface'.)
- **not in the paper**: Activation repair after layer removal builds on LinearPatch. (The paper does not discuss later work building on LinearPatch. Its reference list (ref. 13, Prune&Comp, arXiv:2507.18212, 'iterative pruning with magnitude compensation') is cited in the introduction only as a reference. Its relation to LinearPatch is not stated in the text.)

## What it means for us

The paper is about layer pruning of a standalone model and says nothing about speculative decoding. It reports no tree rows, no verification passes, no acceptance rule, no drafting cost, and no quantized target, so it does not answer the group's questions on target passes per token, rows per pass, drafter cost, or 4-bit behavior. Its only target-side number is that removing 5 of 32 layers from LLaMA-3-8B removes 13.37% of parameters (Table 1), and it does not test any pruned model as a drafter.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: LinearPatch
- As recorded (venue, year): not recorded
- Repo says: Index: 'LinearPatch aligns activations where layers have been removed.' README: 'Activation repair after layer removal builds on LinearPatch.'
- How the repo got this: no statement

## Cited in

- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md
- research/sphinx_quality_20261130/README.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2505.24680 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2505.24680v2 (full text, read in three WebFetch calls at offsets 0, 39956 and 79912; no other URL fetched); a second reader confirmed 13 of 13 numbers; sections seen: Read in full as HTML text: Abstract; 1 Introduction; 2 Related Work (Weight Pruning, Layer Pruning); 3 Method (3.1 Preliminaries with Pruning Metrics and Layer Pruning; 3.2 Channel Magnitude Alignment with Layer-wise Channel Mismatch and Quantitative Evaluation; 3.3 Token Magnitude Smoothing with Token-wise Scaling Mismatch and Hadamard Transformation; 3.4 LinearPatch with Memory-Efficient Offline Knowledge Distillation); 4 Experiments (4.1 Setup: Models and Baselines, Evaluation; 4.2 Implementation Details: Calibration and Fine-tuning, Resource Consumption, Pruning Configurations; Tables 1 to 6; 4.3 Main Results: 4.3.1 training-free QA and PPL, 4.3.2 post-training QA and PPL; 4.4 Discussions: Tunable Parameters and Loss Functions, The Ingredients of LinearPatch, Online Inference Overhead, Offline Storage Overhead); 5 Conclusion; 6 Limitation and Broader Impact; 7 Acknowledgment; References; NeurIPS checklist; Appendix A (Tables 7-8), B, C (Table 9), D (Table 10), E (Table 11), F (Table 12), G (one equation and a short stub), H (H.1-H.3, Tables 13-15), I (I.1 Table 16, I.2 Table 17), J (Figure 4 caption). Figures 1-4 are images and were not seen. The page was not cut off across the three reads. Two reporting issues on the page: the abstract says LinearPatch beats the previous state of the art 'by 4%', while Table 1 gives 94.15 vs 90.84 (3.31 points); and Section 4.3.1 quotes LLaMA-2-13B PPL values (18.10, 35.06, 36.61) that do not appear in Table 2, which covers only LLaMA-2-7B and LLaMA-3-8B at 7/32.
- 2026-12-11: arXiv returned this title for 2505.24680 (lab/fetch.py); nothing was read.
