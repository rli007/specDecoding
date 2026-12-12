---
key: llm-in-a-flash
title: LLM in a flash: Efficient Large Language Model Inference with Limited Memory
authors: Keivan Alizadeh, Iman Mirzadeh, Dmitry Belenko et al.
year: 2023
id: arXiv:2312.11514
url: https://arxiv.org/abs/2312.11514
identity: verified 2026-12-11
depth: read
checked: 2026-12-01
bears_on: hardware
one_line: Runs LLMs larger than DRAM by loading predicted-active parameters from flash on demand, using neuron reuse and row-column bundling.
---

## What it does

Corrected by the second reader: Replace the last sentence about Section 5.2 with: "Section 5.2 runs speculative decoding on OPT 6.7B with λ=4 draft tokens and reports a 1.4x speedup (Table 5 gives the GPU latencies), close to the 1.58x of the original speculative decoding method. The paper only conjectures that the DRAM window should end at the α(λ+1)-th token, where α is the acceptance ratio; it does not say the experiment set the window that way." The rest of the summary is supported: DRAM about half the model size (Section 4.1), attention weights and embeddings kept in DRAM (Section 3.1), predictor uses the current layer's attention output (Section 3.1), k=5 window (Figure 4 caption), and bundling and bandwidth 1.25 to 2.25 GB/s (Section 3.2, Table 2). (The first reader had written: The paper runs an LLM whose weights live in flash when DRAM is about half the model size. Attention weights and embeddings stay in DRAM. For each token, a low-rank predictor (rank 128 for most layers and 1024 for the last four in OPT 6.7B, per Appendix C.1) predicts which FFN neurons will fire, using the current layer's attention output, and only those neurons' weights are read from flash (Section 3.1). A sliding "windowing" cache keeps neurons used by the last k=5 tokens (Figure 4 caption), so only the newly needed neurons are read each step. "Row-column bundling" (Section 3.2) stores the i-th up-projection column together with the i-th down-projection row, so each flash read is about twice as large and reaches higher throughput (Table 2 shows 1.25 to 2.25 GB/s). The mechanism is driven by a flash cost model: fewer bytes and larger chunks lower I/O latency. Section 5.2 adds a speculative decoding test on OPT 6.7B with 4 draft tokens, where the DRAM window is set from the expected acceptance rate.)

## Setup

Target model: OPT 6.7B is the main model; Falcon 7B (relufied), Persimmon 8B, Phi-2 and Llama 2 7B (FATReLU-sparsified) are secondary (Section 4.1). Draft model for speculative decoding: not named on the read text; it uses λ=4 draft tokens (Section 5.2). Precision: float32 on the CPU, float16 on Metal GPU, and bfloat16 on the RTX GPU (Section 4.1). Quantization: not applied to the tested models. Hardware: Apple M1 Max with 1TB SSD, Apple M2 Ultra with 2TB SSD, and a Linux machine with a 24GB NVIDIA RTX 4090 (Section 4.1). Serving stack: HuggingFace Transformers with KV caching, PyTorch, and custom Metal kernels borrowed from Apple's MLX (Appendix C). Batch size is 1 (single sequence). Baselines: naive on-demand loading of the full model, and a "hybrid" baseline that keeps half the model in memory (Section 4.1). Datasets: C4 validation for predictors and latency (128-token prompt, 256 generated tokens); zero-shot ArcEasy, ArcChallenge and HellaSwag (Table 4); MMLU (Appendix B.2); WikiText2 perplexity appears only in the summary, not verbatim.

## Numbers

- 2196 ms I/O; 13.4 GB flash to DRAM; 6.10 GB/s: Naive baseline, OPT 6.7B at 16-bit on M1 Max, half of memory available, per token (Table 2)
- 87 ms I/O; 0.2 GB flash to DRAM; 2.25 GB/s: Full method (predictor + windowing + bundling), same setup, per token. Table 2 also shows 1090 ms for hybrid and 164 ms for predictor+windowing without bundling (Table 2)
- 1.25 GiB/s sparse vs 6.1 GiB/s dense: Read throughput of scattered sparse reads versus contiguous reads; bundling partly recovers the loss (Section 4.2 (text))
- 2218 ms naive vs 84 ms All: OPT 6.7B end-to-end latency on GPU, naive loading vs predictor+windowing+bundling ("All") (Table 3 (Naive GPU 2218; All GPU 84))
- 3182 ms naive vs 669 ms All: OPT 6.7B end-to-end latency on CPU, naive vs All. Table 5 gives All CPU as 669.20 ms (±39.74) (Table 3 and Table 5)
- 60.16 ms (Speculative, GPU) vs 84.64 ms (All, GPU): OPT 6.7B total latency per token with speculative decoding vs without it, both on GPU (Table 5)
- 1.4x (speculative decoding with the method) vs 1.58x (original speculative decoding): Decoding speedup for OPT 6.7B with λ=4 draft tokens; the paper calls the results preliminary in Section 8 (Section 5.2)
- ArcEasy 66.1 to 66.2; ArcChallenge 30.6 to 30.6; HellaSwag 50.3 to 49.8: Zero-shot accuracy, OPT 6.7B, dense vs with predictors (rank 1024 for the last layers and 128 for the rest, threshold 0.5) (Table 1 (Section 3.1) and Table 4)
- ArcEasy 67.80 to 67.26 (threshold 0.5); 66.30 with rank 1152 at threshold 0.70: Zero-shot accuracy, Persimmon 8B, dense vs with predictors (Table 4)
- <2.4% of non-embedding weights and FLOPs; 2.75% of CPU time (M1 Max); 4.8% of GPU time (RTX): Predictor overhead for OPT-6.7B (average rank 240) (Appendix B.3)
- <5% of FFN neurons fire per layer; predictor activates about 3x that: Activation sparsity and predictor over-prediction, OPT 6.7B on C4 (Figure 9 caption and Appendix B.1)
- 5% false negatives, 7% false positives: Average predictor error on OPT 6.7B, with rank 128 for the first 28 layers and rank 1024 for the last 4 (Appendix C.1 (Predictors paragraph))

## Limits the paper states

- Single-batch inference only; prompt processing and multi-batch inference are left for future work (Section 8).
- The proof of concept assumes DRAM is about half the model size; other memory sizes are not explored (Section 8).
- Power and thermal limitations are not systematically analysed (Section 8; Section 5.3 says sparse runs use more total energy because they run longer).
- Predictors over-predict to avoid false negatives, which loads zero-effect neurons; better predictors would load fewer neurons (Appendix B.1).
- Speculative decoding results are described as preliminary (Section 8); the test is on OPT 6.7B only.
- Co-activation-based bundling was a negative result (Section 3.2; Appendix D).
- Compute optimization is explicitly not the focus (Section 3).
- Implementing 4-bit kernels for on-device use is outside the paper's scope (Appendix F, summary only, not verbatim).

## Answers to our questions

- 1. Does the method avoid reading some weights for some tokens, and does it report measured latency or memory traffic, or only FLOPs? Yes. Only predicted-active FFN neurons are read from flash each token, and a window reuses neurons from recent tokens. It reports measured I/O latency in ms (Table 2), end-to-end latency with std dev on three hardware setups (Tables 3 and 5), and flash-to-DRAM traffic in GB per token (Table 2). FLOPs are reported only for the predictor (Appendix B.3). (Section 3.1; Table 2; Table 3; Table 5; Appendix B.3)
- 2. What agreement with the unmodified model does it report (token match, perplexity, task score), and at what sparsity or skip fraction? Task scores only in the read text: zero-shot ArcEasy, ArcChallenge and HellaSwag, plus MMLU (Phi-2 drops 2.3 points). No token-level match is reported. Perplexity is not in the verbatim text. The skip fraction is stated as under 5% of FFN neurons firing per layer, with the predictor selecting about 3x that. The OPT window-based load is 2.4% of FFN neurons per the summary only (Appendix C.1, not verbatim). (Table 1; Table 4; Figure 10 caption; Appendix B.2; Figure 9 caption)
- 3. Is the skipped set chosen before the layer's weights are read (predicted from earlier information) or after part of the layer is computed? What does the predictor cost? Before. A low-rank predictor uses the current layer's attention output to choose the neurons to load, so the choice is made before the FFN weights are read. Cost: about 2.4% of non-embedding weights and FLOPs for OPT (average rank 240); 2.75% of CPU time (M1 Max) and 4.8% of GPU time (RTX); about 4% model size and CPU time for Falcon 7B (Appendix B.3). (Section 3.1; Appendix B.3; Appendix C.1)
- 4. Does it keep the model frozen, or require training or fine-tuning, and how much? Predictors are trained: 10000 C4 training samples, 2 epochs, about 4 hours on one A100 per predictor. The base OPT and Persimmon models are not described as retrained. Falcon was relufied by fine-tuning (Mirzadeh et al.), and Phi-2 relufication uses distillation (Figure 10 caption). The amount of relufication training is not stated in the verbatim text. (Section 3.1; Figure 10 caption; Section 3.1 Falcon note)
- 5. Is there a periodic or deferred full-model check that restores the exact output, and how are rollbacks handled? Not stated. The paper has no full-model check, periodic verification, or rollback. Its approximation is controlled only by predictor thresholds and ranks, which are reported to reduce zero-shot scores slightly (Table 4). (Not stated (checked Sections 3, 4, 5, 8 and Appendix B))
- 6. Is anything measured on a quantized model (8 bits or fewer) or on memory-bandwidth-bound hardware? Quantized (8-bit or less) model latency: not measured. Table 6 (summary only, not verbatim) compares active-neuron percentages for quantized OPT, with an average of 3.30% vs 3.27%. Appendix F (summary only) argues that 4-bit loading would not change activation patterns, but 4-bit kernels are out of scope. Bandwidth-bound measurements: the paper is flash-I/O-bound and measures flash throughput directly (Table 2). The compute hardware is M1 Max, M2 Ultra and an RTX 4090, all at 16-bit or 32-bit precision. (Section 4.1; Table 2; Section 8; Appendix F and Table 6 (summary only))

## The repo's earlier statements, checked against the paper

- **contradicted**: LLM in a flash: efficient LLM inference with limited memory; loads only predicted-active feed-forward neurons from flash, bundling up-projection rows with down-projection columns (identifier supplied from memory, must be confirmed on the page). (Title confirmed. The arXiv id 2312.11514 is confirmed by the fetched URL and the page's arXiv:2312.11514v3 stamp. Loading only predicted-active FFN neurons from flash is confirmed (Section 3.1: 'we only load elements indicated by the predictor'). The bundling part is reversed: the paper bundles the i-th up-projection column with the i-th down-projection row (Section 3.2), and it calls this 'row-column bundling' (Abstract and Section 7). The paper also has a second, different bundling method, 'Bundling Based on Co-activation' (Section 3.2 and Appendix D), which it reports as a negative result.)
- **corrected by the second reader**: the first reader's summary of the method (Replace the last sentence about Section 5.2 with: "Section 5.2 runs speculative decoding on OPT 6.7B with λ=4 draft tokens and reports a 1.4x speedup (Table 5 gives the GPU latencies), close to the 1.58x of the original speculative decoding method. The paper only conjectures that the DRAM window should end at the α(λ+1)-th token, where α is the acceptance ratio; it does not say the experiment set the window that way." The rest of the summary is supported: DRAM about half the model size (Section 4.1), attention weights and embeddings kept in DRAM (Section 3.1), predictor uses the current layer's attention output (Section 3.1), k=5 window (Figure 4 caption), and bundling and bandwidth 1.25 to 2.25 GB/s (Section 3.2, Table 2).)

## What it means for us

The paper cuts per-token weight reads by predicting active FFN neurons before reading them, and reuses neurons over a sliding window of 5 tokens. It reports only single-sequence latency on CPU, Metal and a consumer GPU, and it reads flash rather than a device that streams all weights per pass. Its one speculative-decoding test is a linear chain of 4 draft tokens, with the DRAM window chosen from the expected acceptance rate, and it reports 1.4x against 1.58x for plain speculative decoding; tree-shaped multi-row verification, quantization and bandwidth-bound DRAM are not measured.

## Source log

- 2026-12-01: full text read at https://arxiv.org/html/2312.11514v3; a second reader confirmed 12 of 12 numbers; sections seen: Read in three WebFetch calls (offsets 0 and 39956; the page is 109260 characters). Verbatim text covers: Abstract; 1 Introduction; 2 Flash Memory & LLM Inference (2.1 Bandwidth and Energy Constraints, 2.2 Read Throughput); 3 Load From Flash (3.1 Reducing Data Transfer, 3.2 Increasing Transfer Throughput, 3.3 Optimized Data Management in DRAM); 4 Experiments and Results (4.1 Experimental Setup, 4.2 Faster Load From Flash, 4.3 The Memory-Latency Tradeoff); 5 Ablation analysis (5.1 body text, 5.2 Speculative Decoding, 5.3 A Note on Power Consumption); 6 Related Works; 7 Discussion; 8 Limitations; Acknowledgements; References; Appendix A; Appendix B (B.1, B.2, B.3, Table 4, Figure 9 and 10 captions); Appendix C intro and the start of C.1 (Predictors paragraph), cut mid-word ("Large Lan") at about character 79912. Everything after that point was given only as a model-generated summary, not verbatim: rest of C.1 (including the claimed 2.4% windowing figure and the Figure 3/Table 1 references), C.2 Falcon 7B, C.3 Persimmon 8B, C.4 Phi-2, C.5 Llama 2, Appendix D (only the Section 3.2 mention is verbatim), Appendix E, Appendix F (small-device, 4-bit argument and Table 6 quantized active-neuron percentages), and Appendix G. Items drawn only from that summary are labelled as such below. The first fetch's summary wrongly said Sections 1-4 were missing, and it gave k=4 where the Figure 4 caption prints k=5; I have used the verbatim text.
- 2026-12-11: arXiv returned this title for 2312.11514 (lab/fetch.py); nothing was read.
