---
key: autoematic
title: AutoEMatic: Runtime-Adaptive Mixed-Precision LLM Inference via Automatic Exponent-Mantissa Refinement
authors: Akshat Ramachandran, Reena Elangovan, Rangharajan Venkatesan et al.
year: 2026
id: arXiv:2611.10165
url: https://arxiv.org/abs/2611.10165
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: quantization, hardware
one_line: It proposes runtime per-layer precision adaptation for LLM inference, realized on GPU kernels and an accelerator.
---

## What it does

AutoEMatic is post-training quantization that picks each layer's precision at every prefill and decode step, from 2, 4 and 6 bits (Sec. 3.1, Abstract). Two signals drive the choice: a per-layer "layer-update activity" (the norm of the change in a layer's hidden state relative to its input, Eq. 1) and a global normalized entropy of the top-K logits. Each is combined into one metric, and the policy raises or lowers precision when the metric sustains a trend above or below its running mean. The mechanism is that layers whose output barely changes their input can run at lower precision. Precision is stored as one NVFP4 base (E2M1 values with E4M3 group scales). 6-bit execution adds sparse additive signed offsets on selected 4-element subgroups, kept separate from the base and applied on demand (Sec. 3.2). 2-bit (AutoFP2) is derived by remapping exponent bits, so the paper says it "saves no memory bandwidth" (Sec. 3.2). On GPUs, a refined layer runs as one NVFP4 GEMM with reduction length up to 2K (Sec. 4.1, "extended-KK GEMM"). Requests in one batch share a union of activation masks (Sec. 4.2). This is not speculative decoding: there is no drafter and no candidate tree.

## Setup

Target models in Sec. 5.1: Qwen3-8B, Qwen3.8-27B (printed this way), DeepSeek-R1-Llama-70B, Gemma-4-26B-A4B, MiniMax-M2.7. Quantization: NVFP4 base (4.5 bits), FP6g (E2M3 group-scaled), AutoEMatic at about 4.9 bits storage (4 + 0.5 + 2ρ with ρ=0.2, Sec. 5.1). Hyperparameters: P={2,4,6}, np=2, α=4, β=2, τ=0.10, top-K=10 logits, SG=4, ρ=0.2 (Sec. 5.1). Hardware: NVIDIA GB300 GPUs (Sec. 5.1; Fig. 1 uses one GB300 at batch 1). Serving stack: vLLM (Sec. 4 and 5.1). Generation limit 32K tokens, temperature 0.5 (Sec. 5.1). Baselines: NVFP4, FP6g, AutoQuantize (NVIDIA ModelOpt), DP-LLM (extended to DP-LLM†) (Sec. 5.1). FlexQuant is named in Sec. 2.2 as a motivating comparison. Calibration: 256 WikiText-2 samples for GPTQ-style refinement (Sec. 5.1). Datasets (Sec. 5.1): LongBench v2, AIME 2024, LiveCodeBench, tau2-bench, LongMemEval, SWE-bench Verified. The accelerator is described in Sec. 6, which I did not read verbatim. Summary only (unverified): simulated accelerator, TSMC 3nm synthesis at 1 GHz.

## Numbers

- up to 21.7%: accuracy gain of AutoEMatic over NVFP4 (across reasoning and agentic benchmarks) (Abstract; Sec. 1 Contributions; Sec. 5.2)
- 4.9 bits per weight vs 4.5 for NVFP4: storage precision of AutoEMatic vs NVFP4; matches FP6g accuracy on most benchmarks (Abstract; Sec. 5.1 (formula 4+0.5+2rho))
- approximately 90-98% of NVFP4 decode throughput on GB300: AutoEMatic decode throughput relative to NVFP4 across evaluated configurations (Abstract (GPU result; the detailed table is in Sec. 5.3, not read verbatim))
- 1.6-2.3x latency; 7-23% energy reduction: AutoEMatic accelerator vs an NVFP4-only datapath accelerator at iso-accuracy (Abstract; Sec. 1 Contributions (accelerator results in Sec. 6.5, not read verbatim))
- LCB: BF16 66.5, NVFP4 49.2, FP6g 61.4, AutoQuantize 60.0, AutoEMatic 60.5 (4.8 bits): LiveCodeBench accuracy, Qwen3-8B, on each method (Table 2, row Qwen3-8B)
- tau2-bench: NVFP4 17.5, FP6g 30.7, AutoQuantize 20.2, AutoEMatic 27.2 (4.6 bits); BF16 30.7: tau2-bench agentic accuracy, Qwen3-8B (Table 2, row Qwen3-8B)
- tau2-bench: NVFP4 50.0, AutoQuantize 62.0 (4.8 bits), AutoEMatic 71.7 (5.1 bits), FP6g 71.7; BF16 74.6: tau2-bench accuracy, Qwen3.8-27B (Table 2, row Qwen3.8-27B)
- LongMemEval: NVFP4 63.6, FP6g 70.1, AutoEMatic 70.1 (4.9 bits); BF16 72.6: LongMemEval accuracy, Gemma-4-26B (Table 2, row Gemma-4-26B)
- up to 10% over AutoQuantize; up to 66.9% over DP-LLM-dagger: accuracy margin of AutoEMatic at a similar 4.5-5.1 bit budget (Sec. 5.2)
- 26.9% (AutoQuantize) and 37.6% (FlexQuant): underprovisioning rate: fraction of decode steps where the oracle needs higher precision than the static policy gives, on DS-Qwen-14B LCB (Sec. 2.2, Figure 2(c))
- about 50% of weight subgroups refined gives about 90% of the NMSE reduction of uniform FP6g: subgroup-level refinement effectiveness, Qwen3-8B and DS-Qwen-14B (Sec. 2.3, Figure 3)
- 13.5 bits per weight: storage cost of keeping one separate quantized copy per precision level (the alternative AutoFP avoids) (Sec. 3.2)

## Not confirmed

A second reading could not find these on the page. Do not quote them.

- Qwen3-8B LCB BF16 66.5 vs AutoEMatic 60.5; Llama-3.1-8B GSM8K 80.5 at 4.1 bits (summary only, unverified): quality gap to BF16. The Llama-3.1-8B figure comes from the model summary of the unread part of the page and I could not verify it (Table 2 (verbatim) for the first figure; Table 9 (not read verbatim) for the second)

## Limits the paper states

- Stated in the verbatim text: AutoFP2 "saves no memory bandwidth" because it is derived from NVFP4 on demand, so its benefit is in prefill throughput and energy (Sec. 3.2).
- Stated in the verbatim text: Tensor Cores do not support sub-4-bit formats, so AutoFP2 layers are emulated as NVFP4. This keeps the accuracy of the precision decision but not the performance of AutoFP2 execution (Sec. 4).
- Stated in the verbatim text: 2-bit activations and KV cache "degrade accuracy substantially", so the 2-bit level applies to weights only (W2A4-KV4) (Sec. 3.1).
- Stated in the verbatim text: the paper's accuracy numbers are benchmark accuracies, not lossless, and in Table 2 AutoEMatic is below BF16 on several rows (for example LCB on Qwen3-8B, 60.5 vs 66.5).
- Not read verbatim: the limitations section (Appendix J) and the Conclusion. Summary only (unverified): AutoFP2 memory-bandwidth benefits are future work, and the coarse AutoFP2 representation needs larger corrections than the current signed-offset encoding supports.
- Summary only (unverified): the summary reports a Table 4 vs Table 9 bit-count inconsistency for DS-Llama-70B LCB (4.9 vs 4.5 bits). I did not read either table verbatim, so I cannot confirm it.
- The page text was cut off at about 39,956 of 122,394 characters, so everything from 5.3 onward is unverified by me.

## Answers to our questions

- 1. Passes over target weights per round; is target work per accepted token reduced? Not speculative decoding, so there are no rounds of drafting and verification. Each decode step runs every layer once, at a precision chosen per layer from 2, 4 or 6 bits. Decode starts layers at 4 bits and the policy raises or lowers them (Sec. 3.1, Table 1). Target work per token falls only through lower bits per layer. The verbatim text describes no layer skipping, sparsity or periodic or partial verification. The 4.9-bit storage figure is in Sec. 5.1. The mechanism is per-layer precision, not fewer passes. (Sec. 3.1 (decode policy, Table 1); Sec. 3.2; Sec. 5.1 (storage and execution precision))
- 2. Candidate tokens or tree rows per verification pass, and how chosen? Not applicable. The paper has no candidate tokens, tree or verification pass. Its 'extended-KK' GEMM lengthens the reduction dimension for refined subgroups. It does not add rows. (Sec. 4.1; Sec. 3.2)
- 3. Lossless or approximate; how measured; how much lost? Approximate. Quality is benchmark accuracy at temperature 0.5 and a 32K generation limit, compared with BF16 and other quantized baselines. Example: Qwen3-8B LCB, BF16 66.5 vs AutoEMatic 60.5 (Table 2). Qwen3-8B tau2-bench, BF16 30.7 vs AutoEMatic 27.2. The motivating oracle uses a KL-divergence threshold of 10^-3 nats on next-token distributions (Sec. 2.1). (Sec. 5.1; Table 2; Sec. 2.1)
- 4. Drafter size, passes per round, extra parameters, drafting cost vs target? No drafter. The policy uses model-internal signals: layer-update activity and normalized entropy over the top-10 logits (Sec. 5.1, Sec. 3.1). Extra cost is the per-layer metric and the signed-offset metadata. The verbatim text does not quantify the policy's overhead. Summary only (unverified): 2.3-2.8% decode TPOT overhead. (Sec. 3.1; Sec. 5.1 (Hyperparameters); Sec. 3.2 (metadata))
- 5. Target models, quantization formats, hardware; any result on Llama-3.1-8B or a 4-bit target? Measured models: Qwen3-8B, Qwen3.8-27B, DeepSeek-R1-Llama-70B, Gemma-4-26B-A4B, MiniMax-M2.7 (Sec. 5.1). Formats: NVFP4 (4-bit base) and FP6g, with AutoEMatic at mixed 2/4/6 bits. Hardware: NVIDIA GB300 GPUs with vLLM (Sec. 5.1). Llama-3.1-8B: not in the text I read verbatim. The model summary of the unread part reports a Llama-3.1-8B GSM8K row (Table 9), but I could not verify it. There is a 4-bit (NVFP4) target result in Table 2, but it is an FP4 format, not a 4-bit integer target. (Sec. 5.1; Table 2; Sec. 4)
- 6. Headline gain over strongest baseline, and which baseline? The verbatim headline is up to 21.7% accuracy over NVFP4 and accuracy matching FP6g at 4.9 bits. Against budget-matched baselines, Sec. 5.2 says AutoEMatic exceeds AutoQuantize by up to 10% and DP-LLM-dagger by up to 66.9%. The paper does not name a single strongest baseline in the text I read. Accelerator latency is 1.6-2.3x vs an NVFP4-only datapath at iso-accuracy (Abstract). Summary only (unverified): 1.4x TTFT vs FP6g. (Abstract; Sec. 5.2; Sec. 1 Contributions)
- 7. Does verification cost grow with the number of tokens verified at once, or is it flat? Not applicable, since there is no verification pass. Prefill and decode are treated as separate phases with their own policies (Sec. 3.1). The verbatim text does not discuss cost scaling with the number of tokens processed at once. Summary only (unverified): the reduction length grows with refined subgroups (Appendix I). (Sec. 3.1; Sec. 4.1 (not applicable); Appendix I not read verbatim)

## The repo's earlier statements, checked against the paper

- **confirmed**: AutoEMatic adapts precision across layers and steps, with both GPU kernels and an accelerator design. (The Abstract says the policy 'selects each layer's precision at every prefill and decode step'. Section 1 Contributions lists 'GPU kernels' that execute AutoFP on NVFP4 Tensor Cores and an 'accelerator with an AutoFP-native mixed-precision datapath'. The accelerator is detailed in Sec. 6, which I did not read verbatim.)

## What it means for us

The paper is a per-layer quantization method, not speculative decoding. It gives no rows-per-pass or drafting result, and it does not change how many target passes a round takes. Its only relevant lever is the target's bits per layer, with an NVFP4 base and reported 4.5-5.1 bit execution. Its own text says AutoFP2 "saves no memory bandwidth", so the lowest precision does not reduce bytes streamed on memory-bound hardware. The 6-bit path reads separately stored signed offsets on demand, which adds traffic that the paper does not quantify in the part I read.

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: AutoEMatic
- As recorded (venue, year): not recorded
- Repo says: 'AutoEMatic adapts precision across layers and steps, with both GPU kernels and an accelerator design.'
- How the repo got this: no per-paper statement (Nov 30 update header only)

## Cited in

- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2611.10165 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2611.10165v1; a second reader confirmed 12 of 13 numbers; sections seen: Read verbatim, in order: the full table of contents; Abstract; 1 Introduction; 2 Motivating Analyses (2.1, 2.2, 2.3); 3 AutoEMatic Quantization (3.1 Runtime Precision Adaptation Policy, 3.2 AutoFP Quantization Format); 4 System Implementation (4.1, 4.2); 5 Accuracy and GPU Performance (5.1 Experimental Setup, 5.2 Main Accuracy Results, with Table 2). The page was cut off at about 39,956 of 122,394 characters, inside the Table 3 (SWE-bench) header in 5.2. Not read verbatim: 5.3 GPU Performance Analysis, 6 Accelerator Architecture (6.1 to 6.5), 7, 8, 9, and the appendices (A to K). For those, I only have a model-extracted summary of the rest of the page, which is untrusted and is not verbatim. Anything I attribute to that summary is marked "summary, unverified" below. The method and the main accuracy experiments were read verbatim, so read is true.
- 2026-12-11: arXiv returned this title for 2611.10165 (lab/fetch.py); nothing was read.
