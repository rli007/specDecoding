---
key: hybrid-systolic-array
title: Hybrid Systolic Array Accelerator with Optimized Dataflow for Edge Large Language Model Inference
authors: Chun-Ting Chen, HanGyeol Mun, Jian Meng et al.
year: 2025
id: arXiv:2507.09010
url: https://arxiv.org/abs/2507.09010
identity: verified 2026-12-11
depth: read
checked: 2026-12-01
bears_on: hardware
one_line: It presents an edge LLM inference accelerator using a hybrid systolic array, MXINT4 quantization and an optimized dataflow to improve area and energy efficiency.
---

## What it does

The paper is an edge LLM inference accelerator, not a speculative decoding method. It is built on a hybrid systolic array (256 PEs in four clusters, a 16x16 2-D array) that runs prefill as matrix-matrix work with INT8 weights and activations, and decode as matrix-vector work at batch size one. Decode is memory-bound, so the weights are stored as 4-bit MXINT4 (shift-based group scaling, with INT8 weights during prefill), which the paper says halves external memory access during decode. The dequantization shift is mapped onto spare PEs so that the MVM dataflow keeps high utilization. Activations are SmoothQuant-style INT8. The paper also fuses RMSNorm into the next layer's MAC stage and computes RoPE sin/cos online to avoid DRAM reads. Nothing skips target layers, prunes weights, or verifies more than one token per pass.

## Setup

Target models: RetNet 1.3B for end-to-end hardware results (Table I, Table II, Section V-A/V-B); RetNet 6.7B for the profiling in Fig. 3; RetNet-3B, Llama 3.2-3B, Llama 2-7B for WikiText2 perplexity (Table III); Llama 3.1-8B-Instruct and Llama 3.2-3B-Instruct for GSM8K (Table IV). No draft model. Precision: MXINT4 weights with INT8 activations (W4A8) for decode, INT8 weights for prefill (Section III). Hardware: TSMC 28nm CMOS, 256 PEs, 500 MHz, post-layout simulation (Section V), DDR5 at 51.2 GB/s for the edge-bandwidth model, DRAM energy 32 pJ/Byte. Tools: SystemC with Siemens Catapult HLS, Synopsys Design Compiler and VCS/PrimeTime, Cadence Innovus. Serving stack: none; workload is 750/50 input/output tokens (LISO) and 50/750 (SILO). Baselines: conventional systolic array (estimated), a vector-unit design (Keller et al., JSSC'23, scaled to 28nm), and Table II rows for MECLA (ISCA'24), FACT (ISCA'23), Kim et al. (ISSCC'24), Moon et al. (ISSCC'23). Datasets: WikiText2 perplexity at 2,048 context, GSM8K accuracy. Prior quantization schemes compared: SmoothQuant, QServe, Atom, VSQ.

## Numbers

- 90.2 / 138.3 / 138.3 tokens/s: LISO end-to-end tokens/s, conventional SA / vector unit / HSA (this work), RetNet 1.3B, 500 MHz, 256 PEs (Table I)
- 247.38 vs 100.82 token/s/mm2 (2.45x): LISO area efficiency, this work vs MECLA (ISCA'24) column, RetNet 1.3B, 51.2 GB/s DDR5 (Table II; Section V-B text gives the 2.45x)
- 116.55 vs 8.63 token/s/mm2 (13.5x): SILO area efficiency, this work vs MECLA column, RetNet 1.3B (Table II; Section V-B text gives the 13.5x)
- 24.06 mJ/token decode, 0.773 mJ/token prefill: this work energy per token (decode with EMA; prefill with EMA), RetNet 1.3B (Table II; Section V-B text repeats 24.06 mJ/token)
- 5.47 (FP16) vs 5.81 (W4A8, 4b shift): WikiText2 perplexity, Llama 2-7B, 2,048 context (Table III)
- 16.58 (FP16) vs 18.22 (this work): WikiText2 perplexity, RetNet-3B (Table III)
- 11.66 (FP16) vs 13.11 (this work): WikiText2 perplexity, Llama 3.2-3B (Table III)
- 5.70 (QServe W4A8) and 5.91 (Atom W4A8): WikiText2 perplexity, Llama 2-7B, prior 4-bit schemes, FP16 scaling (Table III)
- 85.45 (FP16) vs 82.54 (this work W4A8): GSM8K accuracy, Llama 3.1-8B-Instruct (Table IV)
- 75.22 (FP16) vs 69.22 (this work W4A8): GSM8K accuracy, Llama 3.2-3B-Instruct (Table IV)
- 2.54 and 10.56 (SmoothQuant W4A8, FP16 scaling): GSM8K accuracy, Llama 3.1-8B-Instruct and Llama 3.2-3B-Instruct, per-group FP16 scaling at 4-bit weights (Table IV)
- 1.0x / 10.33x / 15.96x: normalized dequantization area: 4-bit shift (this work) / INT8 scaling / FP16 scaling (Table V)
- 36% more energy: vector-unit baseline vs the other two architectures, due to SRAM access with no weight reuse (Section V-A text)
- 0.4% of total area: overhead of the bucket selector and shifters that add MVM dequantization support (Section IV-A2)

## Limits the paper states

- The paper's own scope caveat: the evaluation 'focuses on the RetNet model with certain token length use cases', and it asserts without measurement that gains carry over to Llama (Section V-B).
- Hardware results are post-layout simulation of a 28nm design at 500 MHz, not measured silicon (Section V).
- Table II's SmoothQuant W4A8 and INT4-VSQ rows show that prior 4-bit schemes lost accuracy in the authors' tests (Tables III-IV; Table II footnote g). This is the authors' claim, not independently checked.
- Table II footnotes say some comparison rows are scaled to 28nm, use different models or assume sparsity or weight compression with accuracy loss (footnotes a-c). Comparisons across rows are therefore not like-for-like.
- Table IV GSM8K loss for this work is 2.9 points on Llama 3.1-8B-Instruct and 6.0 points on Llama 3.2-3B-Instruct, relative to FP16.
- No separate limitations section was seen; the Conclusion was cut off before any further text.

## Answers to our questions

- 1. How many passes over the target's weights does one decoding round take, and does the method reduce target work per accepted token? The paper has no speculative rounds. Decode runs at batch size one, so each generated token streams the weights once. The method reduces bytes per pass, not passes: 4-bit MXINT4 weights 'reduce EMA by half during decode' compared with 8-bit. No skipped layers, sparsity, partial verification or periodic verification are used (the sparsity mentioned in Table II belongs to a cited prior design, footnote c). (Section I (batch size one); Section III (MXINT4, EMA halved during decode); Table II footnote c)
- 2. Does any part of the target run less often than once per round? not stated (Sections III-V read verbatim; no such scheme appears)
- 3. How many candidate tokens does one verification pass check, and how does verification cost grow with that number? not stated. No candidate tree or verification pass exists. Decode processes one token per step (MVM); the paper discusses MMM only for prefill, with a 16-cycle drain that is 'negligible' for large matrices. (Section IV-A1 (MMM dataflow) and IV-A2 (MVM dataflow))
- 4. Is the output identical to the target's own output (lossless), or approximate? How is quality measured and how much is lost? Approximate. The target itself is quantized (W4A8, shift-based 4-bit weights) and quality is measured as WikiText2 perplexity (2,048 context) and GSM8K accuracy against the FP16 model. Losses: RetNet-3B 16.58 to 18.22; Llama 3.2-3B 11.66 to 13.11; Llama 2-7B 5.47 to 5.81 perplexity. GSM8K: Llama 3.1-8B-Instruct 85.45 to 82.54; Llama 3.2-3B-Instruct 75.22 to 69.22. Nothing compares against a target's own sampled output. (Table III; Table IV; Section V-C)
- 5. Which target models, quantization formats and hardware were measured? Any result on a 4-bit target or a systolic array? Models: RetNet 1.3B (end-to-end hardware), RetNet 6.7B (profiling only), RetNet-3B, Llama 3.2-3B, Llama 2-7B (perplexity), Llama 3.1-8B-Instruct and Llama 3.2-3B-Instruct (GSM8K). Formats: MXINT4 weights with INT8 activations for decode; INT8 weights for prefill. Hardware: 28nm post-layout simulation, 256 PEs, 500 MHz, DDR5 51.2 GB/s. Yes, there is a 4-bit result: the W4A8 accuracy tables cover Llama models and RetNet, and the hardware is a hybrid systolic array. The end-to-end hardware numbers are only for RetNet 1.3B. (Section III; Section IV-A; Section V intro; Section V-A; Tables I-IV)
- 6. What is the headline gain over its strongest baseline, and which baseline is that? The headline is 2.45x (LISO) and 13.5x (SILO) area efficiency. Reading the Table II columns, these are this work divided by the MECLA (ISCA'24) column (247.38/100.82 and 116.55/8.63). The Keller et al. (JSSC'23) column reports higher raw LISO area efficiency (395.18, or 82.36 scaled to 28nm) than this work's 247.38. The Section V-B range '2.45-10.83x' does not match a Keller-inclusive comparison, so the 'strongest baseline' is unclear from the paper. The paper itself does not name a single strongest baseline. (Abstract; Section V-B text; Table II)

## The repo's earlier statements, checked against the paper

- **confirmed**: Hybrid Systolic Array Accelerator with Optimized Dataflow for Edge Large Language Model Inference (the only item in our notes, given as a title) (The title matches the paper's title as printed on the page. The notes contain no testable claim beyond the title, so no content claim could be checked.)

## What it means for us

["This paper does not cover speculative decoding, tree verification, draft models or any reduction in target passes, so it gives no evidence for those parts of our design. The only usable points are its evidence that decode is memory-bound at batch size one and that 4-bit weights halve weight traffic.","On quantization, the authors' own W4A8 results show a measurable loss on GSM8K (about 3 points on Llama 3.1-8B and 6 points on Llama 3.2-3B), and prior per-group 4-bit schemes with FP16 scales are reported to fail on GSM8K in their tests. Any 4-bit target we use would need its own accuracy check, and this paper does not test a 4-bit target inside a speculative loop."]

## Source log

- 2026-12-01: full text read at https://arxiv.org/html/2507.09010v1; a second reader confirmed 14 of 14 numbers; sections seen: Read verbatim (HTML, 200 OK, 50,407 characters, cut at about 39,956): Abstract; I Introduction; II Background; III Quantization Algorithm; IV Hardware Accelerator Design with IV-A Hybrid Systolic Array (IV-A1 MMM Dataflow, IV-A2 MVM Dataflow), IV-B Post-Processing Unit (IV-B1 RMSNorm, IV-B2 RoPE); V Experimental Results with V-A Architecture Comparison, V-B Comparison with Prior Works, V-C Accuracy with Proposed Quantization Scheme; VI Conclusion, cut off mid-sentence at "We". References and the rest of the Conclusion were NOT read verbatim. The tool's model-extracted summary of the remainder says the page holds only the abstract fragment, acknowledgment and references. That contradicts the verbatim text I read, so I relied on the verbatim text and did not use the summary for any finding.
- 2026-12-01: arXiv returned this title for 2507.09010 (lab/fetch.py); nothing was read.
- 2026-12-11: arXiv returned this title for 2507.09010 (lab/fetch.py); nothing was read.
