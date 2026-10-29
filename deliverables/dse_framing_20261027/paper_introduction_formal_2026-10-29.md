# Characterizing Speculative Verification on Quantized Weight-Stationary LLM Accelerators

*Formal introduction draft, October 2026. The plain-language explainer with the methods plan is `paper_intro_methods_readable_2026-10-29.md`. References are numbered independently here. Author notes follow the references.*

---

**Abstract**: Weight quantization and speculative decoding (SD) are two widely used techniques for accelerating autoregressive decoding of large language models (LLMs) on edge devices, and their speedups are often expected to compose. This paper examines that expectation on weight-stationary systolic accelerators. In such accelerators, each weight is transferred from DRAM into an on-chip scratchpad at a cost proportional to its size in bytes, and then into a compute unit at a rate that need not scale with precision: the systolic array loads one row of dequantized weights per cycle regardless of storage format. Once weights are 4-bit, this on-chip intake can bound both single-token decode and multi-token verification, and the relative intake rates of the units that execute them determine how much of the quantization speedup SD retains. Using Sphinx, a 2 mm² 7 nm edge LLM accelerator, as the reference design, we characterize verification cost across weight precision, DRAM bandwidth, array size, and weight port width, and combine it with measured acceptance statistics to identify the best SD configuration at each design point. We also compare modifications to the weight-intake path at a fixed DRAM bandwidth, and evaluate a verification procedure that keeps quantized tree verification exactly equivalent to sequential greedy decoding of the quantized model.

**Index Terms**: Hardware accelerator, large language model, quantization, speculative decoding, systolic array.

## I. Introduction

Large language models (LLMs) are increasingly deployed on edge devices such as smartphones and laptops, where inference typically serves a single user and is commonly evaluated at a batch size of one [1]. LLM inference consists of two phases: prefill, which processes the prompt and is compute-intensive, and decode, which generates one token at a time and is dominated by memory accesses to the model weights and the key-value (KV) cache [2]. Decode usually dominates end-to-end latency. On the reference accelerator of [1], cumulative decode time equals prefill time after only two generated tokens for a 128-token prompt. Each decode step reads every weight from off-chip DRAM and uses it for a single multiply-accumulate (MAC) operation, so decode is limited by memory bandwidth and the compute units remain largely idle. Between 2022 and 2026, 84 silicon-validated transformer and LLM accelerators were reported at ISSCC, the VLSI Symposium, CICC, A-SSCC, and ESSCIRC/ESSERC, 35 of which support LLMs [1].

Two techniques address the decode bottleneck from complementary directions. The first is quantization, which reduces the number of bytes transferred per token. Post-training weight-only quantization to three or four bits, as in GPTQ [3] and AWQ [4], is now standard practice for LLM decoding, and data types such as NF4 [5] and block-scaled formats in which a small group of values shares one scale factor [6] limit the resulting accuracy loss. Quantization of the KV cache further reduces memory traffic at long context lengths [7], and four-bit weights have become common among recent edge LLM accelerators [1]. While decode remains memory-bound, its latency decreases roughly in proportion to weight size. Once another resource becomes the bottleneck, further reductions yield little benefit. On the reference accelerator of [1], which executes decode on a 64-lane vector unit with a 64 GB/s DRAM interface, reducing precision from 16-bit weights and activations (W16A16) to W8A8 improves Llama 3.1 8B decode latency by 1.90×, whereas a further reduction to W4A8 improves it by only 1.06×.

The second technique is speculative decoding (SD) [8], [9], which increases the number of tokens produced per pass over the weights. A lightweight drafter proposes several candidate tokens, and the target model verifies all of them in a single forward pass, accepting the longest prefix that agrees with its own predictions. Under greedy decoding, the output is identical to that of conventional decoding. Tree-based methods such as Medusa [10] and EAGLE-3 [11] propose several candidates per position and verify the resulting token tree in one pass, which increases the expected number of tokens accepted per step. The efficiency of SD rests on the premise that, while the compute units are idle, verifying several tokens costs approximately as much as decoding one, since the weights are read once and reused across all candidates [8]. Tree-based methods extend this premise to a few tens of tokens. Most reported speedups, which reach 6.5× for EAGLE-3 [11], were obtained with 16-bit models on datacenter GPUs and TPUs.

Because quantization reduces the cost of each weight transfer and SD amortizes each transfer across more tokens, their speedups are often expected to compose. For tree-based SD with 4-bit weights, Zhang *et al.* [12] found that they do not. On A100 and RTX 3090 GPUs, verifying a draft tree on a 4-bit weight-quantized model takes significantly more time than a single-token forward pass, which limits the benefit of SD. The authors attribute this to the computational load of tree verification, which offsets the memory savings of 4-bit weights. A roofline model [13] predicts the same trend, since reducing the bytes per weight at constant arithmetic throughput lowers the number of tokens that can be verified before computation becomes the bottleneck.

On weight-stationary accelerators, the interaction has a different origin. Edge LLM accelerators typically combine matrix units for matrix-matrix products, vector units for matrix-vector and element-wise operations, software-managed on-chip scratchpads, and off-chip DRAM [1]. A common matrix-unit design is the weight-stationary systolic array, the organization of Google's first-generation TPU [14], in which a tile of weights is loaded into a grid of processing elements (PEs) and held in place while activations stream through. Each weight is therefore transferred twice: from DRAM into the scratchpad, at a cost proportional to its size in bytes, and from the scratchpad into the PEs, at a cost counted in rows. Because weights are dequantized before they enter the array, an array that loads one row per cycle needs 64 cycles to fill a 64×64 tile whether the tile was stored in 16-bit or 4-bit form.

The TPU double-buffers weight tiles to hide this fill [14], but double buffering is effective only when the array computes on each tile for at least as long as the next tile takes to load, that is, when at least as many tokens stream through the array as it has rows. Verification at batch size one streams a few tens of tokens through a 64-row array and does not reach this regime. With 16-bit weights, the exposed fill is still hidden behind the slower DRAM transfer: at 64 GB/s and 1 GHz, DRAM delivers a 64×64 BF16 tile in about 128 cycles. An NF4 tile with its scales arrives in about 33 cycles, so above roughly 33 GB/s the 64-cycle fill sets the pace, and the weight-streaming portion of verification gains at most about 2× from a fourfold reduction in weight size. A roofline model expressed in bytes and operations does not capture this limit, which is fixed in rows per cycle.

Sphinx [15], a 2 mm² 7 nm edge LLM accelerator generated with Voyager [16], illustrates the effect. It has a 64×64 systolic array, a 128-lane matrix-vector unit (MVU), and a 2 MB scratchpad, and it stores weights in NF4 with an FP8 scale per block of 64, expanding them to 6-bit integers (INT6) before computation. The MVU applies each weight to a single token vector, so the Voyager compiler runs single-token decode on the MVU and every pass of two or more tokens, including verification, on the array. In preliminary cost-model estimates for Llama 3.1 8B [17] at an assumed DRAM bandwidth of 64 GB/s, NF4 weights shorten single-token decode by 3.37× relative to BF16 but shorten verification of a 60-node tree, the default EAGLE-3 size, by only 1.84×. The ratio of verification to decode latency therefore rises from 1.09 to 1.99. The rise occurs as a step: verifying 7 tokens already costs 137.2 of the 154.4 ms required for 60 (Fig. 1), which points to a cost incurred per weight tile rather than per verified token.

Two caveats apply to these estimates. First, these estimates predate the calibration of the compiler's cost model against Sphinx's register-transfer-level (RTL) design. Second, they assume that the MVU takes in weights at the DRAM rate of 64 bytes per cycle, whereas the accelerator's high-level synthesis (HLS) source indicates a single 32-byte weight channel, which admits 64 NF4 weights per cycle, the same rate at which the array fills. If the HLS reading holds, NF4 decode is slower than estimated and the ratio falls toward one, a situation analogous to the decode plateau reported in [1]. In either case, the limit lies in the rate at which each compute unit takes in weights from the scratchpad, and that rate determines how much 4-bit weights accelerate decode and verification. Section III resolves both questions with the RTL-calibrated compiler.

> **Fig. 1 (planned).** Ratio of verification latency to single-token decode latency versus the number of verified tokens, for BF16 and NF4 weights on the reference accelerator, showing the step between one token and several.

Quantization also affects the exactness of SD. The guarantee that greedy SD reproduces conventional decoding assumes that verification computes each candidate's logits exactly as a single-token pass of the same model would. Block-scaled activation formats can violate this assumption when a scaling block spans several candidates. A candidate excluded by the tree mask still contributes to the block's shared scale, and can therefore change the rounding, and possibly the selected token, of a candidate that is accepted. In our emulation of Sphinx's INT6 activation format, all six quantized tree-verification runs we tested diverged from sequential greedy decoding of the same quantized model.

Prior work on combining quantization and SD has been carried out on GPUs. QSpec [18] drafts with weight-and-activation quantization and verifies with weight-only quantization of the same model. QuantSpec [19] drafts with a 4-bit version of the target that shares a hierarchical quantized KV cache. Zhang *et al.* [12] insert an intermediate model that converts tree drafts into sequences to reduce the verification burden on the quantized target. These studies are confined to existing GPUs and cannot vary the hardware parameters that produce the interaction. Sequoia [20] sizes the speculation tree from a measured curve of verification latency versus tree size but treats that curve as a fixed property of the platform. SpecPIM [21] co-explores architecture and dataflow for speculative inference, but for processing-in-memory systems.

SD has also reached dedicated hardware. Mun *et al.* [22] and Zhao *et al.* [23] draft at low precision and verify at 8 or 16 bits, so the cost of verifying a 4-bit target does not arise. Tombesi *et al.* [24], the approach closest to ours, switch tiles between systolic and vector execution as SD alternates between drafting and verification, but evaluate small models on an FPGA prototype and do not consider low-bit weight loading. Three ISSCC 2026 processors implement SD in silicon [25]–[27]. One prunes and quantizes the target during verification [25], and another verifies a W4A8 target [26]. Each evaluates a fixed hardware configuration. LLMCompass [28] simulates systolic designs tile by tile but has not been applied to SD or sub-16-bit weights. The survey of Yu *et al.* [1] analyzes prefill and single-token decode and asks SD papers to report draft and target costs, but does not itself evaluate multi-token verification. To our knowledge, no prior work explains how weight precision determines the cost of speculative verification on a weight-stationary accelerator, how that cost shifts with memory and array parameters, or whether block-quantized tree verification can reproduce greedy output exactly.

This paper characterizes speculative verification on quantized weight-stationary accelerators, using Sphinx as the reference design. We derive decode and verification costs from the accelerator's HLS source and an RTL-calibrated compiler, combine them with acceptance statistics measured on MT-Bench [29], and use the resulting model to locate where the speedups of quantization and SD compose.

The primary contributions of this work are:

- We characterize the on-chip weight-intake limit on speculative verification in weight-stationary accelerators. At low precision, the rate at which the array and the MVU take in weights from the scratchpad bounds verification and decode latency, and the ratio of these rates sets the verification-to-decode latency ratio. We validate this model against the HLS source and an RTL-calibrated compiler of a Voyager-generated edge LLM accelerator.
- Over a grid of weight precision and DRAM bandwidth, with sweeps of array size and weight port width (the bytes per cycle that the scratchpad delivers to a compute unit) around the Sphinx design point, we locate where the speedups of quantization and SD compose. At each point, we select the drafting scheme (chain or EAGLE-3 tree), tree size, and target precision that maximize modeled throughput, using acceptance measured on MT-Bench.
- At a fixed DRAM bandwidth, we compare three ways to raise the rate at which 4-bit weights reach the arithmetic units, and report the hardware cost of each: filling the array two rows per cycle through a port of twice the width; an MVU that applies each weight to several token vectors, which keeps small verification passes off the array; and an 8-bit copy of the target weights for verification, which adds little time where the fill rather than DRAM sets the pace.
- We identify how shared scaling blocks break the exactness of quantized tree verification, and evaluate per-token scaling groups with a deterministic parent-first tie-breaking rule for tree construction as a remedy that makes SD output identical to sequential greedy decoding of the same quantized model.

The remainder of this paper is organized as follows. Section II reviews LLM inference, quantization, and SD. Section III describes the reference accelerator and its weight-intake paths, and validates the cost model against the RTL-calibrated compiler. Section IV presents the evaluation methodology. Section V reports the sensitivity analysis and the resulting SD configurations. Section VI evaluates the hardware modifications and the exact verification procedure, and Section VII concludes the paper.

## References

[1] J. Yu, F. Conti, P. N. Whatmough, J.-S. Park, R. Rao, and P. Raina, "Benchmarking edge LLM inference accelerators: Methodology and survey," *IEEE J. Solid-State Circuits*, unpublished manuscript, 2026.

[2] P. N. Whatmough, "Generative artificial intelligence on edge devices: Models, hardware, and systems: A tutorial," *IEEE Solid-State Circuits Mag.*, vol. 17, no. 3, pp. 32–37, 2025.

[3] E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh, "GPTQ: Accurate post-training quantization for generative pre-trained transformers," arXiv:2210.17323, 2022.

[4] J. Lin *et al.*, "AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration," in *Proc. MLSys*, 2024.

[5] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, "QLoRA: Efficient finetuning of quantized LLMs," in *Proc. NeurIPS*, 2023.

[6] B. D. Rouhani *et al.*, "Microscaling data formats for deep learning," arXiv:2310.10537, 2023.

[7] Z. Liu *et al.*, "KIVI: A tuning-free asymmetric 2bit quantization for KV cache," in *Proc. ICML*, 2024.

[8] Y. Leviathan, M. Kalman, and Y. Matias, "Fast inference from transformers via speculative decoding," in *Proc. ICML*, 2023, pp. 19274–19286.

[9] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper, "Accelerating large language model decoding with speculative sampling," arXiv:2302.01318, 2023.

[10] T. Cai *et al.*, "Medusa: Simple LLM inference acceleration framework with multiple decoding heads," in *Proc. ICML*, 2024, pp. 5209–5235.

[11] Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE-3: Scaling up inference acceleration of large language models via training-time test," in *Proc. NeurIPS*, 2025, doi: 10.52202/085713-4562.

[12] Y. Zhang *et al.*, "Speculative decoding meets quantization: Compatibility evaluation and hierarchical framework design," arXiv:2505.22179, 2025.

[13] S. Williams, A. Waterman, and D. Patterson, "Roofline: An insightful visual performance model for multicore architectures," *Commun. ACM*, vol. 52, no. 4, pp. 65–76, Apr. 2009.

[14] N. P. Jouppi *et al.*, "In-datacenter performance analysis of a tensor processing unit," in *Proc. ISCA*, 2017, doi: 10.1145/3079856.3080246.

[15] Sphinx: a 2 mm² 7 nm edge LLM accelerator, Stanford University. [Citation to be added.]

[16] K. Prabhu *et al.*, "Voyager: An end-to-end framework for design-space exploration and generation of DNN accelerators," arXiv:2509.15205, 2025.

[17] A. Grattafiori *et al.*, "The Llama 3 herd of models," arXiv:2407.21783, 2024.

[18] J. Zhao *et al.*, "QSpec: Speculative decoding with complementary quantization schemes," in *Proc. EMNLP*, 2025, pp. 4779–4795.

[19] R. Tiwari *et al.*, "QuantSpec: Self-speculative decoding with hierarchical quantized KV cache," in *Proc. ICML*, 2025, pp. 59668–59686.

[20] Z. Chen *et al.*, "Sequoia: Scalable and robust speculative decoding," in *Proc. NeurIPS*, 2024, doi: 10.52202/079017-4116.

[21] C. Li *et al.*, "SpecPIM: Accelerating speculative inference on PIM-enabled system via architecture-dataflow co-exploration," in *Proc. ASPLOS*, 2024, pp. 950–965.

[22] H. Mun *et al.*, "Spectra: An asymmetric-precision speculative decoding LLM accelerator with product quantization and reconfigurable flip-flop buffers in 28nm CMOS," in *Proc. IEEE Symp. VLSI Technology and Circuits*, 2026.

[23] Y. Zhao *et al.*, "From quarter to all: Accelerating speculative LLM decoding via floating-point exponent remapping and parameter sharing," arXiv:2510.18525, 2025.

[24] G. Tombesi *et al.*, "SPECTRA: Adaptive execution of speculative decoding on a runtime-reconfigurable tiled architecture," in *Proc. ICCAD*, 2026.

[25] Y. Wang *et al.*, "A 28nm speculative-decoding LLM processor achieving 105-to-685µs/token latency for billion-parameter models," in *IEEE ISSCC Dig. Tech. Papers*, 2026, pp. 546–548, doi: 10.1109/ISSCC49663.2026.11408953.

[26] P. Dong *et al.*, "A 14.08-to-135.69token/s ReRAM-on-logic stacked outlier-free large-language-model accelerator with block-clustered weight-compression and adaptive parallel-speculative-decoding," in *IEEE ISSCC Dig. Tech. Papers*, 2026, pp. 532–534.

[27] S. Ha *et al.*, "SMoLPU: 122.1µJ/token sparse MoE-based speculative decoding language processing unit with adaptive-offload NPU-CIM core," in *IEEE ISSCC Dig. Tech. Papers*, 2026, pp. 312–314.

[28] H. Zhang, A. Ning, R. B. Prabhakar, and D. Wentzlaff, "LLMCompass: Enabling efficient hardware design for large language model inference," in *Proc. ISCA*, 2024, pp. 1080–1096, doi: 10.1109/ISCA59077.2024.00082.

[29] L. Zheng *et al.*, "Judging LLM-as-a-judge with MT-Bench and Chatbot Arena," in *Proc. NeurIPS Datasets and Benchmarks Track*, 2023.

---

## Author notes (not part of the manuscript)

- **Thesis framing changed from the explainer.** A reviewer critic pointed out that the 3.37× vs. 1.84× asymmetry rests on how the old compiler priced the MVU's weight feed (64 B/cycle), while the HLS source suggests 32 B/cycle. So the claim is now stated as "on-chip weight intake, not DRAM, sets the limit, and the ratio of the two units' intake rates sets the verify/decode ratio". This holds either way the re-run comes out. The 32 B/cycle reading would also line up with the survey's 1.06× decode plateau.
- **Fig. 1 is planned.** Draw it from the re-validated numbers. Before submission, replace the pre-calibration values (3.37×, 1.84×, 1.09 to 1.99, 137.2/154.4 ms) and drop the caveat sentences once Section III exists.
- **The 6/6 divergence** came from our PyTorch emulation. Check that the emulation groups values the way the compiler does before leaning on it. If it turns out to be an emulation artifact, soften that paragraph.
- **"At most about 2×"** is the per-tile bound: 128 BF16 cycles versus the 64-cycle fill, for the weight-streaming part only. The 1.84× estimate is consistent with it.
- **Placeholders and statuses.** [15] needs Sphinx's published citation. [1] is cited as an unpublished JSSC manuscript; update it when it's submitted or accepted.
- **SpecMQuant claims.** Only these are confirmed: tree verification is significantly slower than a single-token pass on 4-bit models, and the experiments ran on an A100 and an RTX 3090. Don't add "the speedup falls as the tree grows" or the Fig. 2 ratios until someone reads that figure directly.
- **Unconfirmed metadata.** The SpecPIM DOI (10.1145/3620666.3651352) was found but not confirmed against the ACM DL, so it is left out. Spectra [22] has no DOI yet.
- **Contributions are written as the paper's scope.** Once results exist, the bullets can state findings.
