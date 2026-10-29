# Characterizing Speculative Verification on Quantized Weight-Stationary LLM Accelerators

*Formal introduction draft, October 2026. The plain-language explainer with the methods plan is `paper_intro_methods_readable_2026-10-29.md`. References are numbered independently here. Author notes follow the references.*

---

**Abstract**: Weight quantization and speculative decoding (SD) are two widely used techniques for accelerating autoregressive decoding of large language models (LLMs) on edge devices, and their speedups are commonly assumed to compose. This paper examines that assumption on weight-stationary systolic accelerators. In such an architecture, each weight is transferred twice: from DRAM into an on-chip scratchpad, at a cost proportional to its size in bytes, and from the scratchpad into the processing-element (PE) array, at a rate of one decoded row per cycle that does not depend on storage precision. Quantization reduces only the first cost. Because single-token decode and multi-token verification execute on different units, quantization accelerates decode substantially more than verification. Using Sphinx, a 2 mm² 7 nm edge LLM accelerator, as the reference design, we characterize verification cost as a function of weight precision, DRAM bandwidth, array size, and weight port width; combine it with measured acceptance statistics to identify the best SD configuration at each design point; evaluate modifications to the weight-loading path under matched resources; and specify a verification procedure that keeps quantized tree verification exactly equivalent to greedy decoding.

**Index Terms**: Hardware accelerator, large language model, quantization, speculative decoding, systolic array.

## I. Introduction

Large language models (LLMs) are increasingly deployed on edge devices such as smartphones and laptops, where inference typically serves a single user at a batch size of one [1], [2]. In this setting, autoregressive decoding accounts for most of the end-to-end latency at short and moderate prompt lengths [1]. Each generated token requires a full forward pass in which every weight is read from off-chip DRAM and used for a single multiply-accumulate (MAC) operation. Decode is therefore limited by memory bandwidth rather than arithmetic throughput, and the matrix units of an edge accelerator remain largely idle. Prefill, which processes all prompt tokens in one pass and reuses each weight across them, is compute-bound and does not share this limitation.

Two techniques address the decode bottleneck from complementary directions. The first is quantization, which reduces the number of bytes transferred per token. Post-training weight-only quantization to three or four bits, as in GPTQ [3] and AWQ [4], is now standard practice for LLM decoding, and data types such as NF4 [5] and block-scaled formats in which a small group of values shares one scale factor [6] limit the resulting accuracy loss. Quantization of the key-value (KV) cache further reduces memory traffic at long context lengths [7]. Four-bit weights have also become common among recently published edge LLM accelerators [1]. While decode remains memory-bound, its latency decreases roughly in proportion to weight size. Once DRAM is no longer the bottleneck, however, further reductions yield little benefit. On a reference Voyager-generated accelerator, reducing precision from W16A16 to W8A8 improves Llama 3.1 8B decode latency by 1.90×, whereas a further reduction to W4A8 improves it by only 1.06×, because the vector unit becomes the limiting resource [1].

The second technique is speculative decoding (SD) [8], [9], which increases the number of tokens produced per pass over the weights. A lightweight drafter proposes several candidate tokens, and the target model verifies all of them in a single forward pass, accepting the longest prefix that agrees with its own predictions. Under greedy decoding, the output is identical to that of conventional decoding. Tree-based methods such as Medusa [10] and EAGLE-3 [11] propose several candidates per position and verify the resulting token tree in one pass, which increases the expected number of tokens accepted per step. The efficiency of SD rests on the premise that verifying a few tens of tokens costs approximately as much as decoding one, since the weights are read once and reused across all candidates [8]. Most reported speedups, which reach 6.5× for EAGLE-3 [11], were obtained with 16-bit models on datacenter GPUs and TPUs, where this premise largely holds.

Dedicated edge LLM accelerators share a common organization: a matrix unit for matrix-matrix products, usually a systolic array; a vector unit for matrix-vector products and element-wise operations; a software-managed on-chip scratchpad; and an off-chip DRAM interface [1]. In a weight-stationary systolic array, a tile of weights is loaded into the PEs and held in place while activations stream through, an organization used since the first-generation TPU [12]. Frameworks such as Voyager [13] generate accelerators of this kind together with a compiler that maps PyTorch models onto them. Between 2022 and 2026, 84 silicon-validated transformer and LLM accelerators were reported at the major solid-state circuits conferences [1], and several recent designs integrate SD directly [14], [15], [16].

Because quantization reduces the cost of each weight transfer and SD amortizes each transfer across more tokens, it is natural to expect their speedups to multiply. On GPUs, this expectation does not hold. Zhang *et al.* [17] report that with 4-bit weights, verifying an EAGLE-2 draft tree costs substantially more than a single-token forward pass on both an A100 and an RTX 3090, so that the speedup of SD over the quantized baseline decreases as the tree grows. They attribute this effect to the computational load of tree verification, which offsets the memory savings of 4-bit weights. The trend is consistent with a roofline model [18]: reducing the bytes per weight at constant arithmetic throughput lowers the number of tokens that can be verified before computation becomes the bottleneck.

On weight-stationary accelerators, the same trend arises from a different mechanism. Each weight is transferred twice, first from DRAM to the on-chip scratchpad and then from the scratchpad into the PE array. The cost of the first transfer is proportional to the number of bytes and decreases with quantization. The cost of the second is set by the rate at which the array loads weights, one decoded row per cycle, so a 64×64 tile requires 64 cycles whether it was stored in a 16-bit or a 4-bit format. This fill time is well known; the TPU double-buffers weight tiles to hide it [12]. With 16-bit weights it is also hidden behind the slower DRAM transfer. With 4-bit weights, however, DRAM delivers a tile faster than the array can absorb it, and the array waits on its own weight loading.

The effect is pronounced on Sphinx [19], a 2 mm² 7 nm edge LLM accelerator with a 64×64 systolic array, a 128-lane matrix-vector unit, and NF4 weights. Its compiler dispatches single-token decode to the matrix-vector unit, whose weight feed scales with storage width, and every pass of two or more tokens, including SD verification, to the systolic array. Preliminary cost-model estimates for Llama 3.1 8B at a DRAM bandwidth of 64 GB/s indicate that NF4 weights accelerate single-token decode by 3.37× relative to BF16 but 60-token verification by only 1.84×, which raises the ratio of verification latency to decode latency from 1.09 to 1.99 (Fig. 1). These estimates predate the calibration of the compiler's cost model against the accelerator's RTL and are re-validated in Section V.

> **Fig. 1 (planned).** Ratio of verification latency to single-token decode latency versus the number of verified tokens, for BF16 and NF4 weights on the reference accelerator, alongside the GPU trend reported by Zhang *et al.* [17].

Prior work addresses parts of this problem. On GPUs, QSpec [20] and QuantSpec [21] use quantization to construct a self-speculative drafter, and Zhang *et al.* [17] reduce the verification breadth of the quantized target with an intermediate model. These studies measure the interaction between quantization and SD but cannot vary the hardware that produces it. Sequoia [22] selects the size and shape of the speculation tree from a measured curve of verification latency versus tree size, but treats that curve as a fixed property of the platform. On the hardware side, Spectra [14] and SPEQ [23] draft at low precision while verifying at 8 or 16 bits, SPECTRA [24] reconfigures tiles between systolic and vector execution as SD alternates between its phases, and two ISSCC 2026 processors implement SD in silicon [15], [16]. Each of these reports a single design point. LLMCompass [25] models systolic designs at tile granularity but, to our knowledge, models neither SD nor sub-16-bit weights, and a model expressed only in bytes and operations cannot capture a cost determined by rows per cycle. Finally, the survey of Yu *et al.* [1] applies a one-parameter-at-a-time sensitivity analysis to a Voyager-generated accelerator but considers only single-token decode. We are not aware of work that explains how weight precision determines the cost of speculative verification on a weight-stationary accelerator, or that uses this relationship to select the SD configuration and the hardware parameters jointly. Nor have we found a quantized tree verifier whose output has been shown to match conventional decoding exactly when candidates share block-scaling groups.

This paper presents a characterization of speculative verification on quantized weight-stationary accelerators, using Sphinx as the reference design. We first establish a cost model with two weight paths, one priced in bytes and one priced in rows, ground it in the accelerator's HLS source and an RTL-calibrated compiler, and re-validate the preliminary estimates. We then vary weight precision, DRAM bandwidth, array size, and weight port width one parameter at a time, and combine the resulting verification costs with acceptance statistics measured on MT-Bench to identify the best SD configuration at each design point. Finally, we evaluate modifications to the weight-loading path under matched resources, and we specify a verification procedure that preserves exact equivalence to greedy decoding under block-scaled quantization.

The primary contributions of this work are:

- We identify the two weight-transfer costs that determine speculative verification latency on a weight-stationary accelerator, one proportional to bytes and one proportional to rows, and validate this model against the HLS source and RTL-calibrated compiler of a Voyager-generated edge LLM accelerator.
- We map where the speedups of quantization and SD compose and where they do not, across weight precision, DRAM bandwidth, array size, and weight port width, and identify the best SD method, tree size, and precision at each point using measured acceptance statistics.
- We compare three modifications to the weight-loading path at equal weight bandwidth: loading two rows per cycle through a port of twice the width, a matrix-vector unit that reuses each weight across several tokens, and 8-bit weights for verification with 4-bit weights retained for single-token decode.
- We specify and evaluate a verification procedure for block-quantized speculation trees, based on per-token scaling groups and a deterministic tie-breaking rule, that keeps SD output identical to conventional greedy decoding.

The remainder of this paper is organized as follows. Section II reviews LLM inference, quantization, and SD. Section III describes the reference accelerator and its two weight-transfer paths. Section IV presents the evaluation methodology. Section V reports the sensitivity analysis and the resulting SD configurations, and Section VI evaluates the hardware modifications and the exact verification procedure. Section VII concludes the paper.

## References

[1] J. Yu, F. Conti, P. N. Whatmough, J.-S. Park, R. Rao, and P. Raina, "Benchmarking edge LLM inference accelerators: Methodology and survey," *IEEE J. Solid-State Circuits*, manuscript, 2026.

[2] P. N. Whatmough, "Generative artificial intelligence on edge devices: Models, hardware, and systems: A tutorial," *IEEE Solid-State Circuits Mag.*, vol. 17, no. 3, pp. 32-37, 2025.

[3] E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh, "GPTQ: Accurate post-training quantization for generative pre-trained transformers," in *Proc. ICLR*, 2023 (published as OPTQ). arXiv:2210.17323.

[4] J. Lin *et al.*, "AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration," in *Proc. MLSys*, 2024.

[5] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, "QLoRA: Efficient finetuning of quantized LLMs," in *Proc. NeurIPS*, 2023.

[6] B. D. Rouhani *et al.*, "Microscaling data formats for deep learning," arXiv:2310.10537, 2023.

[7] Z. Liu *et al.*, "KIVI: A tuning-free asymmetric 2bit quantization for KV cache," in *Proc. ICML*, 2024.

[8] Y. Leviathan, M. Kalman, and Y. Matias, "Fast inference from transformers via speculative decoding," in *Proc. ICML*, 2023, pp. 19274-19286.

[9] C. Chen *et al.*, "Accelerating large language model decoding with speculative sampling," arXiv:2302.01318, 2023.

[10] T. Cai *et al.*, "Medusa: Simple LLM inference acceleration framework with multiple decoding heads," in *Proc. ICML*, 2024.

[11] Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE-3: Scaling up inference acceleration of large language models via training-time test," in *Proc. NeurIPS*, 2025.

[12] N. P. Jouppi *et al.*, "In-datacenter performance analysis of a tensor processing unit," in *Proc. ISCA*, 2017, doi: 10.1145/3079856.3080246.

[13] K. Prabhu, J. Yu, X. A. Pan, Z. Xie, A. Aleshire, Z. Chen, A. A. Ratnani, and P. Raina, "Voyager: An end-to-end framework for design-space exploration and generation of DNN accelerators," arXiv:2509.15205, 2025.

[14] H. Mun *et al.*, "Spectra: An asymmetric-precision speculative decoding LLM accelerator with product quantization and reconfigurable flip-flop buffers in 28nm CMOS," in *Proc. IEEE Symp. VLSI Technology and Circuits*, 2026.

[15] Y. Wang *et al.*, "A 28nm speculative-decoding LLM processor achieving 105-to-685µs/token latency for billion-parameter models," in *IEEE ISSCC Dig. Tech. Papers*, 2026, doi: 10.1109/ISSCC49663.2026.11408953.

[16] P. Dong *et al.*, "A 14.08-to-135.69token/s ReRAM-on-logic stacked outlier-free large-language-model accelerator with block-clustered weight-compression and adaptive parallel-speculative-decoding," in *IEEE ISSCC Dig. Tech. Papers*, 2026, pp. 532-534.

[17] Y. Zhang *et al.*, "Speculative decoding meets quantization: Compatibility evaluation and hierarchical framework design," arXiv:2505.22179, 2025.

[18] S. Williams, A. Waterman, and D. Patterson, "Roofline: An insightful visual performance model for multicore architectures," *Commun. ACM*, vol. 52, no. 4, pp. 65-76, 2009.

[19] Sphinx: a 2 mm² 7 nm edge LLM accelerator, Stanford University. [Citation to be added.]

[20] J. Zhao *et al.*, "QSpec: Speculative decoding with complementary quantization schemes," in *Proc. EMNLP*, 2025, pp. 4779-4795.

[21] R. Tiwari *et al.*, "QuantSpec: Self-speculative decoding with hierarchical quantized KV cache," in *Proc. ICML*, 2025.

[22] Z. Chen *et al.*, "Sequoia: Scalable and robust speculative decoding," in *Proc. NeurIPS*, 2024.

[23] Y. Zhao *et al.*, "From quarter to all: Accelerating speculative LLM decoding via floating-point exponent remapping and parameter sharing," arXiv:2510.18525, 2025.

[24] G. Tombesi *et al.*, "SPECTRA: Adaptive execution of speculative decoding on a runtime-reconfigurable tiled architecture," in *Proc. ICCAD*, 2026.

[25] H. Zhang, A. Ning, R. B. Prabhakar, and D. Wentzlaff, "LLMCompass: Enabling efficient hardware design for large language model inference," in *Proc. ISCA*, 2024, pp. 1080-1096.

---

## Author notes (not part of the manuscript)

- **Fig. 1 is planned.** It should be drawn from the re-validated Sphinx numbers, not the pre-calibration ones quoted in the text.
- **The Sphinx numbers** (3.37×, 1.84×, 1.09 to 1.99) are pre-calibration compiler estimates. Replace them with the re-run values before submission. If the re-run changes the picture, revise this paragraph.
- **Placeholders.** [19] needs Sphinx's published citation. [1] is cited as a JSSC manuscript; update its status.
- **Contributions are written as the paper's scope.** Once results exist, the bullets can state findings.
- **Section numbering assumes a planned outline.** Section V is results and Section VI is the remedies and exactness. Adjust as needed.
