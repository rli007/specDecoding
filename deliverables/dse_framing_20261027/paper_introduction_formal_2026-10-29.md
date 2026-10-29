# Speculative Decoding on Quantized LLM Accelerators: Characterization and Design Implications

*Formal introduction draft, October 2026. Organized after the introduction of Yu et al., "Benchmarking Edge LLM Inference Accelerators." The plain-language explainer with the methods plan is `paper_intro_methods_readable_2026-10-29.md`.*

---

***Abstract*—Quantization and speculative decoding (SD) have become two of the most widely adopted techniques for accelerating large language model (LLM) decoding, yet predicting their combined benefit on specialized hardware remains challenging, because quantization reduces the very memory cost that SD relies on amortizing. This paper presents a characterization of speculative verification on quantized weight-stationary accelerators that identifies the weight-transfer costs determining verification latency and combines them with measured acceptance statistics. Using a configurable reference accelerator, we perform a sensitivity analysis to quantify how weight precision, DRAM bandwidth, and processing-element array size affect verification cost and the resulting SD speedup. We then evaluate modifications to the weight-loading path and a verification procedure that preserves the lossless guarantee of SD under block-scaled quantization. This work provides a systematic basis for selecting SD configurations and hardware parameters for quantized LLM accelerators.**

***Index Terms*—Hardware accelerator, large language model, quantization, speculative decoding.**

## I. Introduction

Large language models (LLMs) are increasingly deployed on edge devices, where inference typically serves a single user and end-to-end latency is dominated by autoregressive decoding [1], [2]. Each decode step streams the full set of model weights from off-chip DRAM while performing only one multiply-accumulate (MAC) operation per weight, leaving the compute units of an accelerator largely idle. Two techniques have been widely adopted to address this bottleneck. Quantization reduces the size of the weights, and 4-bit weight formats have become mainstream for edge inference [1], [3]–[5]. Speculative decoding (SD) instead increases the number of tokens produced per weight access: a lightweight drafter proposes several candidate tokens, and the target model verifies all of them in a single forward pass without changing its output [6]–[9].

Unfortunately, despite the widespread adoption of both techniques, it remains difficult to predict their combined benefit on a given accelerator. The challenge lies in the interaction between them. SD relies on verification being nearly free while decode is memory-bound, since the weights are read once and reused across all candidates [6]. Quantization reduces precisely the memory cost that verification amortizes, while leaving other costs unchanged.

Hence, speedups reported for each technique in isolation often cannot be combined. For example, Zhang *et al.* reported that on 4-bit weight-quantized models, verifying a draft tree on a GPU takes significantly more time than a single-token forward pass, limiting the benefit of SD [10]. Similarly, Yu *et al.* reported that on an edge accelerator, reducing Llama 3.1 8B from W8A8 to W4A8 reduces DRAM traffic by a further 1.94× but improves decode latency by only 1.06× [1]. In both cases, quantization shifts the bottleneck from DRAM to a resource that it does not reduce.

These interactions have so far been studied primarily from the algorithmic side. Prior work adapts the drafting scheme to a quantized target, for example by drafting with lower activation precision [11] or by reducing the verification burden with an intermediate model [10]. Hardware-aware methods select the size of the speculation tree from the measured verification cost of a given platform [12]. However, these approaches treat the hardware as fixed. Furthermore, the roofline models commonly used to reason about accelerator performance account only for bytes transferred and operations performed [13]. While recent accelerators integrate SD directly [14]–[17], each evaluates a single design point and hence does not isolate how weight precision and hardware resources determine the cost of verification.

Weight-stationary systolic accelerators present additional challenges beyond those of GPUs. In such accelerators, each weight is transferred twice: from DRAM into an on-chip scratchpad, and from the scratchpad into the processing-element (PE) array [18], [19]. Quantization reduces the cost of the first transfer but not the second. Moreover, single-token decode commonly executes on a vector unit [1], whereas multi-token verification executes on the array, so quantization accelerates the two phases by different amounts. For the small verification passes typical of SD, loading weights into the array, rather than DRAM bandwidth, can determine latency. Block-scaled quantization can additionally break the lossless guarantee of SD when candidates in a tree share a scaling group. Together, these factors create a design space in which the benefit of SD on quantized hardware cannot be predicted from either technique alone. Consequently, a systematic characterization of speculative verification on quantized accelerators is needed to guide both algorithm selection and hardware design.

This paper presents a characterization of speculative verification on quantized weight-stationary accelerators. We identify the weight-transfer costs that determine verification and decode latency, and establish a cost model that combines them with measured acceptance statistics. Then, to characterize the impact of each hardware parameter independently, we perform a sensitivity analysis using a configurable reference accelerator generated with Voyager [19]. Finally, we evaluate modifications to the weight-loading path, and a verification procedure that keeps quantized SD lossless.

The primary contributions of this work are:

- We identify the weight-transfer costs that determine speculative verification latency on weight-stationary accelerators, to first order.
- We establish a cost model that combines these costs with measured acceptance statistics to predict the end-to-end benefit of SD on quantized hardware.
- We perform a sensitivity analysis using a configurable reference accelerator, quantifying the impact of weight precision, DRAM bandwidth, and PE array size on verification cost and SD speedup.
- We evaluate modifications to the weight-loading path and a verification procedure that preserves the lossless guarantee of SD under block-scaled quantization.

The remainder of this paper is organized as follows. Section II provides an overview of LLM inference, quantization, and SD. Section III describes the weight-transfer costs of weight-stationary accelerators and the resulting cost model. Section IV studies sensitivity to weight precision and hardware parameters. Section V evaluates hardware modifications and lossless quantized verification. Finally, Section VI concludes the paper.

## References

[1] J. Yu, F. Conti, P. N. Whatmough, J.-S. Park, R. Rao, and P. Raina, "Benchmarking edge LLM inference accelerators: Methodology and survey," *IEEE J. Solid-State Circuits*, unpublished manuscript, 2026.

[2] P. N. Whatmough, "Generative artificial intelligence on edge devices: Models, hardware, and systems: A tutorial," *IEEE Solid-State Circuits Mag.*, vol. 17, no. 3, pp. 32–37, 2025.

[3] E. Frantar, S. Ashkboos, T. Hoefler, and D. Alistarh, "GPTQ: Accurate post-training quantization for generative pre-trained transformers," arXiv:2210.17323, 2022.

[4] J. Lin *et al.*, "AWQ: Activation-aware weight quantization for on-device LLM compression and acceleration," in *Proc. MLSys*, 2024.

[5] B. D. Rouhani *et al.*, "Microscaling data formats for deep learning," arXiv:2310.10537, 2023.

[6] Y. Leviathan, M. Kalman, and Y. Matias, "Fast inference from transformers via speculative decoding," in *Proc. ICML*, 2023, pp. 19274–19286.

[7] C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, and J. Jumper, "Accelerating large language model decoding with speculative sampling," arXiv:2302.01318, 2023.

[8] T. Cai *et al.*, "Medusa: Simple LLM inference acceleration framework with multiple decoding heads," in *Proc. ICML*, 2024, pp. 5209–5235.

[9] Y. Li, F. Wei, C. Zhang, and H. Zhang, "EAGLE-3: Scaling up inference acceleration of large language models via training-time test," in *Proc. NeurIPS*, 2025.

[10] Y. Zhang *et al.*, "Speculative decoding meets quantization: Compatibility evaluation and hierarchical framework design," arXiv:2505.22179, 2025.

[11] J. Zhao *et al.*, "QSpec: Speculative decoding with complementary quantization schemes," in *Proc. EMNLP*, 2025, pp. 4779–4795.

[12] Z. Chen *et al.*, "Sequoia: Scalable and robust speculative decoding," in *Proc. NeurIPS*, 2024.

[13] S. Williams, A. Waterman, and D. Patterson, "Roofline: An insightful visual performance model for multicore architectures," *Commun. ACM*, vol. 52, no. 4, pp. 65–76, Apr. 2009.

[14] H. Mun *et al.*, "Spectra: An asymmetric-precision speculative decoding LLM accelerator with product quantization and reconfigurable flip-flop buffers in 28nm CMOS," in *Proc. IEEE Symp. VLSI Technology and Circuits*, 2026.

[15] Y. Wang *et al.*, "A 28nm speculative-decoding LLM processor achieving 105-to-685µs/token latency for billion-parameter models," in *IEEE ISSCC Dig. Tech. Papers*, 2026, pp. 546–548.

[16] P. Dong *et al.*, "A 14.08-to-135.69token/s ReRAM-on-logic stacked outlier-free large-language-model accelerator with block-clustered weight-compression and adaptive parallel-speculative-decoding," in *IEEE ISSCC Dig. Tech. Papers*, 2026, pp. 532–534.

[17] G. Tombesi *et al.*, "SPECTRA: Adaptive execution of speculative decoding on a runtime-reconfigurable tiled architecture," in *Proc. ICCAD*, 2026.

[18] N. P. Jouppi *et al.*, "In-datacenter performance analysis of a tensor processing unit," in *Proc. ISCA*, 2017.

[19] K. Prabhu *et al.*, "Voyager: An end-to-end framework for design-space exploration and generation of DNN accelerators," arXiv:2509.15205, 2025.

---

## Author notes (not part of the manuscript)

- **Paragraph mapping to the reference intro:**
  - P1: context and the two techniques, in place of LLM growth and the accelerator explosion.
  - P2: "Unfortunately, despite…" plus the challenge.
  - P3: "Hence…", with two concrete reported examples in the role of Qin vs. Slim-Llama.
  - P4: "These difficulties…" covers what prior approaches do and why they fall short.
  - P5: "…presents additional challenges beyond…" closes with "Consequently, … is needed".
  - P6: "This paper presents…" uses the Then/Finally sequence.
  - Then the four contributions and the organization paragraph.
- **Sphinx is not named.** Its numbers (3.37×, 1.84×, 1.09 to 1.99) belong in the results section once they're re-run on the calibrated compiler. The reference accelerator here is a configurable Voyager design, as in [1].
- **Figure 1.** The reference intro opens with one. A natural equivalent is verify/decode latency ratio vs. number of verified tokens, for 16-bit and 4-bit weights on the reference accelerator, with a roofline curve. Add it once results exist.
- **[1] status.** It is cited as an unpublished JSSC manuscript; update it when it's submitted or accepted.
