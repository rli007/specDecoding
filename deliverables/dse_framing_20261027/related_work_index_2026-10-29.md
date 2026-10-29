# Related work, at a glance

The papers that matter for our question, grouped by topic. Numbers match the references in `paper_intro_methods_readable_2026-10-29.md`. SD = speculative decoding. "Verify" = the big model checking the drafted tokens in one pass.

## 1. Speculative decoding basics

Settled: SD is lossless and gets 2-6x on GPUs. Open: all of it assumes verifying a few dozen tokens costs about one decode step.

| Paper | What it does | Why it matters for us |
|---|---|---|
| Leviathan et al. [6]; Chen et al. [7] (2023) | Small model drafts tokens, big model checks them in one pass. Output unchanged. | Defines lossless SD. Its speedup math assumes verify is about as cheap as one decode step. |
| Medusa [8] (2024) | Extra heads on the target guess several future tokens, checked as a tree. | Where tree verification comes from. Trees tuned on FP16 GPUs. |
| EAGLE-3 [9] (2025) | Drafter reads the target's internal state. Up to 6.5x on GPUs. | The drafter we use to measure tokens per round. |
| Sequoia [15] (2024) | Picks the best tree per size from a measured verify-time curve. | Takes that curve as given. We want to know how precision and the array change it. |

## 2. Quantization basics

Settled: 4-bit weights are standard for decode and speed it up when DRAM is the limit. Open: what happens once DRAM stops being the limit.

| Paper | What it does | Why it matters for us |
|---|---|---|
| GPTQ [2]; AWQ [3] (2023; 2024) | 3-4 bit weights after training. About 3x faster generation on GPUs. | Shows 4-bit speeds up one-token decode. Doesn't look at multi-token verify. |
| QLoRA [4] (2023) | Fine-tunes a frozen 4-bit model. Introduces NF4. | Where Sphinx's NF4 weight format comes from. |
| MX formats [5] (2023) | Small blocks of low-bit values share one scale. | Idea behind Sphinx's block scales (Sphinx uses FP8 scales on blocks of 64). |
| KIVI [22] (2024) | Stores the KV cache (saved keys and values) in 2 bits. | Sphinx's KV cache format. |

## 3. SD + quantization on GPUs

Settled: the two speedups don't simply multiply with 4-bit weights. Open: why, on hardware you can actually change.

| Paper | What it does | Why it matters for us |
|---|---|---|
| SpecMQuant [12] (2025) | EAGLE-2 on 4-bit models (A100, RTX 3090). Tree verify eats the 4-bit gain. | Closest work. Same curve our early estimates show, but on GPUs, and they blame compute. |
| QSpec [13]; QuantSpec [14] (2025) | The target drafts for itself in lower precision, then verifies in higher precision. | Quantization as the drafter. GPU only, so no view of an accelerator's array. |

## 4. SD hardware (chips and architectures)

Settled: SD can run on accelerators and real silicon. Open: we didn't find any that sweeps precision, bandwidth or array size to show what sets the verify cost.

| Paper | What it does | Why it matters for us |
|---|---|---|
| Spectra, Mun et al. [16] (VLSI 2026) | 28 nm chip. 2-bit draft, 8-bit verify. Same Llama-3.1-8B target as us (per [1]). | Verify stays 8-bit, so a 4-bit target's verify cost is left open. |
| SPEQ, Zhao et al. [17] (2025) | 4-bit draft taken from the target's own FP16 weight bits. One 32x32 array runs both. | Verify stays FP16. |
| SPECTRA, Tombesi et al. [18] (ICCAD 2026) | Tiles switch between array and vector modes as SD changes phase. | Closest idea to ours. Small models on an FPGA, doesn't look at low-bit weights. |
| Wang et al. [19]; Dong et al. [20] (ISSCC 2026) | Two SD chips in real silicon. [20] uses 4-bit weights. | We found no analysis of how fast the array takes in weights during verify. |

## 5. Accelerator design and modeling tools

Settled: the weight-loading cost of a systolic array is well known. Open: what it does to SD once weights are 4-bit. (A weight-stationary systolic array is a grid of multiply-add units where weights sit still and activations stream past, so each block of weights has to be loaded in before it's used.)

| Paper | What it does | Why it matters for us |
|---|---|---|
| TPU v1 [11] (2017) | 256x256 8-bit array. Loads the next weight tile while using the current one. | Same tile-loading cost, years earlier. Before LLMs and 4-bit weights. |
| Voyager [10] (2025) | Generates array + vector-unit accelerators, with a PyTorch compiler and cost model. | Sphinx is built with it. Its cost model gives our numbers. |
| LLMCompass [21] (2024) | Tile-by-tile LLM latency simulator, ~4% end-to-end error on real hardware. | We didn't see SD or weights below 16 bits in it. |
| Yu et al. [1] (2026) | Survey of 84 transformer/LLM chips (35 support LLMs), plus one-knob studies on a Voyager design. | Our lab's. 4-bit decode hits a vector-unit limit there. One-token decode only. |

## Gaps, in one place

- Why verify gets relatively pricier at 4 bits on a systolic array. GPU papers see the curve and blame compute. (Contribution 1)
- How precision, DRAM bandwidth and array size together pick the best SD setup. Trees are still tuned on FP16 GPUs. (Contribution 2)
- Cheap hardware fixes for 4-bit verify, like loading 2 rows of weights per cycle or 8-bit weights just for verify. (Contribution 3)
- Whether quantized tree verify still gives exactly the normal output when different guesses share one rounding scale. We didn't see anyone check. (Contribution 4)

Left out on purpose: work on overlapping drafting with verification, new drafter training methods, and long-context or big-batch serving. They're real lines of work, just not our question.

## References (same numbers as the paper)

[1] J. Yu, F. Conti, P. N. Whatmough, J.-S. Park, R. Rao, P. Raina, "Benchmarking Edge LLM Inference Accelerators: Methodology and Survey," IEEE Journal of Solid-State Circuits, manuscript, 2026.

[2] E. Frantar, S. Ashkboos, T. Hoefler, D. Alistarh, "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers," ICLR 2023 (published there as OPTQ). arXiv:2210.17323.

[3] J. Lin et al., "AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration," MLSys 2024. arXiv:2306.00978.

[4] T. Dettmers et al., "QLoRA: Efficient Finetuning of Quantized LLMs," NeurIPS 2023. arXiv:2305.14314.

[5] B. D. Rouhani et al., "Microscaling Data Formats for Deep Learning," arXiv:2310.10537, 2023.

[6] Y. Leviathan, M. Kalman, Y. Matias, "Fast Inference from Transformers via Speculative Decoding," ICML 2023. arXiv:2211.17192.

[7] C. Chen et al., "Accelerating Large Language Model Decoding with Speculative Sampling," arXiv:2302.01318, 2023.

[8] T. Cai et al., "Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads," ICML 2024. arXiv:2401.10774.

[9] Y. Li, F. Wei, C. Zhang, H. Zhang, "EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test," NeurIPS 2025. arXiv:2503.01840.

[10] K. Prabhu, J. Yu, X. A. Pan, Z. Xie, A. Aleshire, Z. Chen, A. A. Ratnani, P. Raina, "Voyager: An End-to-End Framework for Design-Space Exploration and Generation of DNN Accelerators," arXiv:2509.15205, 2025.

[11] N. P. Jouppi et al., "In-Datacenter Performance Analysis of a Tensor Processing Unit," ISCA 2017. arXiv:1704.04760.

[12] Y. Zhang et al., "Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design," arXiv:2505.22179, 2025.

[13] J. Zhao et al., "QSpec: Speculative Decoding with Complementary Quantization Schemes," EMNLP 2025. arXiv:2410.11305.

[14] R. Tiwari et al., "QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache," ICML 2025. arXiv:2502.10424.

[15] Z. Chen et al., "Sequoia: Scalable and Robust Speculative Decoding," NeurIPS 2024. arXiv:2402.12374.

[16] H. Mun et al., "Spectra: An Asymmetric-Precision Speculative Decoding LLM Accelerator with Product Quantization and Reconfigurable Flip-Flop Buffers in 28nm CMOS," VLSI Symposium 2026.

[17] Y. Zhao et al., "From Quarter to All: Accelerating Speculative LLM Decoding via Floating-Point Exponent Remapping and Parameter Sharing," arXiv:2510.18525, 2025.

[18] G. Tombesi et al., "SPECTRA: Adaptive Execution of Speculative Decoding on a Runtime-Reconfigurable Tiled Architecture," ICCAD 2026. arXiv:2609.24847.

[19] Y. Wang et al., "A 28nm Speculative-Decoding LLM Processor Achieving 105-to-685µs/Token Latency for Billion-Parameter Models," ISSCC 2026. doi:10.1109/ISSCC49663.2026.11408953.

[20] P. Dong et al., "A 14.08-to-135.69Token/s ReRAM-on-Logic Stacked Outlier-Free Large-Language-Model Accelerator with Block-Clustered Weight-Compression and Adaptive Parallel-Speculative-Decoding," ISSCC 2026, paper 31.1. arXiv:2605.09375.

[21] H. Zhang, A. Ning, R. B. Prabhakar, D. Wentzlaff, "LLMCompass: Enabling Efficient Hardware Design for Large Language Model Inference," ISCA 2024. arXiv:2312.03134.

[22] Z. Liu et al., "KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache," ICML 2024. arXiv:2402.02750.
