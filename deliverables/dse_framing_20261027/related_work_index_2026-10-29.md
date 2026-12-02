# Related work, at a glance

## November 30, 2026 update

Can a speculative decoder spend less time in a quantized target, recover the decisions that matter for answer quality, and beat an optimized tree decoder on a balanced systolic accelerator? A measured GPU win is a secondary goal. The October index below records the earlier design-space framing. This update covers primary papers available by November 30, including recent preprints. Reported gains use each paper's own workload and baseline.

### Closest work and what to build on

| Research problem | Published method or preprint | Consequence for this project |
|---|---|---|
| Get useful tokens from a fixed set of rows | Sequoia chooses tree shape using measured hardware costs. DDTree builds a tree from one block drafter pass. DARTree applies a pretrained autoregressive correction head along individual branches. DForkTree uses target-generated n-gram statistics to correct scores after a fork and reports up to 15.1% over DDTree on Qwen3.5-4B/9B. [Sequoia](https://arxiv.org/abs/2402.12374) · [DDTree](https://arxiv.org/abs/2604.12989) · [DARTree](https://arxiv.org/abs/2608.13524) · [DForkTree](https://arxiv.org/abs/2611.12356) | Compare a cheap fork-aware scorer with ordinary DDTree on the same quantized target. Charge the table lookups or sequential head passes. A learned scorer needs to improve on the fork-aware baseline. |
| Reduce work in the target itself | HierSpec uses an intermediate model to turn a tree into a chain for the 4-bit target. Wang et al. sparsify attention, feed-forward channels, and experts during verification. TSS skips selected verifier layers according to task domain. SpecPV verifies against partial KV and periodically checks with full KV on long contexts. [HierSpec](https://arxiv.org/abs/2505.22179) · [Sparse verification](https://arxiv.org/abs/2512.21911) · [TSS](https://arxiv.org/abs/2609.26100) · [SpecPV](https://arxiv.org/abs/2512.02337) | These are direct baselines for a cheaper verifier. Pick an approximation that saves weight reads in the short-context experiment. At long context, measure the share of round time spent reading KV before choosing a cache intervention. |
| Recover quality after changing the target | KIVI groups keys per channel and values per token, and keeps a recent residual region at full precision. A later study fits low-rank attention updates against a floating-cache teacher with the packed cache active. On a frozen NF4 Llama-3.1-8B with 2-bit keys and values, it reports recovery of 60.42% of the held-out perplexity gap in one selected run. On another model, perplexity recovered far more than retrieval accuracy. LinearPatch aligns activations where layers have been removed. [KIVI](https://arxiv.org/html/2402.02750) · [KV quality recovery](https://arxiv.org/abs/2609.04263) · [LinearPatch](https://arxiv.org/abs/2505.24680) | Fit the smallest correction at the source of the error. Compare conventional activation or logit reconstruction with fitting to the first decision where the cheap and reference verifiers diverge. Evaluate the generated answers. |
| Share representations across precision levels | QSpec shares weights and KV between low-activation-precision drafting and higher-activation-precision verification. QuantSpec uses a hierarchical quantized cache for long-context self-speculation. AutoEMatic adapts precision across layers and steps, with both GPU kernels and an accelerator design. [QSpec](https://aclanthology.org/2025.emnlp-main.240/) · [QuantSpec](https://proceedings.mlr.press/v267/tiwari25b.html) · [AutoEMatic](https://arxiv.org/abs/2611.10165) | Any precision-switching proposal should account for packed bytes actually fetched, dequantization, and whether a second precision requires another weight pass. |
| Make accelerator and GPU execution credible | DeFT reuses shared-prefix KV traffic in GPU tree attention. Pando applies sampling-noise-aware pruning to parallel draft trees and models the edge hardware tradeoff. On a commercial ATOM+ NPU, an in-call KV repair scheme fits canonical cache replay and tree verification in one fixed call. Its authors also measure output changes caused by the compiled query shape. [DeFT](https://proceedings.iclr.cc/paper_files/paper/2025/hash/a6df53f082619d02b9fad64a022e5de3-Abstract-Conference.html) · [Pando](https://arxiv.org/abs/2611.32269) · [In-call KV repair](https://arxiv.org/abs/2611.35587) | Compare against a GPU kernel that already reuses the prefix. The NPU paper repairs cache order. Our branch-isolation test asks whether a rejected sibling can change numerical scales on the committed path. Pando's sampling-noise advantage needs a sampling workload. |
| Spend a controlled amount of accuracy | AdaptiveSpec accepts near-misses using a target probability ratio. Approximate Speculative Decoding budgets the cost of accepting mismatches across a request. A 12-model-pair study found that the most relaxed tested settings averaged 1.34× as many accepted tokens per round and 1.54× longer completions. [AdaptiveSpec](https://arxiv.org/abs/2609.02897) · [Approximate Speculative Decoding](https://arxiv.org/abs/2608.03447) · [Length-inflation study](https://arxiv.org/abs/2610.23818) | Record time to a completed answer, completion length and task success whenever the verifier can change the text. Fixed-token throughput answers a different question. |

### Experiments in order of information gained

1. **Recover missing DFlash paths at a fixed row budget.** On 80 MT-Bench first turns with the NF4/INT6 Llama-3.1-8B-Instruct target, DDTree commits 4.71 tokens per round at 64 rows. An oracle that sees the future reaches 6.28 using the saved top-10 candidates. Start with DForkTree-style scoring using statistics from disjoint prompts, then compare with a small learned branch correction. Give every scorer the same candidate lists. Score held-out free-running replay and price tree construction at 24 and 64 rows. The hurdle is the best tuned shape across both methods. A live equal-output check against sequential quantized decoding is needed for the exact headline. [Local oracle experiment](../../research/make_rows_pay_20261130/README.md) · [Local live checks](../eagle_acceptance_20261013/report.md)

2. **Remove a sizeable part of the target pass and buy back the quality.** Start with a contiguous group of skipped target layers that avoids streaming their weights for every row. Compare four cases on the same trees and prompts: intact target, skipped group, skipped group with a conventional LinearPatch-style repair, and an equally sized correction trained on the first changed greedy decision in real draft trees. Fit only the correction with the target frozen. Also decode sequentially with the repaired target to measure what speculation adds. The hypothesis is that a small repair can preserve decisions that change the committed path and downstream answer at less cost than running the missing layers. Track downstream KV drift in free generation. A patch that improves next-token agreement but leaves coding or reasoning impaired fails the quality test. [TSS](https://arxiv.org/abs/2609.26100) · [LinearPatch](https://arxiv.org/abs/2505.24680)

   There is a hard spending limit. On the 16-prompt balanced reference, the 24-row DFlash round projects 163.32 ms verifying and 31.48 ms drafting. If the intervention removes 30% of verify time and keeps the same token yield, it saves 49.0 ms per round. To beat the existing speculative baseline by 20%, **all repair and additional overhead together must fit in about 16.5 ms per round**. These are break-even calculations on Voyager `db08440`, Llama-3.1-8B-Instruct, NF4/INT6, 32 GB/s and a 1,024-token prefix. Recalculate with the observed token yield and charge full checks, extra passes, and cache work. [Matched round costs](../../research/sphinx_vllm_methods_20261113/sphinx_numbers.csv)

3. **Test a 2-bit committed cache with branch-local quantization.** Keep an immutable packed prefix and a small high-precision suffix for each live branch. Advance quantization groups as sequential decoding of that branch would, including across group boundaries. Compare tree decoding against the *same* sequential cache policy under reordered and masked siblings, then score both against the floating-cache target. The existing INT6 failure involves attention intermediates as well as the cache, so vary those scales independently. Evaluate short and long contexts and charge temporary suffix storage, packing and rollback. A target-side cache experiment differs from the repo's prior attempt to reproject an external drafter's accepted KV. [KIVI](https://arxiv.org/html/2402.02750) · [KV quality recovery](https://arxiv.org/abs/2609.04263) · [Prior draft-state experiment](../../docs/sd_quant_hardware_novelty_followup_2026-09-23.md)

**What would count as a win.** For exact greedy decoding, compare committed tokens and cache behavior with the same sequential quantized target. For changed targets, use paired held-out prompts, a prespecified acceptable loss per task, coding unit tests, math answer accuracy, blinded writing preference and, for KV changes, long-context retrieval. Report intervals on quality differences alongside completion latency, output length and tokens/s. Compare the repaired model against both the unrepaired approximation and the original target. On the accelerator, label Voyager projections and include controller and state costs. On GPU, measure wall-clock performance at batch one first, then at a modest serving batch, with the same prompts, precision and an optimized speculative baseline on that GPU. The repo's earlier GPU measurements used chains. [Current quality evidence](../../research/typical_quality_20261117/README.md) · [Current GPU baseline](../../research/sphinx_vllm_methods_20261113/README.md)

## October 29, 2026 index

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
