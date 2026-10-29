# Quantization and Speculative Decoding on an Edge LLM Accelerator: When the Speedups Stop Stacking

*Draft, Raina lab, October 2026. Readable spinoff of the Oct 28 intro + methods draft. Related work is indexed separately in `related_work_index_2026-10-29.md`.*

## Abstract

Two common ways to speed up LLM decoding on a small chip are 4-bit weights and speculative decoding (SD), where a cheap drafter guesses a few tokens and the big model checks them all in one pass. People tend to assume the two speedups multiply. On GPUs they don't. Early compiler estimates for Sphinx, our lab's 7 nm edge accelerator, say they don't there either, but for a different reason. SD's checking pass runs on the systolic array, and the array loads one row of weights per cycle no matter how few bits each weight has. So 4-bit weights speed up normal decoding 3.37x but verification only 1.84x. Here we lay out the problem and plan a few simple one-knob studies (precision, DRAM bandwidth, array size, accuracy) to find when the speedups stack and which small hardware changes would help.

## I. Introduction

When a laptop or phone runs an LLM for one person, it makes one token at a time (batch size 1). For each token the chip reads every weight out of DRAM and uses each one for a single multiply-add. That's gigabytes of reads per token and very little math. So DRAM bandwidth sets the decode speed and the math units mostly sit idle. Prefill (processing the prompt) doesn't have this problem, since all the prompt tokens share one trip through the weights [1].

Two common tricks help. Quantization shrinks the weights, and speculative decoding gets more than one token out of each trip through them. This paper is about using both on a real edge accelerator.

### A. Quantization

For decode, the usual choice is 4-bit weights. GPTQ [2] and AWQ [3] get big decode speedups from them on GPUs. QLoRA's NF4 [4] is a 4-bit format whose levels are spaced to fit how weights are actually spread out. Formats like MX [5] let a small block of values share one scale, so one big value doesn't wreck its neighbors' precision.

Our lab's survey [1] finds that LLM chips mostly use 4-bit weights too. But on its reference chip, going from 16-bit weights and activations to 8-bit helped decode a lot, and going on to 4-bit weights barely helped. The vector unit, which does decode's math there, ran out of speed before DRAM did. Fewer bytes only help while bytes are the limit. Sphinx hits the same kind of wall, but during SD's verification pass instead of normal decode.

### B. Speculative decoding

Speculative decoding [6], [7] uses a cheap drafter to guess the next few tokens. The big target model then checks all the guesses in one pass, the verification pass. It keeps the guesses that match its own choices up to the first miss, plus one token of its own. With greedy decoding (always take the most likely token) the output is exactly the same as normal decoding. Just faster. We call the number of tokens kept per round "tokens per round".

The drafter can be a small separate model that guesses one chain of tokens. Or it can be a tiny network on top of the target that reuses the target's internal state, like Medusa [8] and EAGLE-3 [9]. These guess a few options per position, so the guesses branch out like a tree, and the target checks the whole tree in one pass.

Verification is supposed to be cheap. At batch 1 the chip is waiting on DRAM anyway, so checking a few dozen tokens reads the weights once, same as checking one. SD's speedup formula assumes this [6]. And most SD results come from 16-bit models on datacenter GPUs and TPUs, where it mostly holds.

### C. Hardware accelerators

Edge LLM accelerators mostly look alike at a high level: a matrix unit, a vector unit, a software-managed scratchpad (on-chip memory the compiler fills from DRAM), and an off-chip DRAM link of a few tens of GB/s that papers usually model instead of measure [1]. Our lab builds chips like this with Voyager [10], which generates the hardware and has a compiler that maps a PyTorch model onto it and estimates cycles. Sphinx was built with it and lists SD as future work.

Sphinx's matrix unit (we'll just call it the array) is a systolic array, like Google's first TPU [11]. That's a grid of small multiply-add units (processing elements, or PEs) that pass data to their neighbors every cycle. It's weight-stationary: a 64x64 tile of weights gets loaded into the grid, one weight per PE, and stays put while the activations stream through. The vector unit is a row of simple math lanes for matrix-vector products, which is mostly what 1-token decode is.

### D. The problem

It's natural to assume the two speedups multiply. SpecMQuant [12] tested this on GPUs and found they don't. With 4-bit weights, verifying an EAGLE-2 tree costs much more than a one-token pass, so the SD speedup shrinks as the tree grows. They blame the tree's extra math, and a simple roofline estimate (count bytes moved and math done, take whichever is slower) already predicts that on a GPU.

Early compiler estimates for Sphinx show the same thing, for a different reason. Every weight moves twice. First from DRAM to the scratchpad, where 4-bit weights save time because there are fewer bytes. Then into a compute unit. Normal decode uses the vector unit, which also takes weights by the byte. But verification, like any pass with two or more tokens, runs on the array. And the array loads one row of weights per cycle no matter how many bits each weight has. So with 4-bit weights the array ends up waiting on its own weight loading.

At 16-bit (BF16) weights a 60-token verification pass costs about the same as one decode step (1.09x). At NF4 it costs about two (1.99x). Put another way, NF4 speeds up normal decode 3.37x but verification only 1.84x. One caveat: these estimates come from a compiler version from before it was calibrated against the chip's RTL (the hardware description the chip is built from), so our first job is re-running them.

The weight-loading cost itself is old. TPU v1 hid it by loading the next tile while the current one is in use [11]. With 16-bit weights it also hides behind the slower DRAM. With 4-bit weights DRAM gets faster than the array's loading, and verification is exactly the pass that runs on the array.

### E. Related work and what's missing

**SD + quantization on GPUs.** SpecMQuant [12] is the closest work. QSpec [13] and QuantSpec [14] go a step further and use quantization to make the target its own drafter. The same model drafts in lower precision and verifies in higher precision. All three run on GPUs. You can't change a GPU's hardware, so they can measure the effect but can't say which hardware parameter causes it.

**Picking tree size from hardware cost.** Sequoia [15] builds the best tree for each size and picks the size from a measured curve of verify time vs. tokens on the device. Good idea, but it takes that curve as given. It doesn't tell a chip designer how the curve moves when the weight precision or the array changes.

**SD hardware.** A few chips and architectures now support SD. Spectra [16] (same Llama-3.1-8B target as us, per [1]) and SPEQ [17] draft in very low precision but verify at 8 or 16 bits. SPECTRA [18] switches tiles between array and vector modes as SD changes phase, which is the closest idea to ours, but it's tested on small models on an FPGA and doesn't look at low-bit weights. Two ISSCC 2026 chips run SD in real silicon [19], [20], and [20] uses 4-bit weights. Each of these reports one design point. We didn't find one that sweeps precision, bandwidth or array size to show what actually sets the verification cost.

**Modeling and benchmarking.** LLMCompass [21] simulates systolic designs tile by tile, but we didn't find SD or sub-16-bit weights in it. And a model that only counts bytes and math can't see a cost that depends on rows. Our lab's survey [1] is the closest in method (one knob at a time on a Voyager design), but it only studies one-token decode.

So here's the gap. We didn't find work that explains how weight precision changes the cost of SD verification on a weight-stationary accelerator, or that uses this to pick both the SD setup and the hardware. We also didn't see anyone check that quantized tree verification stays exactly lossless.

### F. What we do

We study SD on Sphinx with Llama-3.1-8B, using Voyager's compiler for cost and GPU runs for tokens per round. Four contributions:

1. **Where verification cost comes from.** One weight path costs time per byte (DRAM, vector unit). The other costs time per row (the array's weight loading). We check this against the chip's hardware source and re-run the early numbers on the calibrated compiler.
2. **A map of when quantization and SD stack**, over weight precision, DRAM bandwidth, array size and weight port width (bytes of weights per cycle into a unit), using measured tokens per round. It gives the best SD setup (method, tree size, precision) at each point.
3. **A few simple hardware changes.** (a) Load 2 rows of weights per cycle, with a weight port twice as wide to feed it. (b) Let the vector unit handle a few tokens at once, reusing each weight it loads. (c) Use 8-bit weights for the verification pass while normal decode keeps NF4. The array loads a row per cycle either way, so 8-bit might cost about the same and be more accurate (it does mean keeping a second copy of the weights).
4. **Keeping quantized SD exact.** With shared block scales one guess can change the rounding of another (Section II-E). We test giving each guessed token its own scale, plus a fixed tie-break rule for building the tree, so SD output matches normal decoding token for token.

Section II describes the setup and early numbers. Section III is the plan.

## II. Setup and what we've seen so far

### A. Sphinx

**Table 1.** Sphinx, as we model it.

| Part | Value |
|---|---|
| Process, area, clock | TSMC 7 nm, ~2 mm², ~1 GHz |
| Array (matrix unit) | 64x64 weight-stationary systolic array, 6-bit block-scaled integers (MXINT6) |
| Vector unit | 128 lanes, INT6 |
| On-chip memory | 2 MB scratchpad (2.5 MB SRAM total) |
| Weights | NF4, decoded to INT6, one FP8 (E5M3) scale per block of 64 |
| KV cache | 2-bit, KIVI-style [22] |
| Peak compute | 8.192 TOPS |
| DRAM bandwidth | not fixed by the design docs, so we treat it as 32-64 GB/s |

### B. Two weight paths

The compiler's rule is simple. A pass with one token goes to the vector unit. A pass with two or more tokens goes to the array.

```
1 token (normal decode)
  DRAM --bytes--> scratchpad --bytes--> vector unit (128 lanes)

2+ tokens (verification)
  DRAM --bytes--> scratchpad --1 row of weights per cycle--> array (64x64)
```

On the top path fewer bits means fewer bytes, so quantization helps the whole way. On the bottom path a 64x64 tile takes 64 cycles to load whether it was stored as BF16 or NF4, because weights are decoded to INT6 before they enter the array.

At 1 GHz, 64 GB/s is 64 bytes per cycle. A BF16 tile (8 KB) takes about 128 cycles to arrive from DRAM, so the 64-cycle load hides behind it. An NF4 tile (about 2 KB) arrives in about 33 cycles. Now DRAM finishes early and waits on the array.

### C. Early numbers

**Table 2.** Time per pass, early compiler estimates (Llama-3.1-8B, 64 GB/s, 1K-token context).

| Tokens in the pass | BF16 | NF4 | NF4 speedup |
|---|---|---|---|
| 1 (normal decode) | 261.0 ms | 77.4 ms | 3.37x |
| 7 (small verify) | (TBD) | 137.2 ms | (TBD) |
| 60 (default EAGLE-3 tree) | 283.8 ms | 154.4 ms | 1.84x |
| Verify/decode ratio at 60 tokens | 1.09 | 1.99 | |

At NF4, going from 1 token to 7 almost doubles the pass time. Going from 7 to 60 adds only about 17 ms more. So the extra cost comes from switching over to the array. The extra tokens themselves are cheap.

Three checks point at the array's weight loading as the limit:

- DRAM sits idle about 40% of the 60-token NF4 pass.
- Making DRAM 4x faster only cuts that pass by 11.5%.
- If math were the limit, an array with 1/8 the PEs would be way slower. At 7 tokens it's only about 20% slower.

One open issue. The chip's hardware source suggests the vector unit can only take 32 bytes of weights per cycle, but the old compiler assumed 64. If it's really 32, NF4 decode is slower than Table 2 says, and verification looks less bad next to it.

### D. Tokens per round

On a small test (6 prompts, BF16 target), EAGLE-3's tokens per round rise quickly up to a 24-node tree and then flatten (4.3 at 24 nodes, 4.8 at the default 60). A bigger tree also costs more to verify, so in our cost estimates the 24-node tree comes out about as fast as the default. We'll redo this on the full MT-Bench set (80 standard chat questions).

### E. A correctness problem

Sphinx rounds activations to 6-bit numbers in blocks that share one scale. In our PyTorch emulation, one block can hold values from several different guesses in a tree pass. So a wrong guess, which the target is supposed to ignore, can still change the rounding of a guess we keep. All 6 quantized tree runs we tried drifted away from normal greedy output, and we think this is why. We'll first check that the emulation groups values the same way the compiler does, since it might be an emulation artifact.

## III. Methods

Like the survey [1], we change one thing at a time and hold the rest fixed.

### A. Shared setup

- **Models.** Llama-3.1-8B-Instruct is the target. Drafters are EAGLE-3 (trees) and Llama-3.2-1B (chains).
- **Workload.** MT-Bench prompts, ~1K-token context, batch size 1, greedy decoding. We stay in that setting. No big batching study, no new 4-bit formats, no new drafters.
- **Cost.** Voyager's compiler estimates the time of every pass in a round (drafter calls and the verification pass). We compile one of the model's 32 identical layers plus the output layer and scale up.
- **Tokens per round.** Measured by running the real models on a GPU over the full MT-Bench set, with the 4-bit and 8-bit formats simulated in PyTorch. Tokens per round don't depend on the chip's timing, so we measure them once per setup and pair them with the modeled chip time.
- **Metric.** Time per token = round time / tokens per round, where round time is drafter time plus verification time plus small bookkeeping (like updating the KV cache). Normal one-token decoding is the baseline.

We do the re-check first, then branches 1-4, then branch 5.

### First: re-check the numbers

We re-run Table 2 on the calibrated compiler and add a 2-token point. We read the chip's hardware source for the weight port into each unit. And we ask the hardware team three short questions:

1. How wide is the weight port into each unit, and how many are there, in the taped-out chip?
2. What DRAM bandwidth should we assume?
3. Was the calibration checked for both one-token and multi-token passes?

If 1-token decode turns out slower, the gap between decode and verification shrinks. Then both paths are limited by moving weights around inside the chip, and that's what we'd write up. Either result is worth reporting.

### Branch 1. Verification cost vs. tokens

- **Vary:** tokens per pass from 1 to ~128, at BF16, INT8 and NF4.
- **Hold fixed:** 64 GB/s, 64x64 array, 1K context.
- **Look for:** where the cost jumps, and how flat the curve stays after that.

### Branch 2. DRAM bandwidth

- **Vary:** DRAM bandwidth from 16 to 256 GB/s (our assumed Sphinx range is 32-64).
- **Hold fixed:** 64x64 array; BF16 and NF4; 1, 7 and 60 tokens.
- **Look for:** which part of a step waits on DRAM and which waits on the array, and the bandwidth past which verification stops getting faster.

### Branch 3. Array size and weight port width

- **Vary:** array size (32x32, 64x64, 128x128), once with the weight port scaled to the array and once with it fixed at 32 bytes per cycle. Then port width alone at 64x64.
- **Hold fixed:** NF4, 64 GB/s, 1, 7 and 60 tokens.
- **Look for:** a simple test of the row-loading story. A 128x128 array loads 128 weights per row, so with a matching port the verify/decode ratio should drop toward 1. With the port stuck at 32 bytes it should stay near 2. A wider port alone at 64x64 shouldn't help much, since one row of 64 NF4 weights is already exactly 32 bytes. If the results come out differently, the row-loading story is wrong and we say so.

### Branch 4. Quantization vs. accuracy and tokens per round

- **Target quality.** Perplexity (how well the model predicts real text, lower is better) and MT-Bench score for BF16, INT8 and NF4 targets.
- **Drafter precision.** How tokens per round change as we quantize the drafter.
- **Target precision.** Whether quantizing the target changes tokens per round.
- **Exact-match check.** With a separate scale for each guessed token and a fixed parent-first tie-break, SD output should match normal greedy decoding token for token at every precision. We check that it does.

### Branch 5. Put it together

For normal decoding, chain SD, and EAGLE-3 trees from 8 to 60 nodes, we combine tokens per round (branch 4) with cost (branches 1-3) to get tokens/s at each precision and bandwidth. The result is a map of which setup wins where, and where quantization and SD stack.

Then we try the three hardware changes from contribution 3, but only where branches 1-3 say row loading is the limit. To keep it fair we compare them at the same weight bytes per cycle into the compute units, so no change wins just by getting a wider pipe than the others.

### What we report

**Table 3.** Metrics, adapted from the survey's reporting table [1] (energy is out of scope for now).

| Metric | Meaning |
|---|---|
| Time per token | main metric (Section III-A) |
| Tokens per round | measured on a GPU |
| Verify/decode ratio | verification pass time / 1-token decode time |
| DRAM traffic per token | bytes read from DRAM per token kept |
| Array utilization | share of array cycles doing useful math |
| DRAM idle | share of a step DRAM spends waiting |
| Quality | perplexity, MT-Bench score, exact match vs. greedy |

## References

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
