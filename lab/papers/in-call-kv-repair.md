---
key: in-call-kv-repair
title: Tree Speculative Decoding with In-Call KV Repair on a Commercial Static-Graph NPU
authors: Sungwon Woo, Seyeon Kim
year: 2026
id: arXiv:2611.35587
url: https://arxiv.org/abs/2611.35587
identity: verified 2026-12-11
depth: read
checked: 2026-11-30
bears_on: hardware, rows
one_line: The paper presents a tree speculative-decoding verifier for a static-graph NPU that repairs KV order inside the next fixed-shape call.
---

## What it does

The paper runs tree speculative decoding on Rebellions ATOM+ NPU, whose compiled graphs have a fixed query length, so the authors use a fixed 32-row target call per round. Each call holds R repair rows and 32-R tree rows. Repair rows re-score accepted tokens whose KV landed out of canonical order, so no separate cache-movement call is needed (Section 4, Figure 1). Tree rows come from the DFlash drafter's single-pass factorized probabilities: the anchor and the full greedy path are seeded, then a max-heap fills the rest, with the top four tokens per depth (Section 4). Tree attention is expressed through per-token rotary tables and an ancestor mask (Section 2, Section 4). The speed gain has two parts. Removing chunk-boundary replay from the linear verifier gave 55.6% (Section 3). The 32-row tree with a grouped 32-row projection head then beat the fastest linear baseline by about 12-13% in throughput and cut energy per token by 10-11% (Section 6). The 32-row call costs only 3.5% more than a 16-row call on 4B (Section 5.1), so spare rows are cheap.

## Setup

Targets: Qwen3-4B (one NPU card) and Qwen3-8B (two cards tensor-parallel, with the drafter and projection heads on a third card) (Section 2, Section 6). Drafter: DFlash public block-size-16 checkpoints; one anchor plus 15 draft predictions per block (Section 2). Precision: frozen FP16 artifacts for drafter and heads (Section 6). The roofline assumes FP16 at two bytes per weight (Section 5.1). No quantized target (no 4-bit or other quantization format) was measured. Hardware: Rebellions ATOM+ (RBLN-CA22) PCIe cards, SDK 0.10.2 (Section 2). Serving stack: the authors' own standalone research wrapper around the SDK's compiled masked-prefill graph; vllm-rbln is mentioned only in Related Work (Sections 2, 8, 9). Baselines: R16 (16-row linear with chunk-boundary replay), L64 (64-row replay), D16 (16-row direct-start linear), with D16-H16 and D16-H32 as the linear controls in the confirmation (Sections 3, 6). Dataset: GSM8K, 60 prompts for the exploratory runs and 120 questions sampled from 819 test items for the confirmation. Decoding is greedy with a 2048-token cap (Sections 3, 6).

## Numbers

- 59.31 vs 92.29 tok/s (R16 vs D16): Linear verifier with chunk-boundary replay vs direct start, same 16-row graph, Qwen3-4B, 60 GSM8K prompts; target calls 6549 vs 3556 (Table 1; Section 3)
- 55.6%: Throughput gain from removing replay (D16 over R16); the authors say tree gains measured against replaying baselines are overstated (Section 3; Section 1 (contribution 1))
- +3.5% (1.3 ms): Per-call target latency, 16 rows to 32 rows, Qwen3-4B masked-prefill, prefix 256, API median of 30 calls (Section 5.1; Figure 3)
- +30 ms: Per-call target latency added going from 32 rows to 128 rows, Qwen3-4B, prefix 256 (Section 5.1)
- 94.71 vs 106.24 tok/s (+12.2%, 95% CI 10.7-13.8%): Aggregate throughput, T32-H32 tree vs D16-H16 (fastest linear control), Qwen3-4B, 120 GSM8K questions x 3 repeats, greedy (Table 2; Section 6)
- 79.11 vs 89.56 tok/s (+13.2%, 95% CI 12.1-14.4%): Aggregate throughput, T32-H32 vs D16-H16, Qwen3-8B (TP2 + 1 card), same 120 questions (Table 2; Section 6)
- 0.590 to 0.531 J/token (-10.0%): Gross board energy per token, T32-H32 vs D16-H16, Qwen3-4B (one card) (Table 2; Section 6)
- 1.694 to 1.507 J/token (-11.1%): Gross board energy per token, T32-H32 vs D16-H16, Qwen3-8B (three cards) (Table 2; Section 6)
- 55/120 (4B) and 9/120 (8B) changed outputs: Prompts whose output text differs from D16-H16 repeat 1; D16-H32 changes 20/120 on 4B and 0/120 on 8B (Table 2; Section 6)
- 104 to 103 correct (4B); 104 to 105 correct (8B); McNemar p = 1: GSM8K accuracy shift, T32-H32 vs D16-H16, each repeat, 120 questions (Section 6)
- 5.45 to 6.70 accepted tokens per step: Average accepted tokens including the anchor, linear 32-row (same graph) vs initial 32-row tree with 16-row head, 60 prompts (an earlier variant, not the final T32-H32) (Section 5.2)
- 0.93 rows (average R of 32): Repair rows per verification step across 2,953 steps in a 60-prompt run (Section 4)
- up to 0.81 (max absolute hidden-state difference): Query shape alone, linear paths scored at q in {16,32,64}, final-layer hidden states; tree vs linear at the same q shifts by up to 0.50 (Section 7)
- 0.41 (4B) and 0.375 (8B) max absolute error: Tree rows vs linear scoring of the same tokens; above the paper's preset equivalence threshold, so the strict cross-layout check failed (Section 4)

## Limits the paper states

- Stated scope: a single accelerator family, SDK 0.10.2, two Qwen3 sizes, and greedy GSM8K decoding (Section 9).
- The 16- and 32-row target graphs needed a high-level shape check bypassed in a standalone research wrapper, so these shapes are not supported out of the box (Section 9).
- The 8B run changes model scale and multi-card placement together and reuses the 120-question sample from 4B. 120 questions lack the power to rule out small accuracy regressions (Section 9).
- Bootstrap intervals capture question sampling, not machine-to-machine variance. Energy is gross board power on occupied cards, with no idle subtraction and no host power (Section 9).
- Cumulative timers come from runs whose trajectories differ, so they do not isolate fixed-work speedups. No memory-traffic counters were collected for the projection-head explanation. Roofline estimates assume FP16 at peak rates, and compiled kernel precision was not inspected (Section 9).
- Correctness checks compare model outputs and do not read raw device KV buffers. KV compaction via the runtime's explicit copy, the OpenPangu stack and the newer vendor plugin were not compared (Section 9).
- The end-to-end runs test rotary tables, ancestor masking, in-call repair and the grouped head as one bundle, so the components are not isolated (Section 9).
- The tree output differs from linear output on some prompts, so the comparison is between two end-to-end decoders, not bit-exact implementations (Section 6). The stricter cross-layout check did not pass (Section 4).

## Answers to our questions

- Q1: How many passes over the target's weights does one round take, and does the method reduce target work per accepted token (skipped layers, sparsity, lower precision, partial or periodic verification)? One compiled 32-row target call per decoding step; repair and tree rows share it, and no separate cache-movement call is made. The paper does not skip layers, use sparsity, lower precision, or verify partially or periodically; targets are FP16. The savings come from fewer target calls: R16 made 6549 target calls and D16 made 3556 (same 60 prompts). Tree gains are measured against the direct-start linear baseline. The paper does not report target calls per accepted token for the final T32-H32 configuration. (Section 1; Section 4 (Figure 1); Table 1; Section 5.1; Section 6)
- Q2: How many candidate tokens (tree nodes or rows) does one verification pass check, and how are they chosen? Each call has 32 query rows: R repair rows (average 0.93) for committed tokens out of canonical order, plus 32-R tree rows. The tree builder seeds the anchor and all 15 sequential argmax predictions, then fills the rest of the budget from a max-heap keyed by cumulative factorized DFlash log-probabilities, using the top four tokens per depth. The selection rule was chosen in an earlier GPU screen over fixed prefixes of 12 GSM8K prompts. The paper does not state a fixed number of tree nodes, since the budget varies with R. (Section 4; Section 4 (Figure 2))
- Q3: Is the output identical to the target's own greedy or sampled output (lossless), or approximate? If approximate, how is quality measured and how much is lost? Not lossless in the paper's terms. Decoding is greedy only. Output text changes on 55/120 prompts for 4B and 9/120 for 8B against D16-H16, and the paper attributes this to floating-point and compiled-shape effects. Quality is measured by GSM8K correctness: 4B goes from 104 to 103 correct (one lost, none gained) and 8B from 104 to 105, with McNemar p = 1. The paper also traces one lost 4B answer to the query-shape change alone (same 269-token prefix, 32-row graph). Sampled decoding was not tested. (Section 6 (Table 2); Section 7; Section 4)
- Q4: What is the drafter (size, passes per round, extra parameters), and how much does drafting cost relative to the target? Drafter: DFlash block-diffusion model conditioned on target hidden states, public block-size-16 checkpoints, one pass per round producing 15 predictions after an anchor. Its parameter count is not stated. The tree builder reuses that single pass, without branch re-conditioning. Extra compiled parts: a 32-row projection head (and 16-row heads for draft and prompt-bonus projections). The drafter-to-target cost ratio is not stated. Non-target costs reported: in the initial 32-row tree run, projection time rose from 33.2 s to 41.9 s and host tree selection from 6.3 s to 11.4 s. In the confirmation, the 32-row head cut head runtime-API time from 37.4 s to 26.0 s in the exploratory sweep. (Section 2; Section 4; Section 5.2)
- Q5: Which target models, quantization formats and hardware were measured? Is there any result on Llama-3.1-8B or on a 4-bit target? Targets: Qwen3-4B and Qwen3-8B only. Quantization: none stated; frozen FP16 artifacts, and roofline numbers assume FP16. No 4-bit result. Hardware: Rebellions ATOM+ (RBLN-CA22) PCIe, SDK 0.10.2. Llama-3.1-8B is not mentioned in the paper. (Section 2; Section 6; Section 5.1; Section 9)
- Q6: What is the headline gain over its strongest baseline, and which baseline is that? Strongest baseline: D16-H16, the fastest linear control, a 16-row direct-start verifier with the 16-row projection head. Gain: T32-H32 is +12.2% aggregate throughput on Qwen3-4B (95% CI 10.7-13.8%) and +13.2% on Qwen3-8B (CI 12.1-14.4%). Energy per token drops 10.0% and 11.1%. The paper also notes that the replaying baseline it started from was 55.6% slower, so gains against it would be overstated. (Section 6 (Table 2); Abstract; Section 3; Section 10)
- Q7: Does the paper say how verification cost grows with the number of tokens verified at once, or does it treat verification as one flat cost? Not flat. The paper measures 4B masked-prefill latency at q = 16, 32, 64 and 128 (prefix 256). Going from 16 to 32 rows adds only 1.3 ms (3.5%). Going from 32 to 128 rows adds 30 ms. DMA stays near 35-38 ms, while compute scales roughly linearly with q. A roofline estimate gives dense matmul time from 3.6 ms at q = 16 to 29.1 ms at q = 128. The paper says cost 'rises steeply beyond' 32 rows. Measurements are for 4B only. (Section 1 (contribution 1); Section 5.1; Figure 3)
- Claim test (a): On a commercial ATOM+ NPU, an in-call KV repair scheme fits canonical cache replay and tree verification in one fixed call. Its authors also measure output changes caused by the compiled query shape. Confirmed with a wording caveat. One fixed 32-row call carries repair and tree rows (Abstract; Section 4). The paper's replay is chunk-boundary replay, which it removes (Section 3), and its repair re-scores out-of-order accepted tokens instead. Output changes from compiled query shape are measured (Section 6 Table 2; Section 7). (Abstract; Section 3; Section 4; Section 6; Section 7)
- Claim test (b): The NPU paper repairs cache order. Confirmed. The paper states that the caller must restore accepted tokens to canonical positions. Its repair re-scores the committed tokens inside the next call rather than moving cache entries in a separate call. It does not read back raw KV buffers to check this (Section 9). (Section 2; Section 4; Section 9)

## The repo's earlier statements, checked against the paper

- **confirmed**: On a commercial ATOM+ NPU, an in-call KV repair scheme fits canonical cache replay and tree verification in one fixed call. (The paper packs repair rows and tree rows into one fixed 32-row call (Abstract; Section 4; Figure 1). Its 'replay' is the chunk-boundary replay it removed (Section 3), and the repair step re-scores accepted tokens out of canonical order. Wording differs slightly from the claim.)
- **confirmed**: Its authors also measure output changes caused by the compiled query shape. (Section 6 reports changed outputs (55/120 on 4B, 9/120 on 8B, and 20/120 for the 32-row head alone on 4B). Section 7 measures hidden-state shifts from query shape alone (up to 0.81) and traces one lost 4B answer to the 16-to-32-row graph change.)
- **confirmed**: The NPU paper repairs cache order. (Section 2 says accepted tokens beyond a mismatch land out of canonical order and the caller must restore them to canonical positions. Section 4 describes the repair as re-scoring those tokens in the next call.)

## What it means for us

["The paper runs one 32-row target call per round on FP16 Qwen3-4B and 8B, and reports that 16-to-32 rows adds only 3.5% per call on 4B. Its reported gain is fewer target calls and more accepted tokens per round, not lower precision or skipped target work, so its pass counts do not transfer directly to a 4-bit target. The paper reports no quantized result, and its Section 5.1 cost curve is measured only on 4B.", "The gain is about 12-13% throughput and 10-11% energy per token over its fastest direct-start linear baseline, and the paper says a replaying baseline would overstate tree gains by 55.6%. Its drafter cost relative to the target is not stated, so the drafting-cost question stays open. The paper also notes that the non-target work (projection and host selection) rose in its first tree variant.", "Its greedy output changed on 55 of 120 prompts for 4B from a change in verification shape alone (the 32-row head changed 20 of 120), and the strict cross-layout check failed. For our acceptance rule, a comparison that changes row count or graph shape should be checked against output drift as well as accuracy."]

## What the repo recorded before verification

Copied from the repo's own documents on 2026-11-30. None of it has been checked against the paper.

- Names used: In-call KV repair (ATOM+ NPU paper)
- As recorded (venue, year): not recorded
- Repo says: 'On a commercial ATOM+ NPU, an in-call KV repair scheme fits canonical cache replay and tree verification in one fixed call. Its authors also measure output changes caused by the compiled query shape.' 'The NPU paper repairs cache order.'
- How the repo got this: no per-paper statement (Nov 30 update header only)

## Cited in

- deliverables/dse_framing_20261027/related_work_index_2026-10-29.md

## Source log

- 2026-11-30: seeded from the repo's own documents; no page was opened.
- 2026-12-01: arXiv returned this title for 2611.35587 (lab/fetch.py); nothing was read.
- 2026-11-30: full text read at https://arxiv.org/html/2611.35587v1; a second reader confirmed 14 of 14 numbers; sections seen: Full text read (HTTP 200, about 39,465 characters, not cut off). Section headings in order: Abstract; 1 Introduction; 2 Background; 3 Direct-Start Linear Baseline; 4 Verification Contracts; 5 Execution Costs (5.1 Target verification latency by query shape; 5.2 Projection and host-side overheads); 6 Confirmation; 7 Numerical Behavior; 8 Related Work; 9 Limitations; 10 Conclusion; Acknowledgments; References. The page contains no instructions aimed at the reader. Quotes are kept to one short phrase.
- 2026-12-11: arXiv returned this title for 2611.35587 (lab/fetch.py); nothing was read.
