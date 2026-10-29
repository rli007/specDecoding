# Counts versus Bytes: Weight-Ingest Limits on Speculative Verification in Quantized Systolic Accelerators

**Draft 3, 2026-10-28. Introduction plus a methods stub (the experimental foundation).**
Supersedes `isca_isscc_introduction_v2.md` and `research_question_and_introduction.md` (Oct 27), which it reuses freely.
Provenance for every number: `diagnosis_2026-10-28.md` (same folder), `research/specmquant_20260929/profile_report.md`,
and the scratchpad fact sheet summarized in the diagnosis. Reviewed by four independent experiment designers, one corroborator
against `deliverables/research_map_20261027/experiment_plan.md`, two critics, three introduction drafters, two judges, an editor,
and two fact-checkers; every correction the fact-checkers listed has been applied.

> **Editorial banner, not for submission.** Every latency in this draft is a Voyager cost-model estimate from a compiler snapshot
> (67a0e907, 2026-09-08) that predates the compiler's RTL calibration (upstream commits da69927 and 34ceff2, 2026-09-16/17).
> They are motivating evidence only; the study re-validates them before any claim (experiment M0). No silicon or GPU timing of
> ours appears here. Sphinx hardware values the design documents do not fix (DRAM bandwidth, port width, bank geometry, the
> tapeout build flags) are treated as ranges and marked [HW]. Bracketed `[RESULT: ...]` items are placeholders for results that
> do not exist yet. Hardware vocabulary: **MU** = the 64x64 systolic matrix unit; **MVU** = the 128-lane matrix-vector unit
> that runs one-row decode; **N** = token rows in one target pass; **beat** = one 32-byte memory response word per cycle.

---

## Abstract (draft)

Quantization and speculative decoding (SD) both attack the memory-bound decode step of large language models, and their
speedups are usually assumed to multiply. On a weight-stationary systolic accelerator they need not. Each weight moves twice:
from DRAM in bytes, and into the array in counts, one decoded row per cycle through a fixed-width port, whatever the storage
precision. Quantization shrinks the first move and leaves the second alone. On Sphinx, a 2 mm^2 7 nm edge accelerator with a
64x64 array, a 128-lane matrix-vector unit, and NF4 weights, one-row decode runs on the matrix-vector unit, whose feed is priced
in beats that shrink with storage width, and multi-row verification on the array, whose fill is priced in decoded rows. If the
one-row feed draws at the DRAM byte rate, the first speculative row moves the bottleneck to the array's ingest port; if it is
bounded by the unit's own 32-byte channel, both paths are port-bound already. Pre-calibration cost-model estimates put the
60-row verification-to-decode ratio at 1.09 for BF16 and 1.99 for NF4 on a 64 GB/s basis, the same shape SpecMQuant measured on
GPUs, where a byte-priced roofline is sufficient to explain it. We ground the two-path model in the chip's HLS source and in an
RTL-calibrated compiler, re-validate the estimates, map the regimes across precision, DRAM bandwidth (32-64 GB/s and beyond),
port width, and array scale, join measured accepted-length distributions to the calibrated cost, and compare matched-resource
remedies at equal weight bytes per cycle under a lossless verification contract. [RESULT: headline regime and remedy findings.]

## 1. Introduction

Autoregressive decoding on an edge accelerator is a weight-streaming problem. Each token depends on the previous one, so at
batch size one every step streams the whole model, about 3.9 GB of NF4 weights and 4.1 GB of total DRAM reads for an 8B model
in our cost model, for one multiply-accumulate per weight, and at a few tens of GB/s the matrix engine idles. Two optimizations
attack this from opposite sides. Quantization shrinks the bytes streamed per token [33]. Speculative decoding [1, 2] drafts
several candidate tokens and verifies them in one target pass, so one weight stream serves many positions; tree drafters widen
the candidate set [3, 4, 5]. Each is reported as a multiplicative speedup in its own literature [8, 33], so a chip shipping both
would appear entitled to their product. Our metric is time per committed token at batch size one under greedy, lossless SD,
whose output is token-identical to sequential decoding. On GPUs the product does not hold: with 4-bit weights the
verification-to-decode time ratio grows with tree size and the combined speedup falls [8]. This paper asks what sets that ratio
on a weight-stationary systolic accelerator, and what a designer can change.

A weight-stationary systolic array moves each weight twice: once from DRAM into the on-chip scratchpad, and once from the
scratchpad into the array. The two moves are priced in different units. The first is priced in bytes, so quantization speeds it
up directly. The second is priced in counts: the array accepts one decoded row of processing elements per cycle through a
fixed-width response port, so a 64x64 tile takes 64 cycles to shift in whether its weights were stored at 16 bits or at 4,
because the storage format is decoded before the array. This fill law is not new. TPU v1 holds one weight tile plus one for
double-buffering to hide the 256 cycles a tile takes to shift into its 256x256 array [6]; the NKI ISA prices Trainium's
`nc_matmul` at max(min(64, N_stationary), N_moving) engine cycles, a count-priced stationary load [7]; and the Voyager
generator behind the chip we study describes one cycle per array row with double-buffered PE weights [9, Sec. 5.5]
[CITE: verify all three against the primary texts]. What has not been examined is what the law does once storage precision
falls below the point at which byte-priced delivery outruns count-priced fill, and what that does to the one decoding
optimization whose premise is that extra token rows ride on an already-paid weight stream.

Sphinx, our anchor, is a 2 mm^2 TSMC 7 nm edge accelerator generated by the Voyager flow [9]: a 64x64 MXINT6 systolic matrix
unit (MU), a 128-lane INT6 matrix-vector unit (MVU), a 2 MB software-managed scratchpad, and NF4-in-INT6 codebook weights with
FP8 microscaling [34]. Its compiler dispatches a one-row pass to the MVU and every pass of two or more rows to the MU. The MVU
consumes weights in beats whose number scales with storage width, so quantization shortens its feed; the MU consumes one
decoded row per cycle whatever the width. If the MVU feed runs at the DRAM byte rate, as the pre-calibration compiler prices
it, the cost of verification is a step, not a slope, and the step is a dispatch. In the MXNF4 build of the HLS source, however,
every unit stream has a 32-byte response port (the generic build sizes the port to the weight datatype width) and the MVU a
single 32-byte weight channel, two beats per 128-lane NF4 pack, so both units ingest at most 64 NF4 weights per cycle; the
tapeout configuration itself is not in the source tree [HW]. Sphinx's DRAM bandwidth is unspecified; we treat it as a 32-64 GB/s
range [HW]. Under the byte-rate pricing of the one-row path, the top of that range would make the first speculative row move
the bottleneck from DRAM to the array's ingest port, while at the bottom the rates match and the row should be nearly free;
under the 32-byte-channel reading both ends are port-bound at N=1 already and the step collapses toward dispatch overhead.
Which unit executes a pass is second to how many weight bytes per cycle reach it. The calibrated rerun and the HLS reading
decide between these readings before anything else in this paper is claimed.

Preliminary Voyager cost-model estimates, from a snapshot predating the compiler's RTL calibration and used here only as
motivation, show the shape this produces. On a 64 GB/s basis for Llama-3.1-8B-Instruct at a 1024-token context, moving from
BF16 to NF4 speeds one-row decode 3.37x (261.0 to 77.4 ms) but 60-row verification only 1.84x (283.8 to 154.4 ms); the
verification-to-decode ratio rises from 1.09 to 1.99. About three quarters of the NF4 increase (60 of 77 ms) is already paid at
seven rows (137.2 ms); the campaign has no two-row point, and an earlier probe that placed the step at N=2 (76.9 to 143.4 ms at
a 512-token context) was recorded in session notes only and is reproduced in the rerun. Rows 7 through 60 add 17 ms, of which
about 12 ms is attention products and softmax over the allocated 2048-slot cache and most of the rest is quantization, layout,
and cache work; FFN and projection costs are flat (91.8 to 92.0 ms and 22.1 to 22.4 ms). DRAM idles for 63.5 of the 154.4 ms.
Controls agree: a chain and a tree of equal size cost the same, quadrupling DRAM bandwidth recovers only 11.5%, and at N=7 an
array with one eighth the processing elements is only 20% slower, consistent with a fill priced in rows (a geometry diagnostic,
not an equal-area comparison). No controlled 32 GB/s run exists yet on this configuration; the bandwidth sweep supplies it. The
same runs model a 128-byte scratchpad bank port, four times the 32-byte port in the HLS source, and the calibrated compiler
prices the array's weight stream in whole 32-byte beats per row, so the BF16 figures are as exposed to the rerun as the NF4
ones. The compiler author's later RTL calibration set the fill to one decoded row per cycle and priced the array's weight stream
in whole 32-byte beats per row (upstream da69927, 34ceff2), consistent with the 32-byte port in the HLS source. Separately,
reading the HLS source against the snapshot shows the snapshot prices the MVU feed at the DRAM byte rate rather than its single
32-byte channel, so the one-row cost may rise and the ratio shrink before any hardware changes
[RESULT: calibrated verify/decode ratios at 32 and 64 GB/s, NF4 and BF16; FIGURE 1].

The same curve has been measured on GPUs for a different reason. For EAGLE-2 [32] trees of 30-60 nodes on an A100 and an RTX
3090, SpecMQuant's verification-to-decode ratio stays near 1.1-1.15 at FP16 and W8A8 but rises from 1.32 to 1.80 and from 1.48
to 2.37 at W4A16, values read from the paper's Figure 2 rather than stated in its text, and the W4A16 speedup falls as the tree
grows [8]. The authors attribute the rise to the computational load of tree-style verification undermining the memory-access
benefit of 4-bit weights and offer no kernel-level mechanism [8, Secs. 3.2-3.3]; a roofline written in bytes and FLOPs already
predicts the GPU shift, since quartering weight bytes at unchanged arithmetic throughput moves the ridge from roughly 156 rows to
39 on an A100. On a systolic accelerator we can name the mechanism: the count-priced fill and the vector-to-array dispatch. Two
platforms, one curve, two causes: whether quantization and speculation compose is a property of the regime the hardware
operates in; a roofline in bytes and FLOPs locates the GPU boundary but not the systolic one, where the count-priced fill sets a
floor that bytes do not move [FIGURE 2]. SpecMQuant never states its batch size; its introduction frames single-batch inference.

Acceptance narrows the question further. Committed tokens per round are concave in tree size: in oracle-replay EAGLE-3 runs on
Llama-3.1-8B-Instruct (six tuning questions, 128 tokens), an 8-node chain yields 2.92 tokens per round, 12 nodes 3.63, 16 nodes
3.96, the selected 24-node tree (depth 5, width 6) 4.30, and 60 nodes 4.78; on a longer 12-question, 256-token evaluation the
24-node tree ties the 60-node default in projected throughput (20.24 versus 19.53 tokens/s, held-out paired bootstrap interval
-3.1% to +9.7%, on the Sept 7 basis). A drafter pass costs about the same whether it proposes one node or ten (7.0 to 7.3 ms at
widths 1 to 10 on that basis), so depth is paid serially while width is nearly free. Rows past the dispatch switch are cheap and
mostly wasted; the practical operating point is a few tens of rows. Sequoia chooses tree size and depth from a measured cost
curve t(N) and SMART expands a tree by marginal benefit against cost [10, 11], but both treat t(N) as an input and cannot say how
it changes with precision or port width. QSpec, QuantSpec, and SpecMQuant answer with precision-level remedies on GPUs
[8, 12, 13]; SPEQ, SPECTRA, and the ISSCC 2026 processors contribute mechanisms at fixed design points [14, 15, 25, 26]; GenZ,
DFModel, and SpecPIM price speculation analytically in bytes and FLOPs [16, 17, 19]; LLMCompass models decode hardware,
including a systolic array through SCALE-Sim, but neither speculation nor sub-FP16 weights [18]; the MLSys 2026 simulator
replays measured vLLM traces rather than an analytic cost [27]; MagicDec and SmartSpec trade batch against speculation length
in serving [20, 21]; PEARL, Speculative Speculative Decoding, and Mirror-SD overlap drafting with verification [22-24];
EAGLE-Pangu and the OpenPangu work port tree verification to Ascend NPUs with static masks and in-range gathers but do not price
verification against tree size or precision [30, 35]. None isolates the count-priced ingest term, maps where it dominates across
precision, bandwidth, and array scale, or compares remedies at matched resources, and we found no accelerator study that
evaluates an M-vector weight-sharing GEMV unit as a verification engine: SPECTRA switches a tile between systolic and
vector-lane execution per kernel but reserves the lanes for M=1 and does not model quantization or fill cost [15], and EVA reuses
a weight tile across batched requests on a systolic core without speculation [36].

This paper does so in three steps. We first ground the two-path cost model in the chip's HLS source and in the Voyager cost
model as RTL-calibrated by its author, and re-run the pre-calibration campaign on it; the step at N=2, the port-bound plateau,
and the 32-64 GB/s regime boundary stand or fall on that rerun [RESULT: rerun outcome]. We then sweep target and drafter weight
precision (NF4, INT8, BF16), DRAM bandwidth, port width, and array scale as ranges, classify each point as DRAM-, ingest-, port-,
draft-sequence-, or acceptance-bound, and join the resulting t(N) to measured per-category accepted-length distributions for
sequential, chain, and EAGLE-3 tree decoding [RESULT: regime map]. Finally we compare three matched-resource remedies at equal
weight bytes per cycle: two-row-per-cycle fill with a doubled port, an MVU that multicasts one weight word to M activation
vectors, and INT8 target weights for the count-bound array. At today's equal 32-byte channels the array at N rows delivers 64N
MAC per cycle and an M-vector MVU 64M, so at M = N the two tie and port bytes per cycle, not unit choice, is the first knob
[RESULT: remedy comparison]. Every remedy runs under a correctness contract the current quantized tree verifier violates: shared
INT6 microscaling groups let a masked sibling change a committed value's scale, and six of six live runs diverged from sequential
greedy. We study batch size one, borrow GPU latency from SpecMQuant unless our own control runs, show Trainium and TPU only as
published peaks, and treat KV precision, context length, and batching as probes that decide whether they earn a figure.

### Contributions

1. **A calibrated two-path characterization of speculative verification on a weight-stationary quantized accelerator.** DRAM
   is priced in bytes and the vector path in width-dependent beats; the array's row fill is priced in decoded rows through a
   fixed-width port, a property TPU v1, Trainium's `nc_matmul`, and Voyager already state and which we do not claim as new. The
   N=1 to N>=2 cost step is the vector-to-array dispatch, and at equal weight-channel bytes per cycle the array at N rows and an
   M-vector MVU deliver the same MAC rate. The model is grounded in the HLS source of a taped-out Voyager-generated chip and in
   Voyager's RTL-calibrated cost model, and every pre-calibration estimate used as motivation is re-run on the calibrated
   compiler [RESULT: rerun outcome and kill-condition verdict].
2. **A regime map over weight precision x DRAM bandwidth x port width x array scale, with measured acceptance folded in.** It
   shows where the quantization and speculation speedups compose and where the count-priced fill stops them, places Sphinx's
   32-64 GB/s range and the SpecMQuant GPU curve on the same axes as a same-shape, different-cause control, and joins
   per-category accepted-length distributions for chain SD and EAGLE-3 trees to the calibrated t(N) to give the best
   (method, tree, precision) per regime [RESULT: regime boundaries and rank map].
3. **Matched-resource remedies to the ingest path, compared at equal weight bytes per cycle**: (a) two-row-per-cycle fill with a
   doubled port, (b) an M-vector weight-multicast MVU that keeps small-N verification on the byte-priced path, (c) INT8 target
   weights on the count-bound array while N=1 decode stays NF4 on the vector path; each reported with the condition under which
   it restores composition and with a cost proxy (port bits and banks, PE row registers, accumulator width, PE count)
   [RESULT: cheapest remedy per regime].
4. **A lossless verification contract for block-quantized trees**: token-local scale groups, i.e. the per-token activation
   scaling standard in W4A8 kernels such as QQQ [8] applied as a correctness requirement for packed trees rather than an accuracy
   choice, and a deterministic parent-first tie-break, motivated by the finding that shared INT6 microscaling groups let a masked
   sibling change a committed value's scale (6 of 6 live runs diverged from sequential greedy). Without it no quantized tree
   result is a deployed speedup.

Open artifacts: compiler probe diffs promoting fill rate and port width to configuration fields, the pinned-versus-calibrated
compiler comparison, per-category acceptance tables, and the offline tree-replay tooling.

### References

1. Y. Leviathan, M. Kalman, Y. Matias. Fast Inference from Transformers via Speculative Decoding. ICML 2023. arXiv:2211.17192.
2. C. Chen, S. Borgeaud, G. Irving, J.-B. Lespiau, L. Sifre, J. Jumper. Accelerating Large Language Model Decoding with Speculative Sampling. arXiv:2302.01318, 2023. [CITE: verify id]
3. T. Cai et al. Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads. ICML 2024. arXiv:2401.10774. [CITE: verify id]
4. Y. Li, F. Wei, C. Zhang, H. Zhang. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. ICML 2024. arXiv:2401.15077. [CITE: verify id]
5. Y. Li, F. Wei, C. Zhang, H. Zhang. EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test. arXiv:2503.01840, 2025.
6. N. P. Jouppi et al. In-Datacenter Performance Analysis of a Tensor Processing Unit. ISCA 2017. arXiv:1704.04760. [CITE: verify the 256-cycle tile shift and double-buffered weight statement in the primary text]
7. AWS Neuron documentation. NeuronCore-v3 (Trainium2) architecture, and NKI ISA `nki.isa.nc_matmul`, estimated cost max(min(64, N_stationary), N_moving) Tensor Engine cycles. https://awsdocs-neuron.readthedocs-hosted.com/en/v2.25.0/general/nki/api/generated/nki.isa.nc_matmul.html (the current "latest" page omits the formula).
8. Y. Zhang et al. Speculative Decoding Meets Quantization: Compatibility Evaluation and Hierarchical Framework Design (SpecMQuant / HierSpec). arXiv:2505.22179, 2025.
9. J. Yu et al. Voyager: An End-to-End Framework for Design-Space Exploration and Generation of DNN Accelerators. arXiv:2509.15205, 2025. [NOTE: Sec. 3.1 describes triple-buffered PE weight registers while Sec. 5.5 describes double-buffering; cite Sec. 5.5 for the cost rule and do not state a buffer depth.]
10. Z. Chen et al. Sequoia: Scalable, Robust, and Hardware-aware Speculative Decoding. NeurIPS 2024. arXiv:2402.12374.
11. L. Wang, P. Zhou. SMART: When is it Actually Worth Expanding a Speculative Tree? arXiv:2604.09731, 2026 (v2 Jun 2026).
12. J. Zhao, W. Lu, S. Wang, L. Kong, C. Wu. QSpec: Speculative Decoding with Complementary Quantization Schemes. EMNLP 2025. arXiv:2410.11305.
13. R. Tiwari et al. QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache. arXiv:2502.10424, 2025.
14. Y. Zhao et al. From Quarter to All: Accelerating Speculative LLM Decoding via Floating-Point Exponent Remapping and Parameter Sharing (SPEQ). arXiv:2510.18525, 2025.
15. G. Tombesi et al. SPECTRA: Adaptive Execution of Speculative Decoding on a Runtime-Reconfigurable Tiled Architecture. ICCAD 2026. arXiv:2609.24847.
16. A. Bambhaniya et al. Demystifying AI Platform Design for Distributed Inference of Next-Generation LLM models (GenZ; earlier title: Demystifying Platform Requirements for Diverse LLM Inference Use Cases). arXiv:2406.01698 v3, 2025.
17. S. Ko et al. DFModel: Design Space Optimization of Large-Scale Systems Exploiting Dataflow Mappings. arXiv:2412.16432, 2024. [CITE: verify id]
18. H. Zhang, A. Ning, R. Prabhakar, D. Wentzlaff. LLMCompass: Enabling Efficient Hardware Design for Large Language Model Inference. ISCA 2024 (arXiv:2312.03134).
19. C. Li et al. SpecPIM: Accelerating Speculative Inference on PIM-Enabled System via Architecture-Dataflow Co-Exploration. ASPLOS 2024. [CITE: DOI]
20. R. Sadhukhan et al. MagicDec: Breaking the Latency-Throughput Tradeoff for Long Context Generation with Speculative Decoding. arXiv:2408.11049, 2024.
21. X. Liu et al. Optimizing Speculative Decoding for Serving Large Language Models Using Goodput (SmartSpec). arXiv:2406.14066, 2024.
22. T. Liu et al. PEARL: Parallel Speculative Decoding with Adaptive Draft Length. ICLR 2025. arXiv:2408.11850. [CITE: verify title]
23. A. Kumar, T. Dao, J. May. Speculative Speculative Decoding. ICLR 2026. arXiv:2603.03251.
24. N. Bhendawade et al. Mirror Speculative Decoding: Breaking the Serial Barrier in LLM Inference. arXiv:2510.13161, 2025 (v2 Dec 2025).
25. A 14.08-to-135.69 Token/s ReRAM-on-Logic Stacked Outlier-Free Large-Language-Model Accelerator with Block-Clustered Weight-Compression and Adaptive Parallel-Speculative-Decoding. ISSCC 2026, paper 31.1 (55 nm, ReRAM-on-logic; arXiv:2605.09375).
26. A 28nm Speculative-Decoding LLM Processor Achieving 105-to-685 us/Token Latency for Billion-Parameter Models. ISSCC 2026, paper 31.8. doi:10.1109/ISSCC49663.2026.11408953 (title only; mechanism not characterized).
27. X. Liu, J. Yu, J. Park, I. Stoica, A. Cheung. Speculative Decoding: Performance or Illusion? MLSys 2026. arXiv:2601.11580.
28. Z. Liu et al. KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache. ICML 2024. arXiv:2402.02750. (related work)
29. A. Parashar et al. Timeloop: A Systematic Approach to DNN Accelerator Evaluation. ISPASS 2019. (related work)
30. OpenPangu NPU speculative decoding. arXiv:2603.03383, 2026.
31. SNAKE. arXiv:2604.04253, 2026. (related work)
32. Y. Li, F. Wei, C. Zhang, H. Zhang. EAGLE-2: Faster Inference of Language Models with Dynamic Draft Trees. EMNLP 2024. arXiv:2406.16858. [CITE: verify id]
33. Weight-quantization reference for LLM decode (E. Frantar et al., GPTQ, ICLR 2023, or J. Lin et al., AWQ, MLSys 2024). [CITE: choose and verify id]
34. Sphinx: a 2 mm^2 TSMC 7 nm edge LLM accelerator (Raina lab presentation, 2026; Voyager-generated). [CITE: internal deck; replace with the published citation]
35. EAGLE-Pangu: tree verification on Ascend NPUs. arXiv:2603.08088, 2026. [CITE: verify title]
36. EVA: vector-quantization LLM decode accelerator with multi-request weight-tile reuse. ISCA 2026. arXiv:2605.24144. [CITE: verify title]

---

## 2. Methods stub: the experimental foundation

The purpose of this section is to fix the experiments that give the project a stable base and expose the bottlenecks we
can act on, before any intervention is modeled. Four independent designs (a program-committee lens, a throughput lens, a
hardware-architect lens, a DSE-methodology lens) converged on the same skeleton; it was then corroborated against the Oct 27
plan (`experiment_plan.md`, X01-X11) and cut down by two critics to what one person can run in about three months of
experiments plus a month of writing. Section 2.6 maps every item to that plan and lists what was cut and why.

### 2.1 Conventions that every number obeys

- **One basis per claim.** Every row carries: compiler commit; calibration state (`uncalibrated` or the calibration-sheet hash);
  every `AcceleratorConfig` field explicitly, including `matrix_vector_unit_width=128` (so Voyager never falls back to 64
  lanes) and `bank_width`; qconfig name; KV scheme; context and cache slots; N; seed; outlier path on or off. The September
  bases differed in five parameters, which is why no 32 GB/s control exists on the Sept 29 configuration; that never recurs.
- **Calibration state on every figure.** Each caption states the fraction of step time that lies in kernels with an RTL
  calibration row, separately for the N=1 (MVU) and N>=2 (MU) paths. The compiler's calibration replaces only the compute term;
  DMA cost and scheduler overlap stay analytic (`codegen/reporting/calibration.py`), and captions say so.
- **Hardware values are ranges.** Sphinx anchors at 32 and 64 GB/s DRAM, port 32 B/cycle (HLS-read, tapeout unconfirmed [HW])
  with 128 B as a comparison row; one-factor-at-a-time neighbors, never a full factorial.
- **Aggregate metrics.** Batch 1 reports ms per committed token as total round time over total committed tokens, never the mean
  of per-round rates. Busy times are shown as an overlap timeline and never summed into a latency. Energy, if reported, is DRAM
  energy per committed token over a cited pJ/bit range in an appendix; the compiler has no compute power model.
- **Greedy only.** Every number that feeds a speedup uses greedy, lossless decoding (device-independent; MPS and GPU runs were
  token-identical). Sampling appears at most as one disclosed row.
- **Acceptance is a distribution.** Full accepted-length histograms, zero-accept rates, stop causes, node utilization, and
  paired-question bootstrap CIs on a prompt split whose hash is committed before the first run; tuning and held-out reported
  separately; primary contrasts pre-specified, everything else labeled exploratory.
- **Oracle versus measured.** Acceptance replayed against a sequential quantized target is labeled oracle replay until the
  exactness contract (M2) passes; it is never called measured acceptance of a packed verifier.
- **Official schedules.** EAGLE-3 charges carry plus D frontier forwards; EAGLE-1 charges four drafter forwards, not five.
- **Controls precede conclusions.** Chain versus tree at equal rows; equal weight bytes per cycle across hardware remedies; the
  pure roofline computed beside every compiled point as the null model; predictions written down and committed before the
  compile that tests them.
- **Hygiene.** The pinned snapshot is copied, never patched; every compiler patch is committed as a diff under `tools/patches/`;
  `run_logs/` is backed up with checksums before any campaign; Modal runs use the personal profile and download to a fresh
  directory; compile yield is budgeted at 70-80%, not 100%.

### 2.2 Week-0 gates (before any compile)

- **G1. RTL-row coverage audit by N.** Read the upstream calibration data (commits e613cbe, da69927, 34ceff2 and the
  Calibration sheet the report workbook now emits) and record which kernels at which N carry a measured row. If no row exists
  for a linear at N=1 on the MVU, every N=1 number carries a band from the 32-byte-channel bound to the DRAM-rate bound from
  day one, and the request to the compiler author leads with that row.
- **G2. Quantizer-equivalence gate.** Prove that the Python fake-quant used for acceptance (`tools/eagle3_quantization.py`,
  `tools/check_eagle3_quantized_mask.py`) matches the compiler's `mxlut4_int6_e5m3` semantics: group axis, block 64, E5M3
  scale, rounding, NF4 codebook. A block-64 MX-style activation group along the reduction axis is already token-local, so the
  6/6 divergence may be a fake-quant artifact; if so, M2 collapses from a week of verifier engineering to a one-day fix and
  every oracle cell becomes a measurement.
- **G3. Basis manifest, prompt split, and pre-registration.** Commit the SPHX-base manifest, the 80-question MT-Bench split
  (tuning/selection/held-out, two turns, 512 tokens), the M5 discriminator prediction (128x128 at N=8 versus N=1: about 1.0 with
  a port scaled to the array, about 2.0 with a fixed 32-byte port), and the M7 expectations, before the first number from the
  calibrated compiler exists. Back up `run_logs/`.
- **G4. Paper decision tree.** Keyed on M0's outcome, (A) the ~2x NF4 ratio stands at 64 GB/s, (B) the N=1 path and every
  drafter pass reprice toward the 32-byte channel and the ratio collapses, (C) the step exists at 64 but not 32 GB/s, and on
  M6 v1's outcome (one winner everywhere versus rank flips): which claim, which figures, and which of M5/M7 survive on each
  branch. Outcome (B) is not a footnote: it reprices the drafter too and changes the chain-versus-EAGLE ranking.
- **Email to the compiler author (one message, three questions in priority order):** (1) which N the existing calibration rows
  cover for the linears, and whether rows exist at N=1 (MVU) and N>=2 (MU); (2) the tapeout build's `OC_PORT_WIDTH`,
  `SUPPORT_MVM`, `DIMENSION`, the number of weight channels per unit, and the scratchpad bank geometry; (3) the DRAM
  configuration and bandwidth the system targets. Is `~/Desktop/voyager` at GitHub main the tapeout lineage?

### 2.3 The experiments

| ID | Tier | Name | What it tells us | Decision it triggers | Cost |
|---|---|---|---|---|---|
| M0 | T0 | Basis freeze and calibrated rerun of the September matrix | Whether the step-shaped verification cost survives RTL-calibrated pricing; how far N=1 and N>=2 move; the 32 versus 64 GB/s contrast on one configuration | Retires every September number; selects branch A/B/C of the decision tree; freezes the basis | 3-5 days realignment, ~60-90 compiles |
| M1 | T0 | Validation ladder and parameter-free ingest law | Which constants are silicon facts, RTL-measured, or assumptions; calibration coverage per N; whether a zero-parameter per-tile law reproduces the compiler | The wording "calibrated" versus "estimate" on every figure; the error bars; whether an RTL microbenchmark is requested | 1-2 days, $0 |
| M3 | T0 | Complete-round attribution and "Table 1 first" | Where a round spends time per phase and resource for AR, chain SD, EAGLE-3 at both anchors; the draft-phase cost law (depth versus width); the H term the Sept rounds excluded | The bottleneck narrative before any intervention; the depth/width operating point for GPU spend; the first mentor checkpoint | ~80-100 compiles, 1-2 days traces |
| M4 | T1 | Acceptance foundation at reviewer scale (GPU, BF16 arm from week 1) | Accepted-length distributions, stop causes, node utilization per method x size x drafter precision x category with CIs; whether target quantization moves acceptance | The numerator of every tokens/s; which (method, size) rows M5/M7 compile; default drafter precision | 40-80 A10G-hours (~$50-100) |
| M2 | T0 gate, timeboxed | Exact quantized verification contract | Whether token-local suffix scales make packed chain/tree verification token-identical to sequential greedy, and at what cost | Whether "lossless on Sphinx" may be claimed; whether M4's quantized arm is measured or oracle | 1 week, CPU/MPS, <$10 |
| M12-lite | T1 | Quality of every fixed numerical target | Perplexity plus the canonical MT-Bench judge for BF16, NF4 shared-group, and per-token NF4 if M2 changes the reference | Whether the target every speedup is reported against is defensible | 1-2 days, $10-40 |
| M5 | T1 | Ingest-law regime grid with the array-doubling discriminator | Where verification rows are free; which per-tile term binds (DRAM, port, fill); N* versus bytes/param and bandwidth; the discriminator verdict | The paper's regime vocabulary; which cells get acceptance joins; which single remedy M7 compares first | ~250-300 compiles overnight, 1-2 days plumbing |
| M6 v1 | T1 | Common-basis rank join | The winner per (anchor, port, precision, category) in ms per committed token; whether any winner flips | Characterization versus characterization plus DSE; the second mentor checkpoint | 1-2 days scripting |
| M7 | T2 | Matched-resource remedies to the ingest path | Which of fill+port, M-vector multicast MVU, INT8-on-MU, iso-port 32x32 restores composition at equal weight bytes per cycle, with cost proxies | The single architectural recommendation; whether to request Catapult area for one unit | ~150-200 compiles, 2-4 days patches |
| M8 | T2 probe | Context x KV precision | When KV traffic rivals the weight stream; live versus allocated extent; the V re-quantization cost | Whether context is a figure or a sentence | 12-15 compiles inside M5's batch |
| M9 | T2 probe | Batch x speculation fungibility | Whether B request rows and N speculative rows cost the same on the row-limited verify path; B*; whether a B>1 export works at all | Whether batching is a figure or a scoping sentence | half-day feasibility, 6-10 compiles |
| M11 | T3 | Self-measured GPU small-N control | Whether a real GPU shows a smooth precision-dependent roll-off versus the systolic step | Whether the GPU panel is measured or borrowed | $15-30 Modal, 3-5 days |
| M12 | T3 | Target precision by role and layer group | Whether INT8 on the count-bound array buys quality or acceptance for free | Whether precision-by-unit becomes a contribution | $20-40, only if three gates pass |
| M6 v2 | stretch | Held-out regret of an analytic surrogate versus the roofline null and a Sequoia-style selector | Whether a small calibrated model chooses well off-grid | An appendix, not a headline | 2-3 days, ~30-40 compiles |

**M0. Basis freeze and calibrated rerun.** Canary gate: six compiles on the pinned snapshot (NF4 N=1 and N=24, BF16 N=1 and
N=24, one EAGLE-3 frontier, the 1B draft at N=1) must reproduce 77.43, 137.24, and 154.39 ms before any compiler switch. Then
on a worktree of upstream main (db08440), realign `research/specmquant_20260929/run_profile.py` and `tools/voyager_common.py`
to the new flags (`--num_hidden_layers`, `--matrix_vector_unit_width`, explicit `num_banks`/`bank_width`, `--calib_in` when
the sheet arrives). Variables: N in {1, 2, 4, 7, 8, 16, 24, 32, 60, 64, 96, 128}; target precision {BF16, NF4-in-INT6}; DRAM
{32, 64} GB/s on the same configuration; port {32 B (HLS), 128 B (Sept 29 reading)}; the drafter passes (Llama-3.2-1B N=1,
EAGLE-3 carry {1, 4, 8} and frontier {1, 4, 10}). Controls kept: canary; layers {1, 2} at N {1, 24}; cache-slot extent;
`dram_kv_bytes` sanity against C x 128 KiB/token; determinism; outlier path on/off (on real weights, since SpMM cost is
data-dependent). The per-pass fixed overhead (~3 ms, attribution pending since July) is attributed here from the perfetto trace
so M1's law can include it. Kill condition: if N=1 rises toward the 32-byte-channel floor (~125-130 ms for ~3.9 GB at 32 B/cycle)
while N>=2 stays near 137 ms, the 1.99 ratio was a pricing artifact, every drafter pass reprices with it, and the claim becomes
"the whole weight path, not DRAM, sets composition" (branch B).

**M1. Validation ladder.** A constants table with one of three statuses per constant: silicon fact (HLS line), RTL-measured
(commit or calibration row), model assumption (config field). The calibration-coverage metric per N. A per-tile law with zero
fitted parameters, t(N) = max(DRAM cycles, fill rows, port beats, N compute cycles) plus the attributed fixed overhead, scored
against the compiler per kernel and per N; residuals within ~5% on both linears let the paper say "calibrated", above ~20-25% on
the MVU linear forces the N=1 band. The pre-registered discriminator prediction is checked by M5. The Catapult/VCS rung (a
cycle-accurate microbenchmark of one 4096x4096 NF4 linear at N=1 and N=8, and area for whatever unit M7 names) is requested
from the mentor only after M7, because it needs the group's licensed flow.

**M3. Complete-round attribution.** AR, chain SD (Llama-3.2-1B, k in {4, 8, 16} plus the adaptive row), EAGLE-3 (24/5/6 and
60/5/10) at both anchors: ms per phase (target verification, sequential drafter calls, feature carry, KV gather and compaction,
per-pass V re-quantization, top-k and tree build, control); a DRAM / MU / MVU / vector / scratchpad-bus overlap timeline from the
perfetto trace; the draft-phase cost law (ms per pass versus width {1, 4, 10}, carry width {1, 4, 8}, drafter precision {NF4,
BF16}, INT8 conditional on an INT8 compile); the H term from op and byte counts in the component CSVs (prefill excluded;
top-k/argmax/posterior placed on a named unit with cycles; one host-round-trip row tied to the Chipyard command path; both KV
compaction DMA models). Deliverable by end of week 3: a calibrated tokens/s table for AR, chain SD at its best fixed k, and
EAGLE-3 N=24 at both anchors with the H term and official forward counts. This is the number the mentor and the abstract will
quote, and no 300-compile grid is funded before it exists.

**M4. Acceptance foundation.** On the frozen split: EAGLE-3 (`yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`) at N in {8, 16, 24, 32, 60}
with D/K from the saved topology screen, depth {3, 5, 7} at N=24, an EAGLE-3 chain at equal N as the shape control; chain SD
with Llama-3.2-1B at k in {4, 8, 16} plus the adaptive controller (Llama-160M cut: 32k vocabulary against a 128,256-vocabulary
target); drafter weight precision {NF4, BF16} live with INT8 conditional on an INT8 cost row; the BF16 target first, the
quantized target as oracle replay until M2 passes. Per round: accepted drafts, tokens per step, first-mismatch depth, stop cause,
nodes proposed versus used, selected node IDs and parent/rank path. Controls: identical committed token stream across tree
sizes on the BF16 target (verified on 1,820 tokens in October); the official BF16 EAGLE-3 run (5.1289 tokens/step at N=60)
reproduced within CI; turn-2 conditioning stated (each quantized target produces its own turn-1 text). Primary contrasts: 24
versus 60; NF4 versus BF16 target; BF16 versus NF4 drafter.

**M2. Exactness contract, timeboxed to one week after G2.** The counterexample as a unit test, one candidate fix (token-local
scale groups for the speculative suffix with an immutable committed cache), token identity against the sequential quantized
stream on >= 20 prompts x 256 tokens then 40 x 512, first-divergence position and cause class, deterministic parent-first
tie-break, and the compiled cost of isolation at N {1, 24, 60}. Fallback written now: if not exact within the week, every
quantized acceptance cell ships as oracle replay with the 6/6 disclosure, the defect is reported as a finding, and the
quantized arm of M4 is not blocked.

**M5. Ingest-law regime grid.** On the M0 basis with fill fixed at one decoded row per cycle (an HLS fact, so the law is not
confounded with a datapath change): DRAM {16, 32, 48, 64, 128, 256} GB/s; port {32, 64, 128} B/cycle (the MU bank-width knob;
confirm the MVU channel follows it or add a one-line knob and commit the diff); target precision {BF16, NF4, INT8 if `mxint8_pot`
compiles; NVFP4 placed on the map as a labeled bytes-per-param point with zero compiles; 2-bit only if a qconfig exists}; N {1,
2, 4, 8, 16, 24, 32, 48, 64, 96, 128}. One factor at a time around the two anchors. The array axis {32x32, 64x64, 128x128} runs
once here in two port readings (scaled with the array per the HLS rule, port = OC x 4 bits and MVU = 2 x OC; and fixed at 32 B)
with MVU lanes and local buffers scaled, after a half-day padding audit (the 256-lane "slowdown" was a padding artifact). The
pure roofline is computed beside every point; the binding per-tile term is read from the schedule, not inferred; chain versus
tree once per precision at N {24, 60}. The M8 and M9 probes run inside this overnight batch. Outputs: V(N)/V(1), marginal ms per
row below and above the knee, N* by two definitions, MU utilization, DRAM idle fraction, the discriminator verdict.

**M6 v1. Common-basis rank join.** M5 costs x M4 distributions x M3's H term, one basis per cell, aggregate metric, CIs and
calibration bands propagated into the map, ties within CI hatched, speedup over AR at the same precision and over BF16 AR, a
roofline-only column beside the calibrated one. A dry run on the anchors alone by end of week 2 (the join script), the full map
after M5. If EAGLE-3 near N=24 wins every cell, the paper is a characterization with one recommended point and a hardware ask;
if two of {method, size, precision} flip across anchors or categories, the DSE claim is live.

**M7. Matched-resource remedies.** Only in the cells M5 shows are ingest-bound. (a) fill {1, 2} x port {32, 64}: retest of the
Sept 23 "both knobs or nothing" finding with the knobs promoted to config fields and committed; (b) multicast M {1, 2, 4, 8} at
port {32, 64}, modeled as a dispatch law in which N <= M rows run on the MVU at 64 x M MAC/cycle with activation beats x M on
the input channel and accumulator width M x 128, labeled "modeled datapath, not Sphinx" (`VectorMacUnit.h` has no multi-vector
input); (c) INT8 target weights on the MU only if `mxint8_pot` compiles; (d) a 32x32 array at the same port as one row. Every
comparison at equal weight bytes per cycle and, where M >= 4, at equal total bytes per cycle; each remedy carries a cost proxy
(SRAM port bits and bank count, PE row-shift and FIFO registers, accumulator width, PE count), cited and labeled, so the "most
cheaply" clause of the question can be answered. Expectation to pre-register: (a) and (b) tie at equal port; (b) wins only with a
widened MVU channel, and its remaining case is the absence of fill latency, tile padding, and the N=2 cliff.

**M8 probe.** Context {1k, 4k, 16k} x N {1, 24, 60} x KV {BF16, KIVI-2} with cache slots = live extent + N + margin, the fixed
2048-slot artifact row beside it at 1k and 4k, V re-quantization isolated. Prior: KV rivals the ~3.9 GB weight stream only near
~32k tokens at BF16 KV (128 KiB/token for the 8B GQA target). A context panel requires a long-prefix acceptance arm first.

**M9 probe.** Half-day export feasibility for a [B x N, 4096] one-layer block-diagonal verify (no B>1 export has ever run;
`cache_config batch_size 1`), then equal-row pairs (B=4,N=1 versus B=1,N=4; B=8,N=8 versus B=1,N=64; B=2,N=24 versus B=1,N=48)
at NF4 and DRAM {32, 64}. If the export fails, record it and scope the paper to batch 1 with the analytic row-count argument.

**M11, M12, M6 v2, Catapult rung.** Off the critical path. M11 is the only measured latency the paper could carry and is run in
any free week; otherwise SpecMQuant's panel is cited with "measured elsewhere, modeled here". M12's full layer-group study runs
only if INT8 compiles, M5 shows a byte-priced path where lower precision pays, and M4 shows acceptance headroom.

### 2.4 Schedule (one person, serial; compile yield budgeted at 70-80%)

| Weeks | Work | Checkpoint |
|---|---|---|
| 0 | Gates G1-G4; email; back up `run_logs/`; realign scripts to the updated compiler (3-5 days: every prior compiler refresh cost a session) | Decision tree committed |
| 1-2 | M0 canary, calibrated rerun at both anchors and both port readings; M4 BF16 arm smoke then launched on Modal; M9 export feasibility (half day); M6 v1 join-script dry run on the anchors | Branch A/B/C known |
| 3 | M3 attribution and Table 1; M1 constants table and law scored against M0 | Mentor checkpoint 1: calibrated tokens/s at both anchors |
| 4-5 | M5 grid overnight with the M8/M9 probes; M6 v1 full map | Mentor checkpoint 2: characterization versus DSE |
| 6 | M2 timeboxed; M12-lite quality of each fixed target | Lossless claim allowed or oracle disclosed |
| 7-9 | M7 remedies in the ingest-bound cells; M4 quantized arm (measured or oracle); INT8 rows if the tiler compiles them | Single hardware recommendation per anchor |
| 10-11 | M6 final; M11 if a week frees; figure freeze (MF1-MF6 mandatory) | Experiments frozen at week 12-13 at the latest |
| 14-17 | Writing (four weeks) | Venue: ISLPED 2027 (~mid-March) for the short characterization, MICRO 2027 (~April) or HPCA 2028 (~late July 2027) for the full paper; the mentor decides |

Total modeled cost: roughly 500-650 compiles (15-25 unattended laptop hours plus failure handling), $100-200 of Modal GPU time
plus $10-30 of judge API, zero RTL time unless the mentor grants it.

### 2.5 Figures the foundation produces

- **MF1 Validation ladder.** Per-kernel compiler cycles: pinned versus calibrated versus RTL rows where they exist; the analytic
  law overlaid; calibration coverage per N.
- **MF2 Verification cost law.** V(N)/V(1) versus N for BF16, INT8, NF4 at both anchors with per-resource busy stacks and the
  binding per-tile term marked.
- **MF3 Regime map.** N* over bytes-per-param x DRAM bandwidth x port, with Sphinx's range, the A100 and RTX 3090 from
  SpecMQuant, and Trainium2 / TPU v5e / v6e published peaks as points (no simulation of them).
- **MF4 Where the round goes.** Phase bars and the resource-overlap timeline for AR, chain SD, EAGLE-3 at both anchors;
  break-even committed tokens; the H term.
- **MF5 Acceptance.** Accepted-length survival per depth and stop-cause breakdown per method x size x category x drafter
  precision with CIs; measured versus oracle cells marked.
- **MF6 Rank map and remedies.** Best (method, size, precision) per (DRAM x precision) cell with flips marked and ties hatched;
  matched-resource remedy bars at equal weight bytes per cycle with cost proxies.
- **MF7 / MF8 (probes).** Context x KV precision; batch x speculation. Promoted to figures only if the probes say so.
- **MF9 (optional).** Measured GPU verify/decode ratio versus N beside the systolic model.

### 2.6 Corroboration with the Oct 27 plan and with my own first list

| This draft | My first list (before the designers) | Oct 27 plan | Relation |
|---|---|---|---|
| M0 | E1 calibrated baseline | X01 | Same intent; adds the calibrated compiler, the 32 B port reading, both anchors on one configuration, the canary gate, the kill condition |
| M1 | (new) | X01 Day-1 reconciliation; X02 timing-validity clause | Turns the reading campaign into a three-status table, a coverage metric, and a zero-parameter law |
| M3 | E2 attribution | X05 (phase level); "charge the complete critical path" | Adds the H term, the draft-phase cost law, Table 1 by week 3 |
| M4 | E4 acceptance | X03; X04 draft-precision row | Raises the sample from 12 prompts to 80 x 2 turns with a committed split and CIs; adds node IDs and target-precision acceptance |
| M2 | E6 exactness | X02 | Timeboxed with the oracle fallback; stochastic-sampling validation cut (greedy only) |
| M12-lite | E11 target quality | X04 target-sensitivity row | Promoted to T1 as the quality of every fixed target; the 32-layer grid deferred |
| M5 | E3 ingest regime | X05, X09 single-resource perturbations | Adds the port axis the plan lacked; array axis in two port readings; the discriminator; absorbs the plan's three-point table |
| M6 | E5 join | X10 | v1 decides the paper's shape; v2 (regret versus the roofline null) demoted to an appendix because scoring Voyager against Voyager is self-referential |
| M7 | E9 hardware perturbation | X06, X09 | Four remedies at equal weight bytes per cycle with cost proxies; the plan's "eight MVU lanes with HLS counters" folded in as a modeled cost law |
| M8 | E7 KV x context | X07 | Reduced to a probe with the live-versus-allocated extent control |
| M9 | E8 batch | X08 | Reduced to a fungibility probe; continuous batching, arrival traces, and p95 cut (no scheduler model) |
| M11 | E10 GPU control | the plan's motivation step | New; no GPU latency was ever measured in the repo |
| cut | | X09 medium/large multi-array proxies | Independent units need a scheduler and interconnect model the compiler lacks; Trainium/TPU are motivation only (decided 2026-10-28) |
| cut | | X11 fresh final test | Deferred until M6 v1 decides the paper's shape; no intervention is promised before characterization |
| cut | | NVFP4 as a validated format | Modeled numerics only (the compiler's `nvfp4` qconfig); Sphinx executes NF4-in-INT6 block-64 E5M3 |
| cut | | TTFT axis; DRAM capacity axis; stochastic sampling | Prefill bounded once in M3; capacity is a manifest constraint; greedy only |

### 2.7 What we will not run, and why

Trainium, TPU, or any commercial-accelerator simulation (motivation only; an uncalibrated model of someone else's chip is what
a reviewer rejects). NVFP4 as an executed configuration (no proposed point runs it natively). Spare-row fillers of any kind
(retrieval rows, reserved paths, deeper trees, Jacobi, forecasting heads, DFlash/DPara training: 26 trained configurations
screened negative in October; PEARL, SSD, Mirror-SD, PARD, Graft own the territory). A BF16 drafter against a quantized target
as a headline arm (lost every pair in September; one control row only). Precision-history or accepted-K/V refinement for
drafts and scale-state sharing across siblings (0.81-1.04x and 1.6%). Lone array doubling or lone bandwidth scaling outside the
regime grid (0-11% effects already in hand, confounded by the ingest law). MVU lane sweeps before the padding fix. A full
factorial over the ranges (millions of compiles; the law identifies three interacting groups: precision x bandwidth x port,
batch x rows x KV, KV precision x context).

### 2.8 Open questions only the hardware authors can answer

1. Which N the existing RTL calibration rows cover for the linears; is there a row at N=1 (MVU) and at N>=2 (MU)?
2. The tapeout build: `OC_PORT_WIDTH`, `SUPPORT_MVM`, `DIMENSION`, weight channels per unit, scratchpad bank count and width.
3. The DRAM configuration and bandwidth the system targets (32 or 64 GB/s, or neither).
4. Whether the GitHub main of the hardware generator is the tapeout lineage, and whether the Chipyard configuration can be read.
5. Whether the group can run one Catapult/VCS microbenchmark and an area synthesis for the unit M7 names.
