Your FP16-to-W8A8 roofline argument is correct under uniform scaling. The missing condition is that *every material part of a speculative round*, including drafting and control, must scale by the same factor. A bound label alone does not determine relative speedup.

For a weight-dominated matrix multiplication with P weights and m token rows,

\[
T(m)\simeq\max\left(\frac{bP}{B},\frac{2mP}{C}\right),\qquad
m_*\simeq\frac{bC}{2B}.
\]

Here b is bytes/weight, B is memory bandwidth and C is arithmetic throughput in operations/second. W8A8 halves b and ideally doubles C; it does **not** double the number of operations required by the model. Both terms halve, and m* is unchanged. Equivalently, arithmetic intensity and the hardware ridge point both double. This is a useful null hypothesis, not an argument to discard.

The same argument predicts a different outcome for W4A16: reducing weight bytes fourfold without a corresponding arithmetic-throughput increase moves the crossover to one quarter of its original token count. W4A8 on an INT8 datapath ideally moves it to one half, because compression improves by fourfold while arithmetic throughput improves by only twofold. Unpacking, scales and conversion add further costs. As an illustrative calculation, C=312 TOPS and B=2 TB/s give crossover counts 156, 156, 39 and 78 for FP16, W8A8, W4A16 and W4A8 respectively. These are dense-weight roofline examples, not measured model crossover points. The FP16/INT8 peak ratio is consistent with the [NVIDIA A100 specifications](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf).

Define T1 as ordinary target decoding time, D as all draft forwards in a round, V as verification time, H as the remaining round overhead, and tau as committed output tokens per round, including any correction/bonus token:

\[
S=\frac{\tau T_1}{D+V+H}.
\]

If only T1 and V halve, then S changes from tau*T1/(D+V+H) to tau*T1/(2D+V+2H). The target can remain memory-bound at both precisions while SD's relative gain falls. For example, T1=10 ms, V=12 ms, D+H=8 ms and tau=4 produce 2.0x speedup. Halving target times alone gives 1.43x. Halving the complete round gives 2.0x again. This example is synthetic.

More generally, if the target speeds up by r, the non-target fraction of the original round is f, verification scales like target AR and tau is unchanged, then S_new/S_old=1/[1+(r-1)f]. This gives an experimentally identifiable explanation: profile f and predict the loss of SD gain before changing the target precision.

The relevant paper observations are these. Figure 1 reports A100 8B relative SD gains of about 2.3x for FP16 and 2.0x for W8A8, with W8A8 AR about 1.4x faster. The drafter remains FP16. Figure 2 gives verification/AR below 1.2 for FP16 and W8A8 at 60 nodes, versus approximately 1.8 for W4A16, with little acceptance loss. HierSpec transfers broad-tree verification to a smaller intermediate model, leaving a short chain for the large target. Its EAGLE-2 comparison improves by 1.31x; the appendix's best EAGLE-3 comparison is only 100.12/97.65, approximately 1.025x, on Llama-3.3-70B. Draft prefill is excluded from decoding timing. [Paper, revision 2](https://arxiv.org/html/2505.22179v2).

Using the rounded 2.3, 2.0 and 1.4 values above, the simple unchanged-overhead explanation would require f about 37.5%. That is a consistency check, **not a measured attribution**. Operator timing is needed to determine how much comes from drafting, quantization overhead or kernel efficiency. The published ratios do not establish a W8A8 target compute-bound transition.

Real implementations break uniform scaling in several ways. Weight precision does not specify KV-cache, softmax, normalization, output-head or accumulator precision. Actual GEMV/small-GEMM utilization depends on token count, packing and dispatch; peak INT8 TOPS does not guarantee twice achieved throughput. Quantization introduces scale estimation, layout conversion and possibly separate kernels. CPU launch, top-k, acceptance, path gathering and cache rollback do not automatically accelerate. Finally, quantization can change the draft/target probability overlap and therefore tau. These are distinct hypotheses that should be separated by interventions, rather than grouped under a single memory/compute label.

There is also a distinction between *the number of verified positions* and *tree topology*. At equal position count, dense linear projections do the same matrix work for a chain and a tree. Tree masks can affect the attention implementation, sparsity and cache operations. Therefore a comparison of a 60-position tree with a seven-position chain cannot by itself establish a tree-specific kernel penalty. The matched Voyager experiment includes both a chain and a tree at 60 positions.

For our paper, the most useful next experiments are the following.

| Experiment | Controlled intervention | Decisive evidence |
|---|---|---|
| W8A8 scaling decomposition on A100 | Cross target FP16/W8A8 with draft FP16/W8A8; freeze prompt, candidate tokens, cache length and tree before timing; measure live acceptance separately | Whether target-only scaling explains the SD-gain change, and whether quantizing the draft restores it |
| Dispatch and tile boundary sweep | Verify N=1,2,4,7,8,16,24,32,48,60,64,65; fixed context and precision; compare dense chain/tree at equal N | Discontinuities due to padding, dispatch, precision packing or SRAM spills, instead of a smooth ideal roofline |
| Quantization legality | Compare sequential target distributions with packed chain/tree distributions, including masked outliers and rejected siblings | Demonstrate that scheduling does not change the quantized target being sampled |
| Lifetime-aware draft precision | Change precision only when producing persistent K/V or recurrent features; later return all policies to identical arithmetic | Whether precision history predicts future accepted tokens beyond current-step confidence, after paying state-retention/repair cost |
| End-to-end hierarchy crossover | Retune direct EAGLE-3, standard SD and a hierarchy on the same target; include draft prefill, short outputs and context growth | Where an extra model pays for itself, particularly for an 8B target |

For the GPU decomposition, use CUDA events for coarse phase timings and Nsight Systems for the CPU/GPU timeline. Use Nsight Compute selectively for representative QKV, FFN, output-head and attention kernels; collect kernel duration, DRAM bytes/throughput, tensor-core activity, occupancy and launch geometry. Profiling can perturb latency, so report unprofiled warmed timings separately. Test batch 1 first, then serving batches and longer contexts. Save actual cache dtype, the quantization kernel/backend version and whether CUDA graphs/fused attention are enabled. A matched precision label is insufficient if it silently changes the attention implementation.

Do not call a sum of memory-service time and compute-service time latency when those services overlap. Keep three separate outputs: wall-clock phase latency, operator/resource service demand, and traffic. The Voyager analysis checks that kernel spans partition each schedule and accounts for its folded loop iterations before extrapolating layers.

The control/acceptance objective should be committed tokens per total round time. Adding work is beneficial when

\[
\frac{\Delta E[\text{committed tokens}]}{\Delta E[\text{round time}]}
>\frac{E[\text{committed tokens}]}{E[\text{round time}]}.
\]

This matters when extra rows fit an already paid matrix tile: their verification cost can be low, but their drafting and state-management costs are still real. Conversely, an extra row that spills a tile or cache group can be disproportionately expensive. Measure ratios of aggregate time and aggregate committed tokens; averaging per-round tokens/second biases the result.

The candidate research contribution should be narrower than generic adaptive speculation or mixed precision. [QSpec](https://arxiv.org/abs/2410.11305) already combines different draft/verification quantization with shared state. [QuantSpec](https://arxiv.org/abs/2502.10424) already addresses hierarchical quantized KV storage. [SPEQ](https://arxiv.org/abs/2510.18525) co-designs bit sharing and hardware; [SPECTRA](https://arxiv.org/abs/2609.24847) switches between matrix/vector execution and adapts tile use. [Acceptance-aware training](https://arxiv.org/abs/2609.24150) already targets acceptance length directly. [FR-Spec](https://arxiv.org/abs/2502.14856) reduces the draft vocabulary projection, and [DynaSpec](https://arxiv.org/abs/2510.13847) investigates dynamic vocabulary selection. Merely adding these established mechanisms together is not a sufficient novelty claim.

A stronger candidate is a compiler/runtime that chooses **numerically legal quantization groups, verification tiles and persistent-state precision together**, using measured future committed-token benefit and actual hardware cost. Compare against fixed quantization, fixed and adaptively sized trees, SPECTRA-style execution flexibility, and always-higher-precision draft K/V. This remains a research hypothesis: neither a literature search nor a cost profile proves novelty or a speedup.

The project already records a warning relevant to that hypothesis: its earlier quantized EAGLE-3 tree test failed sequential agreement, with a separate masked-sibling scale counterexample. See the [existing EAGLE-3 report](/Users/rli7/Desktop/specDecoding/docs/eagle3_search_results_2026-09-07.md). Attention masking cannot remove a sibling's influence if that sibling has already changed a quantization scale shared by visible values. Any fast tree schedule must preserve the selected quantized target's causal semantics. Token-local scales may fix isolation but also change the numerical target, so they need their own AR baseline.

The earlier [precision-history study](/Users/rli7/Desktop/specDecoding/docs/sd_quant_hardware_novelty_followup_2026-09-23.md) also reports that simple state refinement did not beat the strong comparison envelope. Treat lifetime-aware precision as a falsifiable next direction, not as an established performance win. Start with always-higher-precision K/V and small, reproducible paired interventions before adding a controller.
