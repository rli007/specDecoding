**Batch-size-one efficiency analysis — October 4, 2026**

The objective is lower latency per committed token for one request. Independent-request batching is outside this recommendation. The strongest direction is a cheaper, better-aligned proposer combined with a verifier whose attention, cache, and tile costs are explicitly optimized. Enlarging the existing EAGLE-3 tree alone is unlikely to produce a substantial improvement.

This analysis reads [roofline_progress_summary.md](roofline_progress_summary.md), the [source-level briefing](briefing.md), the [matched campaign](../../../research/specmquant_20260929/profile_report.md), its [components](../../../research/specmquant_20260929/components.csv) and [round costs](../../../research/specmquant_20260929/rounds.json), and the [September 7 acceptance study](../../../docs/eagle3_search_results_2026-09-07.md). All local timings are compiler estimates. No new compiler, GPU, or silicon experiment was run for this analysis. Numerical what-ifs below are arithmetic, not achieved speedups. Paper results support mechanisms; their speedups do not transfer automatically to Sphinx.

**The main deficit is the cost of producing useful output from a weight pass.** Ordinary NF4 decode costs 77.43 ms/token. Moving to multiple verification positions switches execution to an array with a precision-independent weight-ingestion limit. Seven positions cost 137.24 ms; 24 cost 142.66 ms; 60 cost 154.39 ms. The expensive step is entering the multirow path. Subsequent rows are relatively cheap, but their drafting, attention, cache, and rejection costs remain real.

For the matched 64 GB/s EAGLE-3 scenario, the 193.92 ms neural round divides as follows. These categories are disjoint elapsed-time attributions, not sums of overlapping resource-busy counters.

| Work | Time | Share of neural round | Implication |
|---|---:|---:|---|
| Target weight projections, including head | 122.81 ms | 63.3% | Largest target for reducing verification cost; FFN alone is 91.97 ms |
| Target attention products and softmax | 22.83 ms | 11.8% | Important compiler opportunity; grows with tree size and context |
| Other target work | 8.75 ms | 4.5% | Includes 3.13 ms full-V-cache re-quantization |
| EAGLE draft and accepted-feature carry | 39.53 ms | 20.4% | Sequential draft passes are a meaningful but bounded opportunity |

Standard SD has an even larger drafting problem: six one-token Llama-3.2-1B forwards cost 93.96 ms, followed by 137.24 ms verification. Its neural round is 231.20 ms, excluding draft catch-up and other controller/state overheads. A parallel proposer is especially attractive against this baseline, but must also beat the stronger EAGLE baseline.

**There are three different forms of spare capacity.** At N=7, dominant projections use roughly 7/66 of the matrix service for useful arithmetic. At N=24 it is roughly 24/66. At N=60 it is already roughly 60/66, or 91%. Thus the large-tree case has little unused arithmetic capacity in its dominant projections. It spends much of its arithmetic on branches that will not become output. The old acceptance curve, approximately 4.8 committed tokens from 60 positions, is a warning about candidate usefulness; 4.8/60 is not a hardware utilization measurement.

DRAM is a separate opportunity. At N=60, target DRAM service is 90.87 ms inside a 154.39 ms pass, leaving 63.52 ms without modeled DRAM activity. Those intervals are potentially useful for prefetch or concurrent work, but are fragmented and constrained by dependencies, banks, scratchpad space, and resource reservations. They are not automatically 63.52 ms of hideable drafting. Similarly, a fused kernel reserving the MVU does not prove the physical MVU performs arithmetic throughout that reservation.

Storage capacity is different again. The general scratchpad is only 2 MiB. An 8B model's 4-bit payload is on the order of 4 GB, so keeping the entire target resident is impossible here. For the logical Llama cache dimensions, 32 layers × 8 KV heads × 128 channels × 2,048 positions gives 256 MiB with BF16 K and V, or approximately 176 MiB with 6-bit K and BF16 V, before scales, residual storage, and padding. These are calculated representation sizes, not measured memory allocations. Cache compression creates capacity and reduces traffic, but cannot make the whole model or cache fit in the scratchpad. The detailed compiler audit finds packed INT6 K and BF16 V; that audit is more specific than the campaign's initial general description of BF16 persistent KV.

**The correct objective is committed tokens divided by complete time.** Let T1 be sequential target latency, V verification time, D drafting time, H all remaining overhead, and tau the mean committed tokens including any correction/bonus token:

\[
L=(V+D+H)/\tau,\qquad S=\tau T_1/(V+D+H).
\]

For the current neural-only EAGLE scenario, break-even is tau > 193.92/77.43 = 2.505. Standard SD requires tau > 2.986. Real thresholds are higher once omitted costs are included. A change wins when tau_new/tau_old > R_new/R_old, where R is complete round time. For a proposed additional action, the equivalent condition is delta_tau > (tau/R) × delta_R. Optimize the ratio of aggregate committed tokens to aggregate time, not an average of per-round rates.

Do not merge the September 7 acceptance curve and September 29 costs into a measured throughput result. The former used 32 GB/s, 64 vector lanes and 1.75 MiB scratchpad; the latter uses 64 GB/s, 128 lanes and 2 MiB. The earlier oracle-replay acceptance remains informative, but actual quantized tree execution failed sequential agreement. Its 24-node versus 60-node held-out gain was only 2.3%, with an interval crossing zero. It is a candidate configuration, not a established optimum for the current basis.

**Faster tile fill has a narrower benefit than the summary's headline might suggest.** For the dominant NF4 projections, the simplified per-tile cost at 64 GB/s is max(33 DRAM cycles, 66 fill cycles, N arithmetic cycles). Loading two weight rows per cycle changes that to approximately max(33, 34, N), assuming the two-cycle overhead stays and bank capacity supports the change.

| Verification rows | Current limiting tile term | Two-row-fill term | Consequence |
|---|---:|---:|---|
| 7 or 24 | 66 cycles | 34 cycles | Nearly halves the dominant projection service |
| 60 | 66 cycles | 60 cycles | Only about 9% less projection service |

As a sensitivity calculation, scaling only the recorded target projection spans by these ratios gives N=24 verification near 83.24 ms instead of 142.66 ms, and N=60 near 143.22 ms instead of 154.39 ms. Holding the illustrative 39.53 ms drafting budget fixed gives round improvements of about 1.48× and 1.06× respectively. These are neither recompilations nor implementation predictions: fused tails, bank traffic, retiled shapes, and draft costs may change. They demonstrate why the missing N=2 probe cannot establish that N=60 verification becomes as cheap as decode.

If fill can be improved, retune trees around the new roughly 34-row knee. At 32 GB/s, the approximately 66-cycle DRAM term remains, so faster fill alone brings little benefit. Confirm fill rate, fill/compute overlap, and bandwidth before making architecture claims. Reproduce the old patch on an isolated compiler copy; the original patched probe was not committed.

**Correct quantization is a prerequisite for every tree optimization.** A fully masked speculative value changed a committed attention result from 0.96875 to zero in the saved diagnostic. A mask cannot undo contamination introduced earlier through shared quantization scales.

Define a fixed quantized target, then make its arithmetic independent of unrelated rows. Use token-local activation/value scale groups where appropriate, keep rejected/speculative state out of committed groups, and define causal rules for any key groups spanning token positions. An immutable committed cache plus a separate speculative suffix is a useful representation. Commit only the accepted path, with the same group-finalization rules as sequential execution. Per-row scaling is a direction, not a proof: changing grouping can change the numerical target and requires a new sequential baseline. Online attention reductions and MU/MVU kernels may also have different finite-precision behavior.

Validate masked outliers, sibling insertion/removal and permutation, chain/tree equivalence, rollback, bonus tokens, group boundaries, and long-context cache updates. Greedy equality and exact stochastic sampling are different requirements. For sampling, use a correct proposal/acceptance correction and verify target distributions, not just a few matching generated strings. Acceptance must be remeasured after the numerical target is fixed.

**The best first algorithm experiment is retrieval combined with a compact EAGLE proposal.** Prompt lookup, token recycling, and Graft can add candidates without another neural draft weight pass. Attach retrieved continuations to prefixes where they increase accepted depth, deduplicate shared prefixes, and charge their attention and controller cost. Replace weak neural branches or an expensive expansion before simply increasing N. [Graft](https://arxiv.org/html/2605.20104v1) specifically combines pruning and retrieval; it reports a 5.9% average improvement over EAGLE-3 on Llama-3.1-8B in its short-context setup. [Token Recycling](https://arxiv.org/abs/2408.08696) reuses candidate transitions from earlier target work. These are established mechanisms, not new inventions here.

This is attractive as the cheapest initial experiment, especially for code, extraction, and repetitive text. It is not a general expectation of a large speedup. Code completions and previously seen phrases can supply long candidates; unfamiliar reasoning may not. Price lookup storage against the 2 MiB scratchpad and account for host synchronization. A dictionary that is small for a GPU may be large for this accelerator.

The local costs give a useful decision rule. At an explicitly hypothetical tau=4.8 and the current 193.92 ms neural round, a 5 ms addition must gain more than 0.124 committed tokens. Expanding N=24 to N=60 costs 11.72 ms in target time alone. Therefore extra rows are inexpensive, not free; usefulness must exceed the complete marginal cost.

**The strongest trained-drafter direction is parallel prediction conditioned on the target.** [P-EAGLE](https://arxiv.org/abs/2602.01469) transforms sequential EAGLE drafting into parallel prediction. [DFlash](https://arxiv.org/html/2602.06036v2) uses target features and a block diffusion drafter to propose a block in one pass. Both directly attack the repeated weight streaming in sequential drafting. I would compare them against [PARD](https://openreview.net/pdf?id=XbOyv7iVGL), which adapts an ordinary small language model into a parallel proposer.

DFlash is especially relevant because its paper includes Llama-3.1-8B, but its five-layer drafter is not equivalent to one pass of the existing one-layer EAGLE adapter. It also exports features from five target layers. On the paper's B200/SGLang GSM8K comparison, DFlash's mean acceptance is 4.32 versus 4.55 for 60-token EAGLE, while latency still improves. This illustrates why acceptance alone is insufficient; it does not predict a Sphinx win. Compile the full architecture, head, feature transfers, and cache updates. A multirow draft also incurs the MU dispatch/fill penalty, so six one-token passes cannot simply be replaced with the measured cost of one one-token pass.

For unchanged N=60 verification, reducing EAGLE drafting from 39.53 to 15 ms gives a hypothetical 169.39 ms round, or 1.145× at unchanged acceptance. It must retain more than 87.35% of the old acceptance to win. At a 20 ms draft budget, the gain is 1.112× and the retention requirement is 89.93%. The purpose of these thresholds is to reject weak candidates before elaborate optimization, not to predict their draft costs.

The current EAGLE depth is not a universal acceptance ceiling. A better parallel proposer can change the survival probability and length of the accepted prefix. [PARD-2](https://arxiv.org/html/2605.08632v1) explicitly trains toward consecutive acceptance using prefix confidence weighting. Apply that principle to the actual corrected NF4 target's logits and features; training only against a BF16 teacher can optimize agreement with the wrong verifier. Do not claim generic acceptance-aware training as novel.

**A useful next extension is to learn from verification work that is currently discarded.** [Carryover Drafting](https://arxiv.org/html/2609.14717v1) conditions the next drafter on rejected target hidden states in temporary draft context. That is a direct match to the wasted-branch issue. Keep such states out of the committed target cache and out of its scale groups. Its paper reports 6.5–14.7% acceptance improvements and 7.9–14.4% end-to-end speedups over its own baselines; these are outside-platform results. Here the added feature export, storage and attention must be measured. This is an extension after a good parallel drafter, not a prerequisite for the first baseline.

**My proposed combination is a small set of costed proposal choices for each prefix.** This is a research hypothesis built from known mechanisms, not a novelty claim or demonstrated result. For a single request, compare: ordinary AR, retrieval-only speculation, one parallel learned draft, and that draft augmented with a limited retrieval tree. Add a second neural draft/refinement only when its measured expected extra committed tokens justify another weight pass. Use the compiler's cost surface indexed by N, context length, precision and draft architecture, plus calibrated prefix-survival estimates.

Spend the row budget first on reaching farther along likely valid prefixes, then on alternatives near likely first rejection points. Prediction errors after the first rejected token have no immediate committed-token value. Optimize the tree for expected committed depth, not total node probability or raw MU utilization. [Sequoia](https://arxiv.org/abs/2402.12374) supplies a hardware-aware optimization precedent; [DDTree](https://arxiv.org/abs/2604.12989) constructs trees from block diffusion outputs. Neither removes the need to measure our numerical target and attention implementation.

The original contribution worth investigating would be joint choice of proposer, tree, legally isolated quantization groups and compiler schedule under this discontinuous cost curve. Compare against fixed EAGLE, Graft, parallel drafting, and Sequoia-style tree selection. Recent-acceptance switching already failed to clearly beat the fixed-tree leader locally, and conservative early stopping's control cost erased its gain at depth five. Start with a few precompiled choices and cheap thresholds; a complicated controller must pay for itself.

**Attention and cache improvements are the best complementary compiler work.** The current static cache has 2,048 slots for a 1,024-token prefix. Attention processes masked allocation as well as live context. Attend to live committed tokens and each candidate's valid ancestors; use a few context buckets if fully dynamic shapes are expensive. This can approach halving the prefix-related attention work near this context length, but cannot halve the whole round.

Use an attention schedule inspired by [FlashAttention](https://arxiv.org/abs/2205.14135): tile QK, online softmax and probability-times-V so scores need not make a full DRAM round trip. Share committed-prefix KV reads across speculative queries while keeping each query's ancestor mask correct. GPU kernels cannot simply be transplanted to Sphinx; the goal is the dataflow. Match or explicitly redefine rounding/quantization semantics, especially if the existing INT6 attention probabilities are removed or rescaled.

Keep values quantized persistently and quantize only appended state, subject to stable causal scale groups. The present full-cache V quantizer costs 3.13 ms per target pass. [KIVI](https://arxiv.org/abs/2402.02750) motivates asymmetric K/V cache quantization, but a 2-bit cache changes the numerical target and needs its own AR and quality baseline. Sparse/truncated context is safer on the drafter, which is verified, than on a target whose original distribution must be preserved. [MagicDec](https://arxiv.org/abs/2408.11049) is relevant for this draft-context idea at longer contexts; its high-batch gains are not the batch-one result sought here.

**Bound the gains before combining them.** For the current 193.92 ms EAGLE neural round, unchanged acceptance and schedule give these arithmetic budgets:

| Intervention | Saving assumed | Round speedup |
|---|---:|---:|
| Remove all drafting/carry | 39.53 ms | 1.256× ceiling for drafting alone |
| Halve target FFN time | 45.99 ms | 1.311× |
| Remove all target/draft vocabulary-head work | 20.31 ms | 1.117× upper bound |
| Remove an assumed 8 ms through attention traffic fusion | 8.00 ms | 1.043× scenario |
| Halve target softmax time | 6.09 ms | 1.032× scenario |
| Remove full-cache V re-quantization | 3.13 ms | 1.016× upper bound for this kernel alone |

Attention fusion, live-cache processing and softmax optimizations overlap; their savings cannot be added blindly. Faster drafting, overlap and carryover can change acceptance and cache work. Improvements to ordinary AR also change SD's relative speedup, so report absolute milliseconds per token as the primary result. The earlier approximately +22% free-drafting bound belongs to the older 32 GB/s accounting; +25.6% is the matched 64 GB/s neural-only calculation.

**Several appealing directions deserve lower priority for batch one.**

| Direction | Assessment for this workload |
|---|---|
| More bandwidth or more aggressive weight compression | At 64 GB/s the array ingestion floor remains. The saved 4×-bandwidth control reduces N=60 verification only 11.5%, about a 10.1% round speedup if drafting stays fixed. Further compression may help AR more than verification. |
| Always fill all 60–64 rows | Useful only when added candidates repay draft, attention and state work. N=60 projections are already near 91% arithmetic utilization. Small trees and AR remain valid choices. |
| HierSpec-style intermediate verification | Converting 60 target positions into 7 saves just 17.15 ms here. An intermediate stage must cost less than that at unchanged acceptance, or improve acceptance/reduce other work enough to compensate. [HierSpec](https://arxiv.org/abs/2505.22179) addresses a different target cost curve. |
| Overlap draft and verification | [PEARL](https://arxiv.org/abs/2408.11850) and [SSD](https://arxiv.org/abs/2603.03251) address waiting/dependencies. Here MU/MVU reservation, shared banks and bandwidth must permit real concurrency. EAGLE's next draft also needs target features and the accepted endpoint. Predicting that endpoint adds speculative work. Test after proving resource independence. |
| MU/MVU split of projections | Potentially helps low N, with little incremental arithmetic capacity at N=60. Split independent output channels where possible, account for bank contention and preserve scale/reduction semantics. This competes with using the MVU for drafting. [SPECTRA](https://arxiv.org/abs/2609.24847) is relevant prior work in adaptive execution. |
| Higher verification weight precision | About 8-bit traffic can fit beneath the current 66-cycle fill limit at 64 GB/s in a simplified weight-only calculation, but metadata, banks and decode costs matter. MXINT8 currently fails compilation. Changing target precision changes its distribution; improved target accuracy does not guarantee better agreement with the existing drafter. |
| Lookahead/Jacobi proposals | A worthwhile training-free comparison if generation and verification fit into one costed pass. [Lookahead](https://arxiv.org/abs/2402.02057) removes a separate learned drafter. At equal 154.39 ms verification and a hypothetical EAGLE tau=4.8, a zero-draft alternative must commit more than 3.82 tokens/round to beat the 193.92 ms EAGLE schedule. Extra target passes are expensive. |
| LayerSkip/self-speculation | [LayerSkip](https://arxiv.org/abs/2404.16710) reuses early-layer computation and uses training for early exits. It needs a suitable checkpoint and costed activation reuse. Shared parameters alone do not mean weights stay resident in 2 MiB. |
| Target sparsity, pruning or distillation | Can reduce the dominant FFN cost, unlike merely packing the same weights into fewer bits. Structured dimension reduction or supported sparse execution is required for a real schedule gain. Usually changes model quality/distribution; treat as a separately evaluated target. |
| Skeleton-of-Thought | [SoT](https://arxiv.org/abs/2307.15337) parallelizes answer sections, but creates multiple decoding streams and changes answer construction. It does not satisfy the strict one-stream objective adopted here. |

**The next experiment sequence should make each decision falsifiable.**

1. Fix and validate the numerical target/cache contract. Freeze target precision, sampler, checkpoint, context and sequential reference. Record quality separately from exact scheduling equivalence.
2. Reproduce the fill-rate sensitivity and sweep N=1,2,7,16,24,32,34,48,60,64,65 at both bandwidth assumptions. Save bank/fill/reuse details and include the real draft architecture. This determines whether hardware work can change the chosen operating point.
3. Run the cheapest acceptance comparison: corrected EAGLE versus retrieval-only and EAGLE plus retrieval, using the same prompts and cost basis. Include all feature export, sampling, top-k, path commit and controller costs. Do not reuse the invalid-tree result as proof of lossless acceleration.
4. Compile and evaluate complete P-EAGLE/PARD/DFlash candidates, including parallel-draft cache semantics. Select on measured committed tokens per complete round. If parallel drafting only cuts 20 ms but loses over roughly 10% acceptance at fixed N=60, it will likely fail to beat the current neural-only EAGLE scenario.
5. Implement live-context attention, then persistent V storage and tiled attention. Measure separately, then together. Rerun the optimum tree/block sweep because reducing row-dependent attention cost changes the best N.
6. Only after a winning baseline, test acceptance-aware quantized-target training, rejected-state carryover, limited tree augmentation, and concurrent execution. Use frozen tuning/held-out splits substantially larger than six questions and report paired uncertainty.

Measure batch-one decode latency, first-token latency, full-request latency, committed tokens/round, draft passes, rollback/commit time, actual traffic, memory peaks and hardware service. Include short outputs and longer live contexts rather than only the static 1,024/2,048 setup. Initial target/draft prefill and controller work are excluded from the current matched round figures, so no complete user-visible latency claim follows from them alone.

The proposed first implementation target is **corrected EAGLE plus cheap retrieval**, followed by a **target-conditioned parallel drafter**, with **live-context, fused attention and persistent quantized V** underneath. Faster physical tile fill is potentially the largest change for a retuned small verification block. A substantial single-stream gain beyond drafting's approximately 26% ceiling must come from more committed tokens per target pass, lower target-pass cost, or both.
