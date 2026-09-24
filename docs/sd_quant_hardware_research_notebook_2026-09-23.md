# SD, quantization, and hardware: literature and experiment notebook

**Follow-up available:** the [new experiments and novelty audit](sd_quant_hardware_novelty_followup_2026-09-23.md) and [updated two-page brief](../deliverables/sd_quant_hardware_novelty_brief_2026-09-23.pdf) refine the priorities below. Scale sharing saved only 1.60% beyond a strong baseline; cache production precision showed a persistent causal effect. The follow-up includes 120 draft-rollout configurations and spent $0 on Modal. This notebook retains the initial study for provenance.

September 23, 2026. This notebook supports the [two-page statement](sd_quant_hardware_research_statement_2026-09-23.md) and its [two-page PDF](../deliverables/sd_quant_hardware_research_statement_2026-09-23.pdf). The recommendations are candidate contributions; the literature search establishes close overlap, not a guarantee of novelty. All new experiments ran locally on CPU. No new commercial-accelerator timing or paid GPU run is claimed.

## Recommendation and novelty boundary

Prioritize **quantization groups as explicit speculative state**, with a compiler/runtime contract for causal scale isolation, rejection, and commit. Combine it with a small hardware study of cache staging and verification tiling. Keep **hardware-cost-aware draft precision allocation** as the second route. Use general bandwidth/TOPS/k sweeps to motivate these mechanisms and to select operating points; a sweep alone is unlikely to be enough.

The three candidate contributions have different evidence:

| Direction | Distinct question to answer | Evidence now | What remains unproven |
|---|---|---|---|
| Quantized state with exact speculative semantics | Can arbitrary tree packing and group boundaries preserve a specified sequential target at low cost? | Reproducible numerical interference; isolation and committed-storage tests | Full-model tree logits, stochastic sampling, efficient kernels, advantage beyond QuantSpec |
| Hardware-cost-aware precision allocation | Which layer/operation precision buys the most committed tokens per unit of real execution cost? | Saved NF4/INT6 comparisons and a new 12-layer real-weight ablation | Generalization, benefit over NLL/EAL baselines, measured latency including conversion |
| Cache-aware verification tiling | When does extra precision or speculative live state force a different tile/tree/commit schedule? | Capacity calculation, boundary-cap replay, compiler probes | Matched-resource architecture benefit beyond flexible compute and conventional buffering |

Do not claim novelty for simply quantizing the draft, using different draft/verify precision, optimizing acceptance, adapting k, placing draft/target on different devices, or reconfiguring GEMV/GEMM hardware. None of these alone is an open problem as of this review.

## Closest primary sources and their assumptions

Reported speedups below belong to each paper's own baselines and workloads; they cannot be multiplied together or compared directly to our projections.

| Work | What is already done | Hardware/numerical assumption to interrogate |
|---|---|---|
| [Leviathan et al., speculative decoding](https://arxiv.org/abs/2211.17192), 2023 | Exact speculative sampling using a cheaper proposal distribution and parallel verification | Verification must be sufficiently cheap relative to serial target decoding. The correction rule preserves the chosen target distribution, not an unquantized model after its verifier changes. |
| [EAGLE-3](https://arxiv.org/abs/2503.01840), 2025 | Multi-layer feature fusion and training-time simulation improve token drafting; reports up to 6.5x acceleration | Feature export, recurrent drafting, tree attention, and serving integration all have costs. Reusing GPU settings on a small array is not justified. |
| [QSpec](https://aclanthology.org/2025.emnlp-main.240/), EMNLP 2025 | Low-precision activation/weight drafting with higher-precision weight-only verification, sharing weights/cache; reports up to 1.64x | Precision switching and cache overwrite must be cheap in the actual backend. Already covers the broad phase-aware precision idea. |
| [QuantSpec](https://arxiv.org/html/2502.10424v1), 2025 | Hierarchical low-bit KV and double full-precision buffers handle speculative rollback; reports up to about 2.5x | Long-context GPU workloads and custom kernels. Its delayed folding is directly relevant prior art: a residual buffer is not our invention. Compare exact target semantics and branch handling. |
| [ML-SpecQD](https://arxiv.org/abs/2503.13565), 2025 | MXFP4 weight-only drafts with recursive speculation | Requires an efficient supported low-bit path; multiple speculation levels add scheduling and state overhead. |
| [SpecMQuant](https://arxiv.org/abs/2505.22179), 2025 | Demonstrates costly tree verification on 4-bit targets; an intermediate model converts trees to sequences; reports 2.78x on 4-bit Llama-3-70B/A100 | Strong evidence that quantization and SD are not independent speedup multipliers. Compare sequence/tree verification costs at the actual precision. |
| [SPEQ](https://arxiv.org/html/2510.18525v1), 2025 | Bit-sharing quantization plus reconfigurable draft/verify hardware; reports 2.07x over FP16 | Specialized representation and a 32x32 PE design. General bit-sharing or mixed-precision hardware is already covered. |
| [Compiler-assisted speculative sampling](https://arxiv.org/html/2602.08060v2), AccML 2026 | Profiles quantized draft/target combinations and heterogeneous CPU/GPU mappings; reports up to 1.68x on translation | Cortex-A/Mali edge platform and workload-specific agreement. Its observed quantization acceptance collapse is not a universal law; our saved INT6 activation change improves some drafts. |
| [Boosting tree-based SD on FPGAs](https://past.date-conference.com/proceedings-archive/2026/DATA/371.pdf), DATE 2026 | Uses a roofline-derived effective-performance metric to select tree configurations on FlightLLM | Direct overlap with a generic hardware-aware tree/k optimizer. Search-index abstract reviewed; full PDF retrieval failed, so no detailed implementation exclusion is claimed. |
| [SpecKV](https://arxiv.org/abs/2605.02888), 2026 preprint | Compression-aware per-step k selection from draft signals | Its headline improvement concerns expected tokens per speculation step; use wall-clock committed tokens/s and controller overhead for our comparison. |
| [Quasar](https://arxiv.org/abs/2603.01399), 2026 preprint | Quantizes verification to reduce memory traffic | A quantized verifier is a different target unless equivalence is separately established. Its memory-bound characterization is regime-dependent. |
| [Quantize the Target, Quantize the Drafter](https://arxiv.org/abs/2607.04244), 2026 report | Adapts a block drafter to a quantized target, quantizes the drafter, and uses sliding-window attention on A10G | Quantized-target distillation and drafter quantization are already practical baselines. The report's combined gain is not a quantization-only ablation. |
| [Acceptance-aware draft training](https://arxiv.org/abs/2609.24150), September 21 preprint | EAL/WTV losses directly optimize greedy/sampling acceptance with sequential dependencies | “Optimize acceptance rather than KL” is already taken. Our potential distinction is allocation of precision under measured hardware cost, without claiming a new acceptance objective. |
| [SPECTRA](https://arxiv.org/html/2609.24847v1), September 21, accepted ICCAD 2026 | Per-kernel vector/systolic reconfiguration and tile allocation; reports up to 2.09x plus further 1.25x gains | Particularly close to the suggested GEMM/vector-ratio direction. A new design must account for precision-dependent live state and commit cost beyond flexible compute. |
| [SpecQuant](https://arxiv.org/abs/2609.21704), September 18 preprint | Routes among quantized variants by request complexity | Close overlap with broad dynamic-precision routing. Its quality-tolerance formulation should be distinguished from exact fixed-target SD. |
| [KIVI](https://arxiv.org/abs/2402.02750), 2024 | Different key/value grouping and low-bit residual-cache organization | Grouping axes and when a residual folds affect implementation semantics. Do not conflate KIVI storage quantization with re-quantizing operands for INT6 attention. |
| [FlashAttention](https://arxiv.org/abs/2205.14135), 2022 | IO-aware tiling reduces HBM/SRAM traffic | Transfer the IO analysis, not an assumption of GPU-style fused kernels. Vector reductions, on-chip capacity, tree masks, and data movement must be measured on the new accelerator. |

The latest implementation ecosystem also includes [EAGLE-3.1](https://vllm-project.github.io/2026/05/26/eagle-3-1.html) and [AMD EAGLE-3/Quark quantization](https://vllm-project.github.io/2026/07/13/eagle-3-amd-instinct.html). Pin the current EAGLE-3 checkpoint for reproducibility, then add newer drafting methods as controls if their compatible weights and backend kernels are available. Replacing the drafter alone does not establish our proposed contribution.

## Existing evidence audit

The active Qwama K-sweep note uses context 512, 64 GB/s, 2 MiB, and FP16 agreement reused for a quantized cost estimate. Its pooled quantized optimum of 31.55 tokens/s is historical, not the matched deployment result. The newer quantized measurements use context 1024, a static 2048-slot cache, 32 GB/s, 1.75 MiB, KIVI uint2, and actual quantized-draft agreement. Their frozen writing-selected Qwama policy gives 17.20/16.26 projected tokens/s on writing/mixed. These are different experiments, not evidence of a hardware regression. [Historical sweep](qwama_llama31_k_sweep_results_2026-09-08.md), [matched correction](qwama_llama31_matched_standard_sd_results_2026-09-08.md).

EAGLE-3 uses the Instruct target, a matched adapter, and a floating KV prototype; standard SD uses base targets with KIVI. EAGLE-3's 20.24 tokens/s must not be ranked directly against the Qwama result. The prior EAGLE-3 experiments already established a masked-scale counterexample and failed sequential agreement. This project extends that local finding; it did not first discover it today. [EAGLE evidence](eagle3_search_results_2026-09-07.md).

The requested MXINT8/64x64/64 GB/s/2 MiB/double-buffered baseline is a valid proposed experiment, but not the same as historical NF4-storage/INT6-datapath Sphinx measurements. The presentation's matrix datapath is MXINT6, and DRAM bandwidth was a modeling assumption. Record vector width explicitly and distinguish a vector ALU from a GEMV MAC unit. [Hardware audit](sphinx_hardware_parameters.md).

The saved EAGLE-3 precision screen also argues against unquantizing the whole draft as a default: at tree configuration 16/3/4, BF16 drafting raised output per step only from about 3.72 to 3.76, while modeled throughput fell from about 19.55 to 14.26 tokens/s. This is one configuration and workload, but it motivates selective precision instead of paying full-model BF16 traffic. See the same [EAGLE report](eagle3_search_results_2026-09-07.md).

## New experiment 1: isolate quantized speculative state

Executed the repository's exported Voyager INT6/block64/E5M3-scale quantizer on 256 CPU tensors: prefix lengths 1,31,63,64,65,127,128,129; eight random draws; sibling amplitude multipliers 1,4,16,1000. The query attends only to committed positions. Appending siblings before token-axis quantization changed committed values in **178/256**, and the resulting weighted attention output in **177/256**. These rates describe the constructed suite, not natural-model failure frequency.

Control A groups along each token's feature axis: **256/256** packing-isolation checks pass, but this is a different quantizer and must define a different numerical target. Control B keeps completed groups immutable, clones the raw residual per branch, and quantizes only complete accepted groups at the sequential positions: **54/54** committed-storage comparisons pass, including boundaries and zero accepted tokens. Control B does not yet implement per-query scale views during tree verification. Neither control establishes full-model equivalence, quality, or speed.

The compiler contract worth investigating is: at every logical prefix, visible quantized operands, scales, and committed cache state equal those of the specified sequential reference, regardless of rejected siblings or physical packing. Masking after scale computation is insufficient. A tree node crossing a fold may need a different logical scale epoch from an earlier node; merely postponing all folds until block end can change the target. Candidate implementations are per-group versions, branch-private raw tails, and fused verified-path gather/commit. Compare against a QuantSpec-style reference, not just the deliberately unsafe construction.

## New experiment 2: how much could removing boundary caps buy?

Replayed saved quantized agreement for four draft/target pairs, retaining measured proposal sequences and the existing draft catch-up/fold accounting. Chose fixed k on writing IDs 81–83, then froze it on 84–85. Each question has two turns; the held-out portion has 2,048 target tokens per pair. These questions were used in earlier repository experiments, so “held-out” means held out from this new selection, not an untouched final test set.

The counterfactual removes only the target's proposal cap near a 128-token residual boundary. It assumes a future verifier can reproduce sequential-prefix quantization while using the existing width-dependent costs. It is a cost-free implementation opportunity estimate, not a realizable timing measurement or a universal upper bound over all policies.

| Draft | Frozen k | Baseline projected tok/s | Counterfactual tok/s | Potential gain | Extra-cost allowance per counterfactual step |
|---|---:|---:|---:|---:|---:|
| 160M / Llama-2-7B | 14 | 40.02 | 42.11 | 5.22% | 11.96 ms |
| 135M / Llama-2-7B | 14 | 36.63 | 39.29 | 7.26% | 16.18 ms |
| Qwama / base Llama-3.1-8B | 4 | 21.66 | 22.39 | 3.33% | 6.85 ms |
| 1B / base Llama-3.1-8B | 4 | 17.97 | 18.48 | 2.86% | 7.57 ms |

These small-subset rates are not replacements for the full-workload headline numbers. The allowance is total modeled time saved divided by the new number of steps: exceeding it eliminates the benefit. SRAM spills, group conversion, extra kernel launches, and numerical repair all consume it. This negative constraint is useful: removing fold stalls alone is probably insufficient for a substantial architecture paper.

## New experiment 3: causal layer-precision screen with real weights

Loaded cached `JackFram/llama-160m` weights and ran **120 actual model forwards**: 15 precision settings over eight prompts. Training uses first-turn questions 81–83; evaluation uses first-turn questions 86/96/106/116/126. Each uses the full prompt and first 64 saved quantized-target continuation tokens. The target is Llama-2-7B; the CPU experiment does not rerun that target.

There is one FP32 control. All other runs hold linear weights at symmetric W4 and the vocabulary-head input at A8. Compare A8 everywhere, A4 on decoder linears, and each of twelve individual layers restored to A8. Quantization uses block32 upward-rounded power-of-two scales with FP32 accumulation and attention. This deliberately isolates linear precision: **it is not the OCP MX standard, Voyager NF4, native integer timing, or quantized-KV execution**. Full teacher forcing supplies exact prefixes; we measure agreement and matching-prefix statistics, not end-to-end SD acceptance.

| Setting | Training agreement | Held-out agreement | Held-out mean matching prefix, window 8 |
|---|---:|---:|---:|
| FP32 draft | 75.52% | 72.19% | 2.909 |
| W4A8 | 73.44% | 70.31% | 2.730 |
| W4A4, head A8 | 56.77% | 63.13% | 1.870 |
| W4A4, layer 4 and head A8 | 65.10% | 62.50% | 2.249 |

Layer 4 is zero-indexed. It is selected using training-window prefix length. It also wins training NLL and training agreement, so this experiment does **not** demonstrate superiority of an acceptance-based selector over those baselines. The 20.3% evaluation prefix gain has a descriptive paired-question bootstrap interval of **[-0.025, +0.961] tokens** for the absolute difference, using 5,000 resamples. Windows overlap; questions, not windows, are the sampling units. The interval includes zero. More prompts and complete rollouts are required.

The interesting mechanism is that an improvement can preserve longer correct runs while decreasing global token agreement. Hardware-aware allocation should therefore consider where rejections occur, remaining useful descendants, and the measured cost of changed kernels. For stochastic decoding use distributional overlap/acceptance, not argmax agreement.

## New experiment 4: matched saved NF4-to-INT6 activation replay

The configs `mxnf4_attn_head_int6` and `mxnf4_int6` differ in **decoder-linear activation format**. Both retain NF4 linear weights, INT6 attention operands, and an INT6 vocabulary-head input. They do not isolate attention or head sensitivity.

| Draft | N=1 cost, NF4 A → INT6 A | Rescued / harmed positions, all writing | Frozen-policy held-out tok/s, NF4 A → INT6 A |
|---|---:|---:|---:|
| 160M | 4.849807 → 4.851067 ms | 271 / 92 | 34.247 → 40.022 |
| 135M | 4.342315 → 4.343395 ms | 215 / 161 | 33.726 → 36.627 |
| 1B | 27.862203 → 27.866779 ms | 200 / 142 | 18.013 → 17.965 |

Each precision's fixed k is selected on 81–83, then evaluated on 84–85. The 160M result improves about 16.9%, the 135M about 8.6%; the 1B slightly regresses. Equal-length prompt and target-token arrays are asserted before pairing. Costs are existing compiler projections; acceptance is from existing real quantized-model traces. This is a fresh analysis, not a new neural measurement.

**No-brainer baseline:** use INT6 activation drafting for the cheap 160M/135M models under this compiler model, subject to a fresh diverse evaluation and actual-kernel check. It costs almost the same in the saved schedules. Do not assume NF4 activations save runtime when the backend maps both formats through a similar datapath. Qwama has no corresponding INT6-activation result yet; collecting that comparison is an especially useful next neural run. Keep the 1B negative result.

## New experiment 5: controlled hardware/precision roofline

Executed 192 analytical operating points: effective weight bits 4/8/16, bandwidth 32/64/256/1024 GB/s, compute 2.048/8.192/32.768/131.072 TOPS. For each, chose among AR and k=1..32 on the training Qwama traces and evaluated the frozen choice on 84–85. Two operating points select AR; disabling SD is a required control. Agreement is deliberately held fixed to isolate hardware cost; precision-dependent accuracy is **not** predicted. Attention, scale overhead, underfilled tiles, vector work, and communication are omitted.

At 8.192 TOPS, 8-bit cost, increasing bandwidth from 64 to 1024 GB/s moves the ideal ridge from N=64 to N=4, and the training-selected k from 6 to 3. At the latter bandwidth, 4-bit cost chooses k=1 and 16-bit cost k=6. This supports the expected interaction, not a novel discovery or a prediction for Trainium. Both compute and bandwidth usually change between real devices; higher bandwidth alone does not universally imply smaller k.

![Numerical diagnostic, boundary replay and ideal hardware sweep](../voyager_out/research_directions_20260923/research_probes.png)

## New experiment 6: direct compiler hardware perturbations

Seven unique successful schedules were freshly compiled using the pinned Voyager snapshot: base Llama-3.1-8B architecture, seeded random weights, one decoder layer plus final norm/head, context 512, a static 2048-slot cache, `mxnf4_attn_head_int6`, and KIVI. Extrapolated cost is `rest + 32 × decoder-layer span`. The reference hardware is 64x64, 1 GHz, 64 GB/s, 2 MiB scratchpad, vector width 128, 16 banks × 32 B, and L2 double buffering on. Matrix-local buffer dimensions remain the profiler's inherited 1024-element settings; accumulation double buffering is off. This is an explicitly parameterized research configuration, not a claim of complete Sphinx fidelity.

| Perturbation | Verification width N | Extrapolated full-target time | Interpretation |
|---|---:|---:|---|
| Reference, one-token decode | 1 | 76.905 ms | AR cost anchor; no acceptance is measured here |
| Reference | 8 | 144.855 ms | Verification already costs 1.884x the N=1 pass |
| Bandwidth 64 → 256 GB/s | 8 | 139.978 ms | Only 3.37% lower latency despite 4x bandwidth |
| Array 64x64 → 128x128 | 8 | 147.724 ms | 1.98% worse; schedule/tiling effects can overwhelm nominal compute |
| Vector width 128 → 64 | 8 | 144.854 ms | Essentially unchanged; do not infer a silicon GEMV-unit result from this field |
| Scratchpad 2 MiB → 512 KiB | 8 | 144.957 ms | Only 0.07% worse; no useful capacity cliff at this tested shape |
| L2 double buffering on → off | 8 | 212.824 ms | 46.9% higher latency; preserving overlap matters in this schedule |
| MXINT8 attempt, floating KV | 8 | **Failed; no timing** | Pinned tiler rejects an output-scale dtype of `None` |

These results support measuring the actual schedule before designing RTL. They do **not** yet establish the proposed SRAM/branch-state mechanism: the short chain shape barely responds to scratchpad size, a useful negative finding. Next test long contexts and larger trees with explicit live branch-state accounting. Array-size changes here also change implied local-buffer capacities and have no area matching, so they are sensitivity probes, not an area-efficiency comparison. Compiler-projected time is not measured hardware time.

The MXINT8 failure is `ValueError: dtype is not a valid dtype: None` in the tiler's output-scale-width calculation. The successful NF4 runs must not be relabeled MXINT8. The attempted MXINT8 arm also disables KIVI, so it would not be a clean precision-only comparison even if it compiled.

One initial “buffering off” request was discovered to retain the compiler parser's default `True`. Its output is retained under `nf4_no_double_buffer_N8_invalid_flag/` and explicitly excluded. The profiler now assigns the requested boolean after parsing; the completed rerun records `double_buffered_l2: false`. Campaign checks assert the executed bandwidth, scratchpad, vector width, and buffering settings rather than trusting the command label.

## Cost model and architecture experiment design

Use `tokens/s = total committed tokens / total wall time`, and decompose wall time into draft, verification, attention/KV, quantize/dequantize, gather/commit, control, synchronization, and inter-device transfer. Report both decode-only and whole-request latency. For a chain, expected output per step is `1 + sum_i Pr(A >= i)` away from EOS. Marginally increasing a budget or precision setting helps only if its extra expected committed tokens divided by extra time exceeds the current throughput. A controller must estimate that quantity without observing future acceptance.

For an 8B dense model at 64 GB/s, 8-bit weights alone imply roughly 125 ms per weight pass; 4-bit implies 62.5 ms, excluding scales and metadata. The nominal 8.192 TOPS lower bound is about 1.95 ms per position. Verification amortizes the weight pass only until compute, attention, or memory-capacity effects intervene. A matrix-only roofline cannot model low-occupancy tiles, reduction throughput, small DMA transfers, or transaction commits.

The Llama-3.1-8B KV capacity calculation is `2(K,V) × 32 layers × 8 KV heads × 128 dimensions × 2 bytes = 128 KiB/token`. At 16K context that is 2 GiB in BF16 before metadata. A 128-token BF16 residual needs 16 MiB across the model, or 512 KiB for one layer. Twenty-four/sixty candidates add 96/240 KiB per layer. A double-buffered 128+24-token per-layer allocation is 1.1875 MiB; 128+60 is 1.46875 MiB. The physical scratchpad also holds weights, intermediates, and scale/branch metadata. Layer/head streaming and storage layout must be part of the design.

For programmable commercial hardware, use [Trainium2's NeuronCore-v3](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/neuron-core-v3.html) as one concrete comparison: 28 MB total software-managed on-chip SRAM and separate tensor/vector/scalar/GPSIMD engines. Its tensor engine's documented formats differ from our proposed MXINT8 datapath. INT8 support elsewhere does not imply an equivalent native MXINT8 matrix kernel. Measure supported BF16/cFP8 kernels and actual DMA/convert paths instead of assigning Sphinx's costs to Trainium.

For heterogeneous placement, count EAGLE feature transfer (`three feature streams × hidden width × accepted positions × bytes`) and host/device synchronization. A separate draft engine does not automatically overlap sequential draft-verify dependencies for one request. Cross-request overlap is a distinct serving experiment. Keep area, SRAM, bandwidth, and power budgets explicit when comparing a side engine to a larger main array.

| Factor | Initial experimental values | Measurements that decide the issue |
|---|---|---|
| Numerical target | Fixed BF16 reference; separate INT8/FP8/4-bit target arms | Quality gates, same-target sequential equivalence, identical sampling rules |
| Draft precision | Uniform high/low; one-layer and operation-group restoration; fitted allocation | Prefix survival, rescue/harm counts, target NLL, real committed tokens/s |
| Quantization scope | Linear weights, linear activations, attention operands, feature fusion, KV storage separately | Attribution of acceptance changes; avoid changing several variables at once |
| Speculation | Chain k=1..32; EAGLE N=8/16/24/32/60 with matched depth/width controls | Verification curve, accepted-depth distribution, discarded compute and bytes |
| Hardware | Arrays 32/64/128; vector widths 64/128/256; bandwidth 32/64/256 GB/s | Utilization, phase costs, scale/convert throughput, matched-resource tradeoffs |
| SRAM | 0.5/1/2/4 MiB; explicit buffering and scale metadata | Actual peak live set, spills, tile changes; total chip SRAM is not all usable scratchpad |
| Workload | Contexts 512/4K/16K; batch 1/4/16; writing/code/math/retrieval | p50/p95 latency, output throughput, TTFT, energy only if measured |
| Correctness stress | Prefix lengths around every group/page/residual boundary; reordered siblings; rejection at each depth | Same sequential-prefix logits/cache; distributional sampling tests; separate ordinary floating-point shape effects |

The principal new-model study should use Llama-3.1-8B-Instruct plus its matching EAGLE-3 adapter. A Qwama comparison on Instruct needs fresh agreement; the base-target logs cannot substitute. Use JackFram/Llama-2 for cheap causal ablations, not as evidence that modern Instruct behavior is identical.

## Suggested sequence and stop conditions

1. Build the numerical contract and minimum tree/fold reproducer. Benchmark the unsafe baseline only as a bug demonstration. Compare per-token scaling and transactional grouping against their own specified sequential targets. If a simple existing buffer implementation solves the same problem at the same cost, characterize it as a baseline/fix rather than a new architecture.
2. Collect full quantized draft traces for Qwama NF4 versus INT6 activations, then isolate attention, head, and individual layers. Add EAGLE feature-fusion sensitivity. Select on calibration tasks and freeze before a genuinely new evaluation set. Mixed cache histories must be executed: do not splice static-precision traces to claim a dynamic-precision rollout.
3. Implement one efficient GPU kernel/reference and one NKI or FPGA/Voyager mapping. Test branch-private residual state, scale epochs, and a fused commit operation. Charge all memory movement and extra numerical work. Compare against existing quantized-cache buffering and an independently retuned k/tree baseline.
4. Proceed to RTL for the bottleneck with demonstrated value: e.g. indexed accepted-path gather, scale/version management, or fused quantize-and-commit. Generic EAGLE mapping can validate functionality but should not be the paper's sole contribution. Include an equal-resource design without the new feature.
5. Escalate to larger evaluation only if there is a stable gain or a strong correctness result. Suggested performance gate: at least 10% end-to-end benefit across two hardware regimes after retuning all baselines. A negative result showing that precision conversion/commit dominates can still be useful, but does not establish that a proposed accelerator is better.

## Reproduction and evidence locations

Run from the repository root with the existing Anaconda Python:

```sh
/opt/anaconda3/bin/python tools/research_sd_quant_hardware.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 /opt/anaconda3/bin/python tools/research_layer_precision_probe.py
/opt/anaconda3/bin/python tools/research_compiler_sensitivity.py
MPLCONFIGDIR=/tmp/sd_research_mpl /opt/anaconda3/bin/python tools/report_sd_research_probes.py
MPLCONFIGDIR=/tmp/sd_research_mpl /opt/anaconda3/bin/python tools/render_sd_research_statement.py
/opt/anaconda3/bin/python -m unittest tools.test_standard_sd_search
```

- [Raw CPU experiments, replay, source hashes, and roofline grid](../voyager_out/research_directions_20260923/experiments.json)
- [All real-weight layer outputs](../voyager_out/research_directions_20260923/layer_probe.json), [layer statistics and uncertainty](../voyager_out/research_directions_20260923/layer_summary.json)
- [Compiler commands, successes and failures](../voyager_out/research_directions_20260923/compiler/campaign.json)
- [Validation log](../voyager_out/research_directions_20260923/validation.log)

The layer probe contains 512 labeled prediction positions per configuration, not 512 independent questions. The boundary and precision replays reuse previously collected data and compiler estimates. Greedy teacher-forced agreement cannot establish stochastic correctness. Fresh compiler graphs use seeded random weights and a one-layer extrapolation; they assess schedules, not model quality or measured chip latency.
