# Experiments to explain the system and build a useful DSE tool

This plan turns the notes into a sequence of falsifiable questions. It does not promise a new decoder or eight GEMV lanes before the measurements show where they help. Historical results are catalogued separately in [the ledger](experiment_ledger.md).

## Objective and research outputs

For workload w and hardware h, select algorithm a, precision assignment p, and schedule s to minimize expected decode latency per committed token:

```text
minimize  Tdecode(a,p,s,h,w) / committed_tokens
subject to target quality loss <= epsilon
           numerical verification contract passes
           weights + KV + workspace fit available memory
           latency / serving constraints are satisfied
```

For a server, also report throughput at a fixed tail-latency constraint; batch-1 latency is one diagnostic point. For an edge scenario, begin at B=1 and include capacity and bandwidth limits. Treat time-to-first-token separately from steady-state decode.

The intended deliverables are: (1) a validated breakdown of where each method spends time and loses useful tokens; (2) a small set of architecture/workload features that predicts the best configuration; and (3) a hardware, scheduling, or algorithm intervention selected from that diagnosis. A DSE tool is useful if it reduces expensive evaluations while preserving the ranking of configurations, not just if it draws a large sweep.

## Freeze a baseline before expanding the space

Use the September 29 Sphinx configuration as the initial **hardware-model** baseline because its overrides and compiler hashes are explicit. Use one Llama-3.1-8B-Instruct target for the new algorithm comparison and a compatible conventional drafter plus the EAGLE-3 adapter. The old base-model standard-SD traces are useful regression evidence, not the matched Instruct baseline.

Begin with BF16 target and BF16 KV to establish semantics; then repeat the selected anchors with the existing NF4/INT6 implementation. Keep the target revision, tokenizer, prompts, C, S, B, sampling mode, output cap and resource configuration identical. Freeze a reference implementation and preserve its arithmetic/scaling contract. Introduce NVFP4 only as a separately validated format.

Use separate training/calibration, selection, and final-evaluation prompt sets. Prior five-question and October diagnostic splits are development data now. Choose several categories, include code generation, and stratify short/long contexts. Record repeated-output tails rather than silently removing them; report first-128-token and full-response views.

## Ordered experiment matrix

| ID | Question and intervention | Controls / smallest useful screen | Record and decision |
| --- | --- | --- | --- |
| X01 | Can the saved baseline be reproduced and trusted? | Rebuild N=1,7,24,60 target profiles and one carry/frontier pair with exact manifests; one-/two-layer cross-check | Match graph/hardware identity, schedule and bytes within explained tolerance; investigate deviations before comparing methods |
| X02 | Does every verifier implement its declared target semantics? | Sequential vs chain vs tree; BF16 then existing quantization; reorder/append masked siblings; reject/accept across cache boundaries | Output/logit differences, first divergent layer, cache rollback/commit correctness; require explicit exactness or a declared quality contract |
| X03 | What drives acceptance and wasted work? | Same target and prompts; fixed chain k=1,4,8,16; EAGLE anchor N24/D5/K6 and one smaller/larger neighbor | Accepted-length CDF, first mismatch, root/depth/rank, unused rows, EOS truncation, per-category and repetition effects |
| X04 | Which layers and operators can be quantized? | One layer at a time, draft and target studied separately; BF16/8-bit/4-bit; prioritize QK, V/output and FFN groups | Quality, NLL/KL, argmax agreement, contiguous acceptance, scale statistics, latency/bytes; identify marginal benefit per quality cost |
| X05 | Which matrix shapes fit each execution engine? | Actual projection shapes; row counts 1,2,4,8,16,24,32,60,64,65,96; same layout/precision | Useful MAC utilization, padded operations, weight loads, fill/drain, spills, stalls, critical-path cycles; locate dispatch knees |
| X06 | Does shared-load multi-vector GEMV help? | M=1,2,4,8 ready vectors; independent GEMV vs shared-load MVU vs GEMM; identical weights/output and fixed-resource comparison | DRAM/SRAM reads, broadcasts, accumulator/input costs, cycles and energy model; proceed only if reuse yields end-to-end benefit |
| X07 | How do KV precision and context change the bottleneck? | BF16/KV8/KV4; K-only/V-only diagnostics; C=128,1024,4096 initially; grow S explicitly | Quality, accepted length, cache capacity, attention bytes, dequant/fold/commit costs; identify weight-to-KV transition |
| X08 | How does request batching compete with speculation for reuse? | B=1,4,16 initially; same token budget/quality; three decoding methods at fixed C | Aggregate throughput, per-request latency/p95, ready rows, scheduler overhead, memory footprint; compare under an SLO |
| X09 | Which architectural resources change the winner? | Three coherent configurations below; selected algorithms/precision only; isolated 0.5×/2× perturbations around anchors | Sensitivity to matrix/MVU throughput, DRAM/SRAM BW and capacity; rule out capacity-driven invalid points |
| X10 | Can a compact model choose well without running everywhere? | Fit on calibration shapes/workloads; withhold hardware/context/batch combinations; compare random selection and simple roofline policy | Ranking agreement, top-choice regret, prediction error, number of expensive evaluations, runtime of search |
| X11 | Which intervention deserves a paper contribution? | Best-supported scheduling, algorithm or hardware change; matched existing baseline; fresh final test | End-to-end gain, quality, robustness and incremental cost; include negative regimes and ablations |

X01–X06 are the first research block. X07–X10 should build on them; do not run all listed values as a Cartesian product.

### X01–X02: establish correctness and timing validity

The current quantized EAGLE oracle result cannot be used as a deployed speedup. Reproduce the known masked-sibling failure with a small saved case; identify the scale axis and the first changed tensor. Test candidate fixes such as token-local scale grouping or canonical branch/chunk state. A changed quantization rule defines a new target numerical contract and must have its quality evaluated.

For exact greedy decoding, compare against the declared sequential implementation. For stochastic decoding, validate the implemented acceptance/rejection probabilities and sampled distribution, rather than demanding identical strings under different RNG consumption. Separate mathematical sampling correctness from floating-point reproducibility.

Exercise cache boundaries at C mod residual = 0,1,residual−2,residual−1; complete acceptance, partial acceptance, immediate rejection and final EOS. Test physical tree-node reorderings with unchanged logical ancestry. Every accepted branch must produce the same committed KV representation as its declared sequential reference. Record whether failures originate in token scales, rotary positions, masks, gather/scatter, or cache folding.

Validate kernel timing with C++/SystemC or RTL at the level available. Include DRAM latency, on-chip stalls and controller work. A compiler-generated file or shape-consistent cost graph does not prove deployability. If RTL is unavailable, label the result as model-based and calibrate every component that can be measured.

### X03: explain why ordinary SD and EAGLE fail

A mean accepted length is insufficient. Save the distribution P(A≥j), plus conditional agreement at each depth. For chain SD, distinguish an intrinsically wrong next token from long requested drafts that are mostly discarded. For EAGLE, distinguish:

- the desired token absent from candidates;
- the token present but excluded by score/topology budget;
- correct candidates beneath a wrong parent;
- a too-short tree or frontier;
- a numerical verifier disagreement;
- EOS or residual-boundary clipping.

The existing October replay is faithful for only 87.5% of saved rounds. Use faithful rounds for detailed branch attribution and report the excluded population. New collection should save exact proposal tensors, masks, scores, features and runtime versions so replay fidelity can be checked.

Vary N, D and K separately around an anchor. At fixed N, a deeper or wider search may cost more serial drafter calls; at fixed D/K, N changes verification cost. Compare useful tokens per round **and** per modeled/measured millisecond. Larger trees are attractive only if their extra useful tokens exceed their extra work.

### X04: layer quantization without conflating quality and acceptance

Start with a single-layer substitution screen over all decoder layers: keep the rest of the model fixed, quantize one layer, and measure change. Then split the most sensitive layers into attention projections, FFN projections, and cache-producing K/V paths. The prior 160M block-32 W4A4/W4A8 study is a mechanism probe; it does not identify the best NVFP4 allocation for an 8B model.

Use two distinct experiments:

| Experiment | Fixed | Changed | Primary outcome |
| --- | --- | --- | --- |
| Draft precision sensitivity | Target reference and target quality | Draft weights/activations by layer | Expected accepted prefix and actual draft/round time |
| Target precision sensitivity | Dataset and full-precision quality reference | Target weights/activations/KV by layer | Task quality/NLL, then acceptance of the chosen draft against that target |
| Joint allocation | A fixed quality budget and hardware | Selected draft/target layer combinations | Time per committed token at the same quality constraint |

For each layer l, record delta-quality, delta-accepted-tokens, delta-bytes and delta-latency. Rank candidate changes using Pareto dominance rather than “accuracy per bit” alone. After individual substitutions, test selected pairs and the combined allocation; isolated-layer effects need not add linearly. Train/calibrate scales on a separate set.

NVFP4 uses E2M1 values, 16-value blocks, FP8 E4M3 block scales and a tensor-level scale in the described NVIDIA implementation. This differs from the repository’s NF4 codebook/block-64 path and block-32 diagnostic quantizer. Validate conversion, saturation, accumulation and packing before borrowing a four-bit cost. Native NVFP4 comparisons require compatible hardware; an A100 can host numerical emulation but cannot serve as a native Blackwell NVFP4 performance measurement. [NVIDIA format description](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/)

### X05–X06: mapping and multi-vector reuse

Use the actual rectangular operators, not only square GEMMs: 4096→4096, 4096→1024, 4096→14336, 14336→4096, and 4096→128256; include smaller drafter shapes. Microbenchmarks should retain realistic quantization, local buffer capacity and output materialization.

For shared-load GEMV, distinguish three sources of ready rows: independent batch requests, tree siblings, and forecast/speculative rows. Record whether the rows share weights, masks and quantizer groups. Consecutive autoregressive tokens are dependent; speculative branches also have sequential depth barriers.

Run both (a) a schedule-only experiment on fixed resources and (b) a hardware-resource experiment. For eight MVU lanes, account for eight sets of accumulators/input paths and the cost of distributing common weights. Compare equal MAC budget and equal feasible SRAM/port budget, then report the actual area/energy estimate separately. Extra lanes are not a free intervention.

A successful microbenchmark must survive integration: add selection, cache maintenance, spills and command costs, then compare committed-token latency. If a larger array is idle because rows are unavailable, a smarter schedule cannot create independent work by itself. If rows exist but a compiler rule prevents reuse, fix dispatch/tiling before proposing new silicon.

### X07–X08: context, KV and batching

Keep C and S separate. First compare equal live context with equal allocated capacity, then test capacity bucketing or active-prefix kernels as a distinct scheduling intervention. Extending to C=4096 requires increasing S beyond the present 2048-slot testbench and validating positions/masks; it is not just changing a plot label.

For KV4/KV8, record K/V grouping, scale overhead, residual length, dequantization and writes. Include K-only and V-only precision changes on sensitivity-selected cases. Measure persistent-cache accuracy and branch commit correctness. Weight-only quantization can move the bottleneck toward KV traffic; test that transition rather than assuming it.

Batching changes both the effective matrix rows and memory footprint. Start with synchronized equal-length batches to isolate the mapping. Follow with variable-length/continuous-batching workloads, a fixed arrival trace and explicit p95 latency target. Charge queueing, padding, per-request state and scheduler costs. Include B=1 on the server as an attribution point, then evaluate realistic batched serving before drawing conclusions about GPU utilization.

## Three representative hardware points, then local sensitivity

The following are **provisional model configurations**, not product specifications or area-equivalent chips. They make the scale study concrete. Reconcile the small point with HLS first; replace medium/large values with a documented product or feasible implementation when making hardware claims.

| Parameter | Small: Sphinx anchor | Medium: mobile-class study proxy | Large: server study proxy |
| --- | ---: | ---: | ---: |
| Matrix organization | 1 × 64×64 | 4 × 64×64 | 8 × 128×128 |
| Clock for normalized model | 1 GHz | 1 GHz | 1 GHz |
| Nominal arithmetic, 2 ops/MAC | 8.192 TOPS | 32.768 TOPS | 262.144 TOPS |
| MVU width baseline | 128 | 256 | 1024 |
| General scratchpad | 2 MiB | 8 MiB | 32 MiB |
| DRAM BW | 64 GB/s | 128 GB/s | 1024 GB/s |
| DRAM capacity | 16 GB (existing model assumption) | 16 GB | 64 GB |
| Provisional scratchpad ports | 16 × 128 B/cycle | 32 × 128 B/cycle | 64 × 128 B/cycle |
| Primary workload | B=1 | B=1,4 | B=1,4,16; extend to saturation if capacity/SLO allow |

The medium point is an abstract mobile-class accelerator study, not a claim about a particular phone’s SRAM or memory system. The large point is a systolic-array proxy, not a Trainium simulator. Peak rates above assume the same per-MAC operation model; formats with different native throughput need different rates. Independent units require a scheduler and interconnect model, not merely a scaled PE count.

For local sensitivities, perturb one resource at a time around each point while holding other constraints fixed. For product comparisons, choose an actual SKU/core count and record dense throughput at the **same supported precision**, HBM capacity/bandwidth, on-chip storage, interconnect, and power boundary. Separate iso-resource modeling from native-product measurements.

A Trainium2/NeuronCore-v3 reference is useful because it documents a tensor engine and software-managed SRAM alongside other engines. Its 28 MB SRAM per core and stated 79 BF16 TFLOPS per core are concrete architectural anchors; they do not specify this study’s hypothetical NVFP4 behavior. Aggregate per-core resources consistently with device memory and core count. [AWS architecture documentation](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/neuron-core-v3.html)

For GPUs, use an optimized serving implementation and native supported precision, then separately emulate the desired numerical contract if necessary. Report both native-platform results and a controlled matched-resource analysis. “Same TOPS” alone cannot match SIMD/vector throughput, memory behavior, occupancy, or software-managed scheduling.

## Reduce the search space deliberately

1. **Feasibility pruning:** reject unsupported precision, incorrect verification, memory overflow and impossible tile/port requirements.
2. **Kernel anchor model:** measure/compile representative rows and actual model projection shapes; refine around padding, engine-dispatch and spill knees.
3. **Acceptance model:** collect trained-checkpoint traces on a small calibration set; condition on algorithm, draft precision, context, category and recent acceptance. Never infer acceptance from random-weight graphs.
4. **Candidate selection:** keep Pareto-efficient layer allocations and 2–3 chain/tree configurations per regime.
5. **Interaction screen:** use a covering design for precision×context, method×batch, method×architecture and weight×KV precision. Add points near observed crossovers rather than sweeping every combination.
6. **Held-out validation:** evaluate the predicted winner and nearest alternatives on withheld hardware/workload combinations. Report selection regret relative to an exhaustive small validation subset.

Use a simple analytical model and random/space-filling selection as baselines for the DSE tool. Report both prediction error and decision quality: a low average latency error can still select the wrong algorithm near a crossover.

## Figures that answer the research questions

| Figure | Axes / panels | What it should establish | Existing starting point |
| --- | --- | --- | --- |
| F1. Decode regime map | Batch × context; color best valid method; separate hardware/precision panels | Where sequential, chain and tree decoding win | New matched study; old rates are incompatible |
| F2. Round and kernel breakdown | Algorithm/shape on x; critical-path ms and bytes by phase | Memory, compute, utilization, or control bottleneck | September 29 profiles and efficiency audit |
| F3. Accepted-prefix survival | Depth j vs P(A≥j), plus mismatch-reason bars | Why added proposals fail | October standard/EAGLE audits and branch replay |
| F4. Layer sensitivity | Layer/operator vs quality loss and latency/acceptance change | Which precision assignments are worth testing jointly | 160M layer diagnostic as methodology only |
| F5. GEMV/GEMM crossover | Ready rows M vs cycles; separate bytes/utilization panels | Whether shared-load MVU or array reuse helps | Existing N sweep plus new HLS counters |
| F6. KV crossover | Context vs weight/KV/activation traffic and time | How KV4/8 moves the bottleneck | Existing context/active-cache probes, corrected traffic attribution |
| F7. Resource sensitivities | Normalized resource vs latency; small/medium/large | Which hardware changes matter and where returns saturate | September 23/29 interventions |
| F8. Quality–latency frontier | Quality loss vs time/token, labeled precision/method | Joint benefit at comparable output quality | Requires matched trained-model runs |
| F9. DSE efficiency | Expensive evaluations vs regret; held-out regimes | Whether the tool avoids running everything everywhere | New DSE validation |

Keep measured latency, compiler predictions and ideal roofline bounds visually distinct. Use paired-prompt intervals and show individual workload variation where a small mean improvement is within noise.

## Minimal saved output contract

Suggested directory for a future run: `experiments/<date>/<run_id>/`. This is a proposal, not a claim that these new experiments have run.

```json
{
  "run_id": "X06_shared_load_M4_example",
  "status": "planned",
  "evidence_type": "systemc_kernel_measurement",
  "control_run_id": "X06_independent_gemv_M4_example",
  "source_hashes": {},
  "model_revision": null,
  "workload": {"batch": 1, "ready_rows": 4, "context": 1024, "cache_slots": 2048},
  "precision": {"weights": "explicit_format_required", "activations": "explicit_format_required", "kv": "bf16"},
  "hardware_manifest": "hardware.json",
  "quality_contract": "numerics.json",
  "artifacts": {"rounds": "rounds.jsonl", "kernels": "kernels.csv", "summary": "summary.json"}
}
```

A round record should include requested and actual draft length, physical verification rows, D/K, candidate scores, accepted tokens, committed tokens, first failure reason, prefix/allocated length, cache state changes, engine choices and phase times. A kernel record should include logical/padded shape, dtype and scale axes, tile loops, engine, bytes by memory level, critical-path cycles and measured/model provenance.

## A first working week

- **Day 1:** reconcile the hardware manifest, compiler snapshot and one linear operator with the HLS controllers.
- **Day 2:** reproduce the numerical tree failure and establish a correct BF16 baseline; document the quantized contract to test.
- **Day 3:** collect matched chain/EAGLE acceptance traces and inspect failure categories; start the draft-layer sensitivity screen.
- **Day 4:** run shape/dispatch anchors and shared-load GEMV microbenchmarks at M=1,2,4,8.
- **Day 5:** assemble the first four plots, reconcile unexplained timing/traffic, and choose the next interaction screen.

These are milestones, not a promise that HLS/RTL setup or full-model quality evaluation will finish in five days. The cutoff deliverable is a verified mapping and bottleneck explanation for Sphinx, plus a reproducible experiment selection—not a premature hardware speedup claim.

