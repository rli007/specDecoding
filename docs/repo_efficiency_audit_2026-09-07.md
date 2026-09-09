Repository efficiency audit — September 7, 2026

**There is useful headroom, particularly in attention over unused cache slots and unnecessary sequential drafting. There is no evidence of an easy 2× gain from changing buffer or vector-width flags.** The most consequential unresolved assumption is that the quantized verifier's arithmetic, cache updates, and modeled operations can execute correctly on Sphinx.

This review covers the decoder families, current search and cost tools, hardware mappings, experiment runners, and saved campaigns. It adds **14 local compiler schedule probes**, trace accounting, and sensitivity calculations. **New Modal spend: $0.** Existing campaign results and decoder behavior are unchanged. These are analytical schedules, not measured Sphinx execution.

Reproducible evidence: [analysis.json](../voyager_out/repo_efficiency_20260907/analysis.json), [probe runner](../tools/profile_repo_efficiency.py), [accounting script](../tools/report_repo_efficiency.py), and [artifact hashes](../voyager_out/repo_efficiency_20260907/manifest.json). Run `python tools/report_repo_efficiency.py` to rebuild the audit metrics from saved data.

**Current parameters and their implications**

| Parameter | Latest campaigns | Assessment |
|---|---|---|
| Target / workload | Llama-2-7B base; Llama-3.1-8B base; separate EAGLE-3 8B-Instruct setup | These are separate comparisons, not one leaderboard. |
| DRAM | 32 GB/s, 100 ns, 16 GB | Keep the user-approved bandwidth. Capacity is not the main bottleneck. Latency and capacity remain modeling assumptions. |
| Scratchpad | 1.75 MiB, 16 banks, 32 B bank width | N17 probes occupy all 1,835,008 bytes. Double buffering is already enabled and consumes physical capacity. |
| Matrix / clock | 64×64, 1 GHz | 4,096 MAC/cycle, or 8.192 TOPS for the stated INT6 matrix datapath. |
| Vector width | Unset, resolving to 64 | Hardware notes state a 128-wide MVU. Voyager uses this field for GEMV **and** other vector operations, not a separately modeled MVU. |
| Matrix buffers | Input/weight/accumulator = 1024/1024/1024 elements; accumulator double buffering off | Different from the older, provisional slide mapping of 512/1152/512 with double buffering. Neither mapping should silently replace the other. |
| Attention context / allocation | Cost context 1024; static main cache 2048 slots | The attention graphs process the allocated span, including masked unused positions. This is measurable avoidable work. |
| Standard-SD cache | KIVI 2-bit main cache, 128-position BF16 residual | Main attention is INT6; **residual attention matmuls remain BF16**. “INT6 attention” alone is an incomplete description. |
| EAGLE-3 cache | BF16 full cache, uniformly INT6 attention operands | Different arithmetic from standard SD. Its full quantized tree currently fails output equivalence. |
| Linear formats | Target NF4 weights/activations, INT6 head input; selected drafts NF4 weights/INT6 activations | 64-element scale blocks with FP8 E5M3 scales. Norm and softmax outputs are BF16. |

The older [shared helper](../tools/voyager_common.py) still supplies 64 GB/s, 2 MiB, vector width 128 and provisional slide buffers. The latest profilers bypass it. Parts of [the hardware document](sphinx_hardware_parameters.md) also describe an even older helper configuration. A single explicit configuration object and per-run assertions would prevent accidental gains from configuration drift. The approved 32 GB/s and 1.75 MiB remain the baseline for this audit.

**1. Strongest demonstrated opportunity: stop processing unused cache slots**

At context 1024, an allocation of 1152 slots still holds the prefix plus every tested verification block. Changing only the span gives:

| Graph / verification positions | 2048-slot cost | 1152-slot cost | Verifier time reduction |
|---|---:|---:|---:|
| 7B native KIVI, N17 | 166.47 ms | 148.41 ms | 10.8% |
| 8B native KIVI, N1 | 149.53 ms | 141.34 ms | 5.5% |
| 8B native KIVI, N17 | 172.65 ms | 157.41 ms | 8.8% |
| 8B native KIVI, N33 | 197.41 ms | 174.05 ms | 11.8% |
| EAGLE target, N24 | 166.20 ms | 152.66 ms | 8.2% |

These costs extrapolate a decoder layer to 32 layers, retaining the final norm/head once. The 8B N17 control reproduces the saved baseline exactly. The earlier one-versus-two-layer checks agree to about 0.0002 ms in the full-model extrapolation; that supports this particular extrapolation, not full-device validation.

Implement this as **attention spans chosen from context buckets while keeping the full backing cache**. A 1152-slot allocation cannot support an entire growing request. Bucket boundaries must preserve quantization groups, cache positions, masks and verified-path commits. Validate outputs before changing acceptance estimates. The probes demonstrate the benefit of smaller spans, not a completed implementation of dynamic views into a larger allocation.

For scale, substituting the measured N24 cost into the frozen EAGLE traces, with acceptance and every other cost unchanged, gives **20.24 → 21.62 tok/s (+6.8%)**. This is conditional arithmetic, not a validated new EAGLE result. Standard SD also spends time drafting, so its total gain is smaller than the target-only percentages above. Do not stack these gains with other cache ablations as if they were independent.

**2. A missed standard-SD direction: stop drafting within the chain**

`choose_budget()` currently uses the first token's confidence or recent acceptance to select a budget **before** the draft starts. It does not reconsider after each subsequently generated token. That leaves an inexpensive, relevant direction beyond the already extensive fixed-budget and tree searches.

| Frozen policy | Current tok/s | Draft fraction of time | Guesses generated after the first mismatch | Hindsight truncation tok/s |
|---|---:|---:|---:|---:|
| 7B + JackFram-160M, heuristic 4–32 | 35.32 | 23.9% | 2,244 / 7,086 selected guesses | 40.00 |
| 8B + Llama-3.2-1B, recent 4/12 | 16.56 | 51.4% | 1,054 / 5,656 selected guesses | 18.94 |

The hindsight calculation keeps the original accepted blocks but knows the rejection point in advance, shortens verification, and reprices draft catch-up. It is **not executable**, and it is **not a global upper bound** on a different policy. It shows roughly 13–14% headroom from shortening today's steps perfectly. A learned or confidence-based stopping rule can recover only some of it.

Start with a few thresholds evaluated after every generated token, including the option to verify immediately. Optimize expected additional committed tokens per added millisecond; draft confidence is a feature, not an acceptance probability. Calibrate on tuning prefixes and evaluate on fresh questions. This approach is also implemented in [Hugging Face's dynamic speculation lookahead](https://huggingface.co/blog/dynamic_speculation_lookahead).

Our saved true-prefix confidences suffice to screen some cases, but they do not describe confidence on wrong continuations. Final pricing needs actual off-path draft rollouts. Do not read later true-prefix confidence after a mismatch and call that an executable policy.

**3. Cheaper drafting matters most for standard SD on 8B**

| Setup | Target share | Neural draft share | Throughput if draft time halves, acceptance fixed |
|---|---:|---:|---:|
| 7B standard SD | 76.1% | 23.9% | 35.32 → 40.11 tok/s, +13.6% |
| 8B standard SD | 48.6% | 51.4% | 16.56 → 22.28 tok/s, +34.6% |
| EAGLE-3 N24/D5/K6 | 78.4% | 20.5% | About +11.4% |

EAGLE's remaining roughly 1.1% is the transfer/controller allowance. These are Amdahl sensitivities, not achievable gains established by this audit.

For standard 8B, distilling a smaller drafter against the **deployed quantized target** has substantially more potential than another broad shape sweep. A public smaller checkpoint losing the previous screen does not rule out a better trained small drafter. For EAGLE, quantization-aware training against its actual target feature streams is a distinct direction, after fixing verifier arithmetic.

Parallel block drafting is the larger architectural alternative. [DFlash](https://arxiv.org/abs/2602.06036) replaces sequential draft expansion with parallel block prediction. That directly addresses the repeated weight reads we pay for each draft round. It requires a matched trained adapter, separate quantized acceptance measurements, and Sphinx lowering checks; published GPU speedups are not estimates for our hardware.

**4. The cache graph needs attention; simply disabling KIVI does not help**

A controlled 8B N17 comparison gives:

| Cache / attention graph | Cost |
|---|---:|
| Split KIVI main + BF16 residual | 172.65 ms |
| Same split graph, BF16 cache, KIVI disabled | 174.17 ms |
| Full BF16 cache, no split, uniformly INT6 attention | 161.19 ms |

Removing KIVI alone slightly hurts. The faster third row changes both graph structure and residual attention precision. It cannot justify the conclusion that “2-bit KV is slower” or be substituted into the numerically different standard-SD run.

Worth investigating: reduce score/intermediate writes; fuse compatible cache decode and attention operations; reuse GQA K/V across query heads; and limit the residual attention span to live positions. Preserve separate scale groups for speculative values. The main/residual split provides numerical isolation, so removing it without a replacement is incorrect. [KIVI's asymmetric cache quantization](https://arxiv.org/abs/2402.02750) is relevant background, but our INT6 re-encoding and speculative commit semantics need their own validation.

**5. What the hardware probes ruled out at the tested point**

At 8B N17, vector width 128 changes 172.649282 ms to 172.649826 ms. Enabling accumulator double buffering gives 172.774259 ms; using the provisional slide buffers gives the same cost. These are essentially ties with a small tiling regression, not useful throughput gains. Other shapes may differ.

The current vector/GEMV estimator limits operand throughput using `config.bytes_per_cycle`, derived from DRAM bandwidth. Increasing lanes alone therefore does not provide more modeled bandwidth. The mapping of Sphinx's separate MVU/vector hardware still deserves reconciliation, but a width flag does not establish an extra usable 2×.

There is also little idle-time headroom for an overlap-only optimization. The 8B N17 one-layer-plus-head schedule marks DRAM busy 95.5% of its duration and at least one engine busy throughout. Busy time includes stalls and transfer latency; it is not useful arithmetic utilization. Extrapolated payload throughput is **27.52 GB/s of 32 GB/s**. Merely moving the same bytes at the peak rate would lower 172.65 ms only to a 148.45 ms payload floor, even assuming all other overhead disappears. Reducing bytes can go beyond that floor; scheduling the same traffic cannot.

An even more optimistic weight-only floor is approximately **106.46 ms per 7B pass** and **120.92 ms per 8B pass**: all dense layer/head weights once, at NF4 plus 8-bit scales per 64 values, with no cache, activation, or launch costs. This explains why faster matrix arithmetic alone is insufficient. The 8B target head occupies about 8.77 ms of N17's 172.65 ms; even deleting it entirely would save only about 5.1% of target time.

**Important faulty assumptions and missing validation**

- **Quantized tree output equivalence is unresolved.** EAGLE's six actual quantized tree checks all diverged from sequential greedy output. A masked value can change another value's INT6 scale when they share a token-axis quantization block. Current EAGLE rates are conditional oracle projections. Standard SD validates actual draft rollout agreement, but does not establish equivalence of the compiled batched target verifier, rollback and folds.
- **A schedule report is not proof of hardware support.** Current profilers transform, bufferize, plan memory and call `report()`. They do not demonstrate the full decoder running on Sphinx. The native KIVI schedule contains BF16 residual attention GEMMs, and the generic cost model prices matrix work against the configured array. The hardware document states an INT6 matrix datapath. Confirm the BF16 execution/lowering route and its real throughput; do not assume the INT6 peak applies to every profiled datatype.
- **Fold-aware budgets are not fold-aware timing.** New N1 probes at context 1151 (a fold boundary), 1152, and the saved context 1024 all report exactly 149.525145 ms and identical traffic. The reporter receives fake tensor values; `shape_prop.run_op()` substitutes zero for scalar reads from fake tensors. Consequently these probes do not establish the data-dependent fold cost. Add explicit runtime-control bindings or separate forced fold/non-fold schedules, and weight them by actual trace events. No fold-time correction is invented here.
- **Context and workload change the result.** Replaying only the first 128 output tokens of the same standard-SD turns lowers 7B from 35.32 to **22.53 tok/s**, and 8B from 16.56 to **13.80 tok/s**, still at fixed modeled context 1024. Long repetitive base-model tails materially favor speculation. Five writing questions are not a general workload; EAGLE's six held-out questions also cannot establish a robust 2.3% improvement.
- **Full request costs remain incomplete.** Initial prefill is excluded. Standard-chain pricing sums target and draft time, whereas tree/EAGLE pricing also includes transfer/controller allowances. Variable contexts, real control execution and cache-fold events need consistent accounting. EAGLE's 0→10 µs controller allowance changes N24 by about 1%; this is smaller than its cache opportunity, but still matters for close rankings.

**Repo paths that affect real runtime, separate from projected throughput**

| Area | Current state | Useful action |
|---|---|---|
| `decoders/stripped_down_llama_assisted_decoder.py` | Assistant cache starts over each step; target verifier explicitly prefills the prefix again | Implement persistent caches, rollback and carried logits before treating this entry point as a throughput implementation. The newer cost models already assume cache reuse, so fixing it does not automatically raise their projections. |
| N-gram lookup | Existing standalone/hybrid paths and older favorable 7B results | Re-evaluate against current quantized traces, pricing assistant catch-up when leaving lookup. Historical 53 tok/s is not a matched current result. |
| Standard tree search | 2,139 candidates; useful narrow hybrids, no reliable held-out win over chain for the selected policies | Keep as a control; prioritize stopping rules and cache work before another large blind shape search. |
| EAGLE-3 | 58 quantized policies; selected 24/5/6; early stopping already screened | Preserve the selection as a candidate. Correct and validate the target verifier before further fine tuning. |
| Medusa / EAGLE-1 | Useful separate decoder and older checkpoint experiments | Reprice and measure on a matching target before ranking against the latest base/Instruct results. |
| Sparse/outlier unit | Current winning dense qconfigs do not use it | This is principally an accuracy-recovery path, with extra sparse traffic. Evaluate whether better agreement pays for its cost; idle sparse hardware is not free dense throughput. |
| Provenance / runners | Campaign-specific assumptions coexist with older defaults; many new tools/results remain untracked | Consolidate explicit configurations and artifact manifests, pin code and model revisions, and retain failed fidelity checks alongside throughput. Existing replay/cached-result workflows already reduce cloud spend. |

**Other slack, with limits**

The target boundary guard forces some short or ordinary decoding steps near each 128-token fold. A replay removing only that guard, holding numerics fixed, gives **35.32 → 36.90 tok/s for 7B (+4.5%)** and **16.56 → 16.75 for 8B (+1.2%)**. A transactional speculative cache could recover part of this, but it needs safe commit/fold behavior and updated costs. It is a secondary opportunity, not permission to remove the guard now.

If the objective expands to **aggregate throughput across concurrent requests**, batching is a substantial separate direction: useful tokens from different requests can share weight reads without depending on speculative acceptance. Current entry points largely enforce batch size one. This changes per-request latency, memory use and the benchmark objective, so report aggregate tok/s separately. Simultaneously drafting and verifying on one chip cannot overlap their shared DRAM traffic for free.

**Recommended order**

1. Establish a small numerically correct quantized verifier and verified-path commit/fold contract; confirm the BF16 residual execution route. Include rejection, branching, fold boundaries, and larger masked values in the checks.
2. Implement context-bucketed attention spans. The 5–12% target-cost reductions are the strongest new measured direction here. Re-measure acceptance and both normal/fold costs.
3. Test a small set of token-by-token standard-SD stopping rules. Collect actual off-path confidence only where the screen cannot answer the question, then validate on fresh questions.
4. Revisit selective lookup with complete catch-up accounting, and optimize attention intermediates/GQA reuse using the saved schedules.
5. For larger gains on 8B, invest in a cheaper matched drafter or parallel block drafting. Consider request batching if aggregate throughput is the desired metric.

No decoder has been promoted or altered by this audit. The numerical savings above identify work to implement and validate; they are not revised headline throughput claims.
