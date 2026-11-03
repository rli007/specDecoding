# DSE vision and roadmap

November 3, 2026 · Proposed direction and execution plan

**The destination: explain the tradeoffs, then recommend configurations.** Given a model, workload, hardware configuration, and quality budget, the framework should identify an efficient decoding configuration, explain why it works, and show which hardware changes would improve it.

The Sphinx study is the first complete example of this capability. The broader destination includes precision allocation, execution mapping, and hardware design across a defined family of accelerators.

## 1. What the finished framework should do

It should answer three connected questions:

| Question | Useful answer |
| --- | --- |
| **What should I run on this hardware?** | Sequential decoding, chain SD, or tree SD; draft/tree settings; supported precisions; execution mapping. Include sequential decoding in every comparison. |
| **Why is that the right choice?** | A breakdown connecting useful output to drafting, verification, internal weight delivery, memory traffic, and state/control costs. Identify the resource or dependency limiting improvement. |
| **What should I change?** | Compare a larger tree, a different precision assignment, a schedule change, and an additional hardware resource. State the expected benefit, resource cost, and evidence needed to trust it. |

For example, a researcher could ask: “For Llama-3.1-8B-Instruct at batch one and this context length, under my quality and memory limits, what should Sphinx run? Would wider weight delivery change the answer?” The output should contain:

- A recommended configuration and its closest alternatives.
- Predicted time per committed token, memory use, and measured quality relative to the declared reference.
- The reason for the ranking, including how many proposals become useful output.
- Sensitivity to selected hardware changes, with each configuration retuned after the change.
- Uncertainty and evidence labels; when the ranking is unresolved, the next experiment needed to resolve it.

This example specifies the desired output; it is not a finding about which configuration wins.

There are two uses of the same model. **Deployment tuning** holds hardware fixed and chooses software settings. **Hardware exploration** compares feasible hardware candidates, finding the best software settings for each under explicit resource budgets. Matching weight bandwidth alone does not establish equal area or energy.

## 2. The central research idea

Connect **how much useful output a configuration produces** with **what its actual execution costs**. Acceptance alone cannot choose a configuration; tensor cost alone cannot either.

For the first, batch-one version:

```text
time per committed token = total decode elapsed time / total committed tokens
```

Count drafting, verification, carry/catch-up, cache maintenance, selection, and control. Account for overlapping work through its dependencies. Aggregate total time and total tokens rather than averaging per-round ratios. Report prefill separately.

Two explanations should meet in every result:

- **Useful-output explanation:** where proposals succeed, where they fail, and whether additional depth or width earns more committed tokens.
- **Execution explanation:** which operations run, on which engine, with what data movement, padding, stalls, and serial dependencies.

The current weight-delivery hypothesis is a strong starting point to test. The framework must also explain the result if recalibration changes that hypothesis or if attention, drafting, or control becomes dominant.

Target quality and draft acceptance remain separate. Changing target precision changes the numerical reference and requires quality evaluation. Changing draft precision changes proposal cost and agreement with that reference. Every decoding-method comparison fixes its target numerical contract.

## 3. A small first version with a clear boundary

| Dimension | First working version | Add after it works |
| --- | --- | --- |
| Model | One pinned Llama-3.1-8B-Instruct target and compatible trained drafters | A second model family to test transfer |
| Workload | Batch one, greedy decoding, one fixed context/length policy, separate development and final prompts | Long contexts, multiple request batches, serving latency constraints |
| Methods | Sequential, conventional chain SD, EAGLE-3 tree SD | Additional methods only when they test a new mechanism |
| Precision | BF16 reference; existing NF4/INT6 path when its numerical and cost contracts pass | Precision by role, then selected layer groups; KV precision and other validated formats |
| Hardware | One explicit Sphinx configuration, with unresolved parameters represented as alternative assumptions | Controlled resource perturbations, then additional coherent hardware configurations |
| Selection | A small enumerated candidate set and an interpretable selector | Broader search and, if justified, runtime adaptation |

Start with a scriptable evaluator and readable reports. Existing collection and profiling scripts already supply much of the machinery.

The minimum implementation has five parts:

1. **Experiment specification:** model revisions, workload, numerical rules, hardware, and candidate settings.
2. **Behavior measurements:** proposals, accepted/committed tokens, quality, and exactness checks.
3. **Execution costs:** actual shapes, schedules, and component costs with calibration coverage.
4. **Common evaluator:** joins compatible measurements and costs into one result per configuration.
5. **Selector and report:** ranks valid candidates, explains tradeoffs, and requests more evidence near uncertain choices.

Reuse behavior traces across hardware settings only when the numerical execution and proposal policy remain equivalent. Changes to target/draft precision, context, or proposal construction can require new traces. Evidence type belongs to each quantity: a result can combine measured acceptance with modeled latency; oracle replay needs its own label.

## 4. Six milestones

Each milestone ends in something small enough to inspect in one meeting.

### 1 — Establish a reference we can trust

**Question:** Are we comparing the same system, and do we understand what the numbers mean?

Freeze the model, workload splits, hardware assumptions, compiler identity, and numerical rules. Reproduce a few historical canaries before updating the compiler. Check representative single-row and multi-row target and drafter paths against available calibration evidence. Compare the acceptance quantizer with the compiler's actual grouping, rounding, and scale rules before attributing divergence to hardware.

**Deliverable:** one reference manifest, a compact cost/calibration table, and a numerical-validity report.

**Done when:** repeated anchor runs are reproducible; changes from historical estimates are explained; every important cost is either supported or explicitly bounded. BF16 provides the initial valid decoding reference. Quantized packed verification enters the recommendation set only after its declared contract passes.

**If blocked:** preserve an uncertainty band for uncalibrated hardware paths. Timebox the quantizer diagnosis; BF16 work continues while quantized acceptance remains labeled oracle replay or unresolved.

### 2 — Explain one complete comparison

**Question:** At this one setting, where does each method spend time and gain useful tokens?

Use the same target and prompts for sequential decoding, a small chain-length screen, and a small tree screen. Collect acceptance distributions and physical work counts. Join them with full-round costs, including carry and state/control work. Use actual committed counts at EOS and the output cap.

**Deliverable:** one comparison table, one phase breakdown, and one accepted-length plot.

**Done when:** each method's time per committed token can be traced to its inputs, and the ranking has an explanation. Unmeasured overhead must be bounded; if that bound changes the winner, resolving it becomes the next task.

This is the first useful version of the framework, even before automated search.

### 3 — Find where the decision changes

**Question:** Which interactions actually change the best configuration?

Vary speculation size, supported precision, DRAM bandwidth, and internal weight delivery around the reference. Use small screens to identify transitions, then targeted combinations near those transitions. Follow with selected array/engine changes when the cost model supports them. Reuse compatible acceptance measurements.

**Deliverable:** a small decision map: best valid configuration, underlying bottleneck, and uncertainty for each setting.

**Done when:** meaningful changes in ranking are reproduced, or the evidence supports a stable default over the tested range. Explain the mechanism and check the closest alternative. A stable winner is a useful result; it reduces the case for a complicated selector.

### 4 — Choose well with fewer expensive evaluations

**Question:** Can the framework recover good choices without evaluating everything?

Build the simplest selector that the decision map supports: prune invalid configurations, use calibrated costs and acceptance estimates to rank candidates, then spend additional evaluations on uncertain competitors. Keep a small fully evaluated space as the reference. Hold out both prompts and combinations of hardware/workload settings.

Compare against a fixed default, a simple bytes/operations cost model, and random candidate selection at equal evaluation budgets. Count calibration, numerical collection, and compiler work; report initial setup cost separately from reuse across later queries.

**Deliverable:** selected-configuration performance gap versus evaluation cost, with held-out results and failures.

**Done when:** the selector meets a predeclared decision-quality target or the report identifies where a simpler baseline is sufficient. A proposed target is within **5% of the best enumerated valid configuration on at least 90% of held-out settings**, using **at most 25% of the candidate evaluations**. These are design goals, not results; freeze them before final testing, report worst-case gaps, and include calibration cost and uncertainty alongside them.

This milestone establishes the DSE contribution. The claim is bounded by the evaluated candidate space and the validity of the cost model.

### 5 — Use the diagnosis to improve a design

**Question:** Which change buys the most useful performance under a defensible resource budget?

Choose one intervention supported by the map: weight-feed changes, shared-load multi-vector execution, engine mapping, or a precision change. Compare against retuned software baselines and alternative uses of the same resources. Include the extra buffers, ports, accumulators, conversion, or control the intervention needs.

**Deliverable:** one architectural or scheduling recommendation with end-to-end benefit, resource cost, and regimes where it helps or fails.

**Done when:** the benefit survives complete-round accounting and fresh workloads. Label modeled designs and resource proxies explicitly; seek stronger hardware validation for the selected intervention.

### 6 — Expand one dimension at a time

**Question:** How much of the explanation transfers beyond the first study?

Recommended order: longer contexts and KV effects; precision by role and selected layer groups; request batching and serving; another coherent hardware configuration or model family. Revise the order if earlier evidence identifies a stronger opportunity.

**Deliverable:** an expanded decision map, with a held-out check for each extension and a record of where the model required changes.

**Done when, per extension:** the new dimension changes a useful decision or establishes a meaningful transfer boundary. Serving introduces aggregate throughput under per-request latency constraints; batch-one time per token does not establish serving performance.

## 5. The next three work sessions

| Session | Work | Result to review |
| --- | --- | --- |
| **1. Freeze the first question** | Write the reference manifest and candidate list; select the quality metric/tolerance and data splits; record which hardware facts remain unresolved. Use the existing October/September configurations as provenance, not interchangeable baselines. | A one-page experiment specification and a short list of evidence gaps. |
| **2. Reproduce the anchors** | Reproduce historical target/drafter canaries; inspect calibration coverage and compiler compatibility; reproduce the small quantization counterexample and compare semantics. | Pass/fail table and the exact next repair or missing calibration item. |
| **3. Connect one complete round** | Trace one valid sequential, chain, and EAGLE run into the same result schema; include every phase and evidence source. | A working evaluator for the three methods, with uncertainties visible. |

These are bounded work sessions, not a promise that all dependencies clear in three days. Request missing RTL/port information from the lab when it blocks a specific conclusion; continue independent BF16 and evaluator work meanwhile.

For one researcher, a provisional allowance is **2–3 active weeks for milestone 1, 1–2 for milestone 2, 2–3 for milestone 3, and 1–2 for milestone 4**: roughly **6–10 active weeks to a bounded DSE demonstration**. This assumes usable compute access and a workable compiler path. External calibration delays and an unresolved quantized verifier can extend the schedule or narrow the demonstrated scope. Allow another 2–4 weeks for one intervention; expansion and paper writing are separate. Re-estimate after milestone 1.

## 6. How this fits the existing work

The [current testbench inventory](../research_map_20261027/current_testbench.md) identifies the collection, replay, profiling, and cost-join pieces already present. The [November 3 review](formal_intro_review_2026-11-03.md) records that M0 has not run and that historical latencies remain pre-calibration estimates. This roadmap does not turn those estimates into validated results.

Use the detailed [October 28 methods plan](paper_draft_intro_methods_2026-10-28.md) as the experiment backlog:

| This roadmap | Existing experiments |
| --- | --- |
| 1. Trusted reference | G1–G3, M0/M1, quantizer-equivalence check and M2 validity work |
| 2. Complete comparison | M3, initial M4, M12-lite for each numerical target |
| 3. Decision map | M5 and M6 v1 |
| 4. Efficient selection | M6 v2, promoted into the core DSE evaluation |
| 5. Design intervention | M7 |
| 6. Expansion | M8/M9, M12, additional models/hardware; M11 where useful |

The change in priority is deliberate: correctness enters early, and efficient selection becomes essential to the broader DSE vision. The characterization can stand on milestones 1–3; the recommendation framework is demonstrated at milestone 4; a hardware contribution follows at milestone 5.
