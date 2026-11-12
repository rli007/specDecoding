# DSE vision and roadmap

November 3, 2026 · Updated with the user's scope decisions

**The destination: characterize quantization and decoding tradeoffs on Sphinx, explain them, and recommend configurations according to the user's priorities.** Keep latency, energy, memory, and quality as separate outputs so the same evidence can answer different optimization questions.

## 1. Decisions we have made

| Dimension | First version | Possible extension |
| --- | --- | --- |
| Hardware | One explicit Sphinx configuration; unresolved hardware assumptions remain visible | Another accelerator if the additional validation is modest |
| Models | One Llama-3.1-8B-Instruct target; one conventional drafter and one compatible EAGLE-3 adapter | Additional models only after the first comparison works |
| Workload | A spread of writing, conversational/roleplay, reasoning, math, and coding questions; batch one and greedy decoding initially | Longer contexts and request batching |
| Quantization | A small set of complete, explicitly defined target/draft presets | Precision by selected layer or operation |
| Decoding | Sequential, chain SD, and EAGLE-3, with a few length/tree settings | Additional policies when evidence justifies them |
| Outputs | Latency, memory, quality, and energy with explicit coverage | More detailed serving objectives |
| Recommendation | Explain useful alternatives and select under a user's constraints | More sophisticated search if the candidate space becomes costly |

Hardware redesign is outside the main deliverable. Hardware sensitivity checks can help explain results or bracket an uncertain parameter without turning into a new chip-design project.

## 2. What the framework should answer

A user should be able to ask:

- What is the fastest valid configuration within my memory and quality limits?
- Which configuration uses the least energy while meeting my response-time requirement?
- Which setups offer useful compromises, and why does the preferred setup change with the workload or constraints?

The output is a small set of **non-dominated configurations**: each offers an advantage that cannot be improved without sacrificing another measured characteristic. This is the tradeoff frontier. A constraint-based recommendation selects from it; there need not be one universal winner.

| Output | Definition / evidence needed |
| --- | --- |
| Decode latency | Total decode elapsed time divided by total committed tokens. Prefill is reported separately. |
| Energy | Total energy in the declared system boundary divided by committed tokens. State component coverage, coefficient sources, and any missing power information. |
| Memory | Target/draft weights, KV caches, and peak live workspace; report capacity in the relevant memory pools. Cumulative traffic is a separate quantity. |
| Quality | Change from the numerical reference, reported across question categories with named scoring methods. Exactness against a quantized target is separate from that target's quality. |

Searching configurations produces candidates; measurements and models establish their characteristics. Unknown energy must remain unknown rather than becoming zero. A DRAM-only energy estimate can be informative but is not total system energy. Do not infer equal energy from equal latency.

## 3. How the pieces fit together

The framework joins **behavior measurements** with **execution costs**.

Behavior measurements record actual proposals, accepted and committed tokens, numerical validity, and target quality. Execution costs record physical shapes, engine mapping, memory traffic, peak storage, phase timing, and available energy estimates. Their common evaluator produces one result per compatible configuration and workload.

Include drafting, verification, carry/catch-up, cache maintenance, selection, and control. Account for overlap through dependencies. Aggregate total time and tokens, rather than averaging per-round ratios. Record initial/final-round and EOS handling explicitly.

Changing target precision changes the reference model and requires quality evaluation. Once exact decoding equivalence is established, different speculative settings against that same numerical target can reuse its task-quality measurements. Their draft settings still require acceptance and cost measurements.

The weight-delivery mechanism is one explanation the model should test. Other limiting terms may include attention, serial drafting, state updates, and control. Recommendations should remain valid when the dominant term changes.

Use the existing collectors and profilers, with a shared experiment specification and result table. A scriptable evaluator and a small exhaustive search are sufficient for the first working version.

## 4. Six bounded milestones

### 1 — Freeze the pilot and audit existing evidence

Write one manifest for hardware, model/tokenizer revisions, numerical rules, workload splits, and complete precision presets. Record which settings execute on Sphinx, which are modeled controls, and which are unsupported.

Reuse the new November 3 compiler campaign. Audit calibration coverage, the unresolved MVU feed assumption, one-/two-layer extrapolation, and layout-specific costs. Compile only missing shapes after the manifest is fixed.

**Deliverable:** a six-row candidate list and a cost/validity coverage table. **Done when:** every pilot row has a clear path to compatible measurements, supported costs, and explicit uncertainty.

### 2 — Make the three decoding paths comparable

Check live sequential, chain, and EAGLE decoding against the same numerical reference. Begin with BF16, then check the existing NF4/INT6 path. Compare the acceptance quantizer with compiler semantics and test rejection, EOS, cache state, and branch isolation.

Use diverse development questions. Existing replay traces remain valuable diagnostic data, with their original provenance and fidelity labels.

**Deliverable:** three valid BF16 rows, followed by the quantized rows that pass. **Done when:** correctness status is explicit for every candidate. Quantized oracle acceptance can support diagnosis but cannot certify a deployed lossless recommendation.

### 3 — Produce one complete comparison

Join observed rounds with target/draft/carry costs and the remaining state/control work. Add peak-memory accounting and quality for each target numerical configuration. Export the available energy components and identify missing power inputs or system costs.

**Deliverable:** one table with time/token, memory, quality by category, energy coverage, validity, and evidence provenance. **Done when:** each ranking can be explained and uncertainties that could reverse it are visible.

This is the first useful version of the framework.

### 4 — Explore complete presets and build the frontier

Vary a few chain lengths, EAGLE settings, and supported whole-model target/draft precision presets. Keep the hardware basis fixed. Use paired questions and compatible numerical/cost bases across comparisons. Allow sequential decoding to win.

**Deliverable:** tradeoff plots and non-dominated configurations, with bottleneck explanations and category breakdowns. **Done when:** added candidates either improve a useful tradeoff or are shown to be dominated within the tested space. Include total energy as an optimization dimension only where coverage supports it.

### 5 — Validate recommendations

Freeze selected configurations and evaluate them on questions withheld from development and selection. Test several explicit constraint queries, such as minimum latency under memory and quality limits. Compare each recommendation with the best feasible configuration in the bounded evaluated space, accounting for uncertainty and infeasible queries.

**Deliverable:** held-out recommendation results and documented failure cases. **Done when:** decisions generalize adequately for the stated use case, or the limitations and additional evidence needed are clear.

If exhaustive evaluation becomes too expensive, add an efficient selector and compare its decision quality and total evaluation cost against simple baselines. This is an extension, not a requirement to invent a search algorithm before the evaluator works.

### 6 — Go deeper only where the evidence points

First consider selected layer/operator precision changes and longer-context/KV effects. An additional accelerator is optional and requires its own numerical, schedule, and cost validation. Hardware redesign remains a separate possible project.

**Deliverable:** one useful extension at a time. **Done when:** the extension adds a meaningful choice or identifies a limit of the existing explanation.

## 5. The first concrete pilot

Proposed starting settings, not assumed optima:

| Target preset | Sequential | Conventional chain | EAGLE-3 |
| --- | --- | --- | --- |
| BF16 reference | One token per step | Llama-3.2-1B, k=4 | Compatible adapter, N=24/D=5/K=6 |
| Existing NF4/INT6 preset | Same numerical target contract | Same fixed drafter, k=4 | Same fixed adapter and tree settings |

Fix drafter precision initially and declare KV precision, scaling rules, context policy, and cache capacity. Additional draft-precision presets enter milestone 4. Classify native support and modeled controls explicitly before interpreting the table as a set of deployable Sphinx configurations.

Begin with about 20 development questions spread across five categories to check the pipeline. This is a pilot, not a final evaluation. Freeze larger, disjoint selection and evaluation sets before tuning; previously inspected prompts are development data. Use task-appropriate quality measures and retain category-level results.

The first three work sessions are:

1. **Specification and coverage:** freeze the six cells; inventory the new compiler results, acceptance sources, calibration coverage, and energy inputs.
2. **Correctness and missing costs:** check live BF16 equivalence and quantizer semantics; identify/compile missing valid shapes. Chain k=4 requires N=5 target verification, absent at this review's inspection.
3. **One joined table:** connect actual rounds to complete costs, peak memory, quality, and energy coverage. Resolve the largest uncertainty before expanding the search.

Sessions are bounded work packages, not guaranteed one-day completions. Re-estimate effort after the coverage audit. The prior 6–10 week estimate assumed a broader hardware study and an efficient-search contribution; it should not be treated as a deadline for this refined scope.

## 6. Current starting point and supporting notes

The [November 3 compiler campaign](../../research/fig2_sphinx_calibrated_20261103/README.md) now has many completed runs on compiler `db08440`. Therefore the earlier statement that the rerun had not started is outdated. Completion of the broader validation gate still requires checking calibration coverage and the campaign's documented assumptions.

The [current figure composition](../../research/fig2_sphinx_calibrated_20261103/methods.json) uses simplified round costs, including zero controller cost by default and excluded chain catch-up. The [replay provenance note](../../research/fig2_sphinx_calibrated_20261103/eagle3_replay_rows_20261103.md) documents oracle status and differing workload bases. These are inputs to the first audit, not reasons to discard the existing work.

The [testbench inventory](../research_map_20261027/current_testbench.md) identifies reusable collectors and profilers. The [detailed methods backlog](paper_draft_intro_methods_2026-10-28.md) remains useful for individual experiments, but hardware-remedy campaigns and cross-architecture exploration no longer define the main sequence.

The [introduction review](dse_intro_alignment_review_2026-11-03.md) explains how the paper framing should change to match this goal and records the current evidence gaps.
