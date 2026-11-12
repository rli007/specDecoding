# Introduction review against the agreed DSE goal

November 3, 2026. Reviewed the current working copy of [main.tex](formal_intro_latex/main.tex), rather than the older PDF or companion introductions. Source SHA-256 at inspection: `c6f0062c583b0895d389b2a1022dbf4283cc369e1e5a21327dc89e013082f277`. Other work is actively updating the repository; the campaign observations below are a snapshot.

## Agreed destination

Characterize and recommend **quantization plus decoding configurations on Sphinx**, exposing tradeoffs among latency, energy, memory, and model quality. Use a spread of question types and a fixed, manageable set of drafters. Begin with complete precision presets; finer layer/operator choices are an extension. Additional accelerators are optional. Hardware redesign is outside the primary deliverable.

The recommendation depends on the user's constraints: fastest within a memory/quality limit, lowest energy at an acceptable latency, or the set of useful compromises. An unknown energy estimate remains unknown; it does not become zero or disappear from an unexplained combined score.

## Overall assessment

The current introduction has a strong architectural explanation and a concrete experimental anchor. Its promised contribution, however, is a characterization of weight delivery plus hardware remedies. To support the agreed goal, its argument should lead to choosing quantization and decoding settings under multiple constraints. The weight-delivery mechanism should explain those choices.

The final contribution paragraphs need the largest change. Much of the motivation can be retained and shortened.

## Strengths to preserve

| Strength | Location in current source | Why it helps |
| --- | --- | --- |
| A clear interaction between two useful techniques | Paragraphs 2–3, lines 29–31 | Explains why optimizing quantization and speculation separately can give a poor joint choice. The cited [SpecMQuant paper](https://arxiv.org/abs/2505.22179) supports the GPU motivation. |
| A concrete hardware mechanism | Paragraph 5, line 35 | Separating off-chip traffic from delivery into the array gives the eventual ranking an explanation beyond nominal operations and byte counts. |
| An explicit platform and useful-output metric | Paragraph 6, line 37 | Sphinx, batch one, and latency per committed token make the study bounded and testable. Name the Instruct checkpoint precisely in the revised text. |
| Recognition of numerical correctness | Paragraphs 5–6, lines 35–37 | Checking packed verification against its own sequential target is essential before recommending a low-bit decoder. |
| Visibility into evidence sources | Paragraph 6 and contribution 2, lines 37/42 | The draft distinguishes cost-model latency from acceptance measurements and quantized oracle replay. Preserve this distinction while updating the provenance of individual rows. |

## Weaknesses and recommended changes

### 1. The promised result differs from the agreed goal

The abstract, paragraph 6, contributions 3–4, and section outline promise bandwidth/array sweeps and weight-path modifications. They do not promise a map of quantization/decoding choices on fixed Sphinx hardware, a quality–cost frontier, or recommendations under user constraints.

**Change:** state the configuration-selection question early. Make supported target/draft precision presets, decoding method, and speculation settings the primary variables. Use hardware sensitivities to explain results or bracket unresolved assumptions. Move hardware redesign into optional future work.

### 2. Quality, energy, and memory are missing from the objective

The only explicit objective is latency per committed token. The reader cannot tell which quantization change is acceptable, how the larger draft model affects memory, or whether faster also means lower energy.

**Change:** introduce the four outputs and define the evidence for each in the methods. Report task quality per category; keep the scoring method visible. Distinguish peak memory footprint from cumulative memory traffic. Promise total energy comparisons only for configurations with adequate component coverage.

There are two different quality questions. Quantizing the target can change its answers; exact speculative decoding should preserve the declared quantized target's answers. Thus, once exactness passes, evaluate task quality once per target numerical configuration and reuse that quality result across equivalent decoding settings. Draft precision can then be screened through acceptance, execution cost, and correctness without judging every output again.

### 3. The contribution is tied too tightly to one hypothesized bottleneck

The abstract ends by promising which modification restores composition at the lowest cost. That commits the paper to both a favorable result and a hardware cost comparison before they are established. Equal weight bytes per cycle does not establish equal area, energy, or implementation cost.

**Change:** ask which configurations remain efficient and which resource explains the tradeoff. A valid result could be a stable best preset, a workload-dependent choice, or a finding that a proposed setting is dominated. The framework should survive changes to the weight-delivery interpretation.

### 4. The middle is too dense

Paragraph 5 carries weight transfers, row-fill behavior, datatype scope, engine dispatch, MVU uncertainty, numerical correctness, and the research gap in one block. Paragraph 4 combines several classes of related work into long sentences. The reader reaches the proposed study before learning the actual selection problem.

**Change:** give execution cost and useful output/quality separate short paragraphs. Keep only the hardware mechanism needed to motivate configuration selection; place port details and calibration procedures in methods. Compress the GPU example and its exact headline speedup if space is needed.

### 5. Several claims need narrower wording

- **Line 27:** “therefore memory-bound” and streaming the complete weights every step depend on the model, memory residency, context, and execution path. Scope the statement to the studied regime; it should accommodate the intro's own later possibility of an internal-feed bottleneck.
- **Line 35:** increasing multiplier throughput at lower bit width does not by itself demonstrate that a row-fill limit disappears. Remove “remove this floor by construction,” or support a specific datapath with a separate argument about its loading mechanism.
- **Line 35:** “any pass of two or more tokens” is too general. Describe the relevant projection dispatch in this compiler/configuration; attention and fused operations need their own accounting.
- **Line 33:** “none exposes” and “each is evaluated at a fixed design point” are broad literature claims. This review does not establish them. Use a narrowly documented comparison with the most relevant systems when revising novelty claims.
- **Line 37:** distinguish the intended lossless contract from configurations that have passed it. Current replay notes also record a BF16 live-run divergence; BF16 should be checked rather than treated as automatically exact.
- **Lines 18/37/41–44:** describe calibration coverage by kernel/shape. Compiler revisions with RTL-informed corrections and available calibration hooks do not establish complete end-to-end hardware validation.

## Suggested new argument

1. Edge inference needs useful tradeoffs among response time, energy, memory, and answer quality.
2. Quantization and decoding choices interact: they change both the cost of a round and the amount of valid output it produces.
3. On Sphinx, internal data delivery and engine mapping help explain why nominal bit width or accepted length cannot select the best configuration.
4. Numerical equivalence and target quality determine which configurations are eligible for comparison.
5. The study combines trained-model measurements with appropriately calibrated hardware estimates to characterize a bounded configuration space and expose its tradeoff frontier.
6. Recommendations are evaluated on withheld questions across categories. More elaborate search is needed only when the candidate space becomes expensive enough to justify it.

Possible central question:

> For a fixed Sphinx configuration and a representative mix of language tasks, which supported combinations of target/draft quantization and decoding settings offer the best tradeoffs among latency, energy, memory, and quality, and what mechanisms explain those tradeoffs?

Possible contribution structure, written as planned work until demonstrated:

- A consistent evaluation method coupling numerical validity and target quality with complete decoding-round cost and memory accounting.
- A characterization of complete quantization presets and sequential, chain, and tree decoding on Sphinx, with workload-level explanations.
- A reproducible frontier and constraint-based recommendation procedure, validated on withheld questions and accompanied by uncertainty and evidence coverage.

A new search algorithm is not required for the first version. Exhaustively evaluating a small space is useful. A strong paper still needs a substantive new explanation or finding beyond assembling a table; this review is not a novelty certification.

## What already exists—and changes the first steps

- **The compiler rerun has started producing results.** The [November 3 campaign](../../research/fig2_sphinx_calibrated_20261103/README.md) contains more than 40 completed summaries on compiler `db08440`. Sample NF4 target estimates are 77.614 ms at N=1 and 132.117 ms at N=2. These are extrapolated model estimates with the campaign's feed-rate assumptions, not measured Sphinx latencies. The older statement “M0 has not run” is no longer an adequate description of current progress; the complete validation gate still needs an audit.
- **The present figure join is incomplete for recommendations.** [methods.json](../../research/fig2_sphinx_calibrated_20261103/methods.json) defaults EAGLE controller time to zero, fixes carry width at four, and excludes chain catch-up. [The README](../../research/fig2_sphinx_calibrated_20261103/README.md) lists additional exclusions. Replace these approximations with observed round shapes and supported costs, or bound their effect on rankings.
- **Acceptance bases need explicit matching.** [The replay notes](../../research/fig2_sphinx_calibrated_20261103/eagle3_replay_rows_20261103.md) document different question sets, quantization, oracle/live status, and replay fidelity. Existing points are useful for development, but directly joining mismatched populations does not establish a controlled quantization comparison.
- **Energy has a starting point.** The current compiler's [hardware configuration](../../scratch/voyager-compiler-main/src/voyager_compiler/hardware_config.py) defines a default DRAM energy coefficient of 6.25 pJ/bit. Its [calibration module](../../scratch/voyager-compiler-main/src/voyager_compiler/codegen/reporting/calibration.py) explicitly says there is no power model: measured power can populate reporting calculations. Audit available coefficients, power rows, scope, and overlap before reporting total energy/token. The [Voyager paper](https://arxiv.org/html/2509.15205v1) also places energy estimation within the simulation/synthesis flow; compiler latency alone is insufficient.

## First work packages

| Order | Action | Small deliverable / completion check |
| --- | --- | --- |
| **1. Freeze a six-cell pilot** | One Llama-3.1-8B-Instruct target; one Llama-3.2-1B chain drafter; one compatible EAGLE-3 adapter; batch one; sequential/chain/EAGLE; BF16 and the existing NF4/INT6 target preset. Fix drafter precision initially. Use chain k=4 and EAGLE N=24/D=5/K=6 as starting settings, not assumed optima. | A manifest stating every numerical/hardware/workload choice and a six-row planned comparison. Native support, modeled controls, and invalid cases are distinguishable. |
| **2. Audit and reuse the new campaign** | Match saved summaries to the pilot. Check MVU assumptions, calibration coverage, one-/two-layer extrapolation, model/precision identity, and chain/tree layout costs. Compile only missing valid shapes; chain k=4 needs N=5 verification, which was absent at inspection. | A coverage table identifying reusable costs, missing shapes, and uncertainty. |
| **3. Make numerical execution comparable** | Run matched live baseline/chain/tree checks; compare quantizer semantics; exercise rejection, EOS, and cache commits. Use writing, conversational/roleplay, reasoning, math, and coding questions. | Three validated BF16 cells first; admit each quantized speculative cell only when its contract passes. Retain oracle rows as diagnostic evidence. |
| **4. Build one complete result table** | Join actual round counts and shapes with costs; include carry/catch-up/control and state maintenance. Record target/draft weights, KV and peak workspace separately. Add energy coverage and task-quality fields. | One row per configuration, with time/token, memory, per-category quality, energy or a clearly scoped partial estimate, and validity/evidence status. |
| **5. Expand to a small frontier** | Add a few chain lengths, tree settings, and validated complete target/draft presets. Keep hardware fixed. Filter by user constraints and show non-dominated alternatives. | The first speed–quality–memory tradeoff plot, plus energy once coverage supports it; validate selected settings on questions withheld from development. |

Use roughly 20 diverse development questions as an initial plumbing and correctness pilot, not as sufficient evidence for a paper. Select balanced selection/evaluation sets separately, deduplicate against earlier experiments, and freeze their identities before tuning. Do not collapse unlike category scores into an unexplained quality average.

The immediate engineering target is **one trustworthy six-row comparison**, with three BF16 rows working first. This exposes the missing pieces before investing in a larger configuration search.
