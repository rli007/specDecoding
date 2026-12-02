# When is speculation worth it?

## Quantization and decoding choices on Sphinx — 40-minute research-group presentation

Revised November 17, 2026, from repository snapshot `5f1b4e1`. Replaces the November 16 draft. **35 minutes of prepared material + 5 minutes of discussion; 24 main slides.** A 40-minute speaking variant is provided in [SLIDES.md](SLIDES.md).

**Research question:** How do accelerator execution costs, numerical precision, and workload determine the best decoding configuration on Sphinx, and can a small, auditable set of measurements support recommendations under latency, memory, quality, and eventually energy constraints?

**Working answer:** Optimize committed tokens per complete round, not candidate count or acceptance alone. Quantization changes both the baseline and the relative cost of verification and drafting. On the current Sphinx cost basis, that changes which trees and drafters are attractive. The repo has substantial exploration and a plausible mechanism; a validated end-to-end configuration recommender remains the next deliverable.

**Opening:** “I started with a simple premise: if single-token decoding leaves the matrix array underused, we should spend that spare capacity checking several future tokens. The experiments show that whether those extra tokens are cheap depends on precision, engine mapping, and how we generate them.”

## 1. Narrative and timing

| Act | Slides | Time | Question answered |
|---|---|---:|---|
| Motivation, objective, scope | 1–5 | 6 min | What are we trying to choose? |
| Methods and current evidence | 6–10 | 8 min | What have we explored, and what do the current comparisons say? |
| Hardware explanation and configuration choice | 11–15 | 8.5 min | Why does quantization change the payoff? |
| Negative results, quality, correctness | 16–20 | 8 min | What did not work, and what could invalidate the ranking? |
| Research plan and decisions | 21–24 | 4.5 min | What is the bounded next contribution? |
| Discussion | — | 5 min | Resolve hardware contract, numerical target, and scope. |

Make the talk an investigation, not a chronological directory tour. Each experiment should change a decision. Detailed method implementations, historical leaderboards, GPU comparisons, and hardware redesign belong in backup.

## 2. The objective that unifies the repo

For each fixed configuration/workload, compute:

`time/token = sum(complete round times) / sum(committed output tokens)`

`speedup = plain time/token × sum(committed tokens) / sum(round times)`

For constant round costs, `S = A × Tplain / Tround`. Complete round time includes draft, verification, carry, state maintenance, selection and control; any overlap must be justified by dependencies. Aggregate total time and tokens before dividing, rather than averaging per-round ratios. `A` includes the pending root/correction under the run's stated convention; do not count it twice.

The three levers are useful predictions, round execution cost, and the numerical/hardware configuration. Reference equivalence, target quality, peak memory and energy coverage constrain the feasible choices. The November scope explicitly retains those outputs; currently only latency has substantial comparative coverage.

## 3. What has been explored

| Workstream | Evidence | What it contributed |
|---|---|---|
| Inspectable decoding/instrumentation | Manual chain, lookup, Medusa/EAGLE paths; official-method traces; component logging | Exposed proposal, verification, carry and commit work. Correctness evidence is specific to each path. |
| Early method/model screens | Vicuna Medusa-1/2 and EAGLE-1; Llama-2 and Llama-3.1 small-drafter searches | Better acceptance can lose to serial drafting/head costs. Historical models and cost bases prevent one global leaderboard. |
| Quantization semantics | Scale isolation, canonical cache state, layer/activation precision, precision-diverse branches, KV refinement | Numerical state and branch isolation must be specified; an attention mask alone is insufficient. |
| Acceptance/tree anatomy | EAGLE size/depth/width, branch attribution, early stopping, draft precision | Useful side branches, diminishing returns, and the cost of sequential draft passes. |
| Spare-capacity ideas | Lookup branches, deeper trees, Jacobi, shared-target forecasts, endpoint grids | More work did not achieve the hoped-for gain; conditional prediction quality became the limitation. |
| Hardware costs | September mapping audit; November compiler `db08440`; precision/bandwidth/array/feed sweeps | Dispatch-related verification jump and an unresolved MVU-feed assumption. |
| Parallel drafting | DFlash chain + DDTree, matched EAGLE comparison, template checks, 80-prompt DFlash policy search | Current latency-only configuration evidence. |
| Quality and execution checks | November 17 judge pilot; November 13 vLLM sweep | Preliminary quality coverage; qualitative GPU cross-check without matched cross-hardware causality. |

The [49-family historical ledger](../../deliverables/research_map_20261027/experiment_ledger.md) covers work through October; November campaigns extend it. Forty-nine families are not forty-nine independent validation studies.

## 4. Current findings: one compatible comparison first

Main numbers come from [sphinx_numbers.csv](../sphinx_vllm_methods_20261113/sphinx_numbers.csv): Llama-3.1-8B-Instruct, 16 shared MT-Bench first turns, up to 160 tokens, user-only template, oracle proposal replay, Voyager `db08440`. Shapes are selected on these same 16 prompts. “Held out” describes their origin in an earlier experiment, **not an untouched final evaluation set for this ranking**.

| Target basis, 64 GB/s | DFlash chain | EAGLE-3 tree | DFlash + DDTree |
|---|---:|---:|---:|
| BF16: modeled tokens/s | 11.39 | 14.05 | **14.71** |
| BF16: speedup vs BF16 plain | 2.98× | 3.68× | **3.85×** |
| NF4/INT6: modeled tokens/s | 20.51 | 24.83 | **26.60** |
| NF4/INT6: speedup vs NF4 plain | 1.59× | 1.93× | **2.06×** |

![Modeled components per output token](figures_20261117/01_current_comparison.png)

Costs include the saved target and drafter/carry terms, but **not complete deployed round costs**: controller, tree building, KV gather, and other state work remain excluded. NF4 acceptance is fake-quant oracle acceptance, not certified live verification. Standard SD in the nearby summary uses five questions and reused acceptance; explain it in the methods/history rather than adding it to this matched chart.

At NF4 N40, DFlash and EAGLE share the 145.273 ms target-pass cost. Drafting/carry is 27.869 versus 38.595 ms. Oracle yields are close: 4.6052 versus 4.5660. This clean local comparison shows why cost matters; it does not imply DFlash always accepts more. EAGLE often yields more at other matched shapes, especially BF16.

### Why the two independent speedup claims do not transfer

NF4 plain is 3.372× faster than BF16 plain. DFlash + DDTree adds 2.064× over NF4 plain: **6.960× over BF16 plain**. Reusing the **BF16** speculative multiplier of 3.850× would predict 12.981×. The multiplier changes with the operating point; correctly matched quantization and speculation speedups still multiply by definition.

![Fixed-shape decomposition](figures_20261117/02_factor_decomposition.png)

The new N40 decomposition holds tree shape fixed: acceptance ratio **0.973**, plain-time ratio **0.297**, inverse round-time ratio **1.889**. Their product explains speedup retention. Intermediate points are algebraic substitutions, not measured configurations or causal ablations. This separates acceptance from cost instead of blaming the whole loss on either one.

### A mechanism: compression moves the weight-delivery bottleneck

![Dispatch and rate analysis](figures_20261117/09_ingest_mechanism.png)

NF4/64 target time rises from **77.614 ms at N1 to about 132.12 ms at N2**, then about 153.48 ms at N64. BF16 has no comparable jump: about 261.70→253.74 ms. Linear projections switch from the matrix-vector path to the matrix array.

The current array model fills one 64-weight row/cycle. At 1 GHz and 64 GB/s, nominal DRAM delivery is 32 BF16 weights/cycle or 128 four-bit weights/cycle. Compression can make array delivery, rather than DRAM bytes, limiting. Metadata, packing, dequantization and scheduling affect the magnitudes: this is an explanation of the saved points, not an exact universal law.

**The hardware uncertainty belongs beside the mechanism.** The compiler permits MVU NF4 consumption faster than the HLS channel description appears to support. Obtain filled calibration rows for representative N1 and N≥2 linears, including sustained feed, precision, layout and tile sizes. Until then, all NF4-sequential-relative speedups inherit an uncertain baseline.

![Baseline sensitivity](figures_20261117/07_mvu_sensitivity.png)

This sensitivity holds speculative round cost, acceptance and BF16 baseline fixed while varying NF4 sequential cost. The split changes while the 6.96× total stays constant **by construction**. This is narrower than the old draft's “the total survives either way”: actual hardware repricing must check every affected kernel and may change speculative round costs too.

### Configuration choice, not just a mechanism

![Tree-size decision](figures_20261117/04_tree_budget.png)

The fixed block-13 table chooses N56 at BF16/64, N40 at NF4/64, and N24 at NF4/32 or hypothetical 2× feed. These are best tested points, not uniquely established optima. Show the curves and plateau. The separate 80-prompt cross-validated DFlash search supports about **2.04× / 26.3 tokens/s** at NF4/64; that is a different protocol from the 16-prompt **2.06× / 26.6** summary.

![Relative versus absolute performance](figures_20261117/03_absolute_vs_relative.png)

At 32 GB/s, the NF4 multiplier rises 2.06×→3.36×, but output drops **26.60→22.71 tokens/s**. Slower memory is not a performance improvement. INT8 is an interesting near-tie at **25.55 tokens/s**, but this table borrows its acceptance from BF16. The **38.69 tokens/s** 2× feed point is hypothetical architecture sensitivity, outside the core fixed-Sphinx deliverable.

## 5. What unsuccessful experiments taught us

![Separate negative-result studies](figures_20261117/05_negative_experiments.png)

**Depth and copying:** On the October spare-row comparison, depth 9 improves mean committed tokens about 2.2% but reduces modeled throughput about 9.6%; depth 13 is worse. Copied spans save only two rounds, 424→422, and reduce throughput. These findings concern the tested workload and historical basis, not all lookup/editing workloads.

**Forecasting:** The best endpoint-grid adaptation reaches 2.20 useful tokens/round versus 3.567 for frozen DFlash on the same 16 held-out prompts. Shared-target banks reach about 1.27–1.33. The grid needs **38.3% lower complete round latency just to tie** its control, an algebraic requirement rather than demonstrated overlap. Endpoint coverage did not fix prediction after the unknown correction token. The next informative test is known-bonus versus hidden-/late-bonus conditioning with a capable predictor. Small adaptation studies do not disprove a substantially pretrained method.

**Precision/state:** Activation-precision rescue helps particular small drafters, but effects are model-dependent. Canonical state factoring passes small controlled equivalence checks; its saving is about 1.60% of encoding work, not total decoder time. Precision-diverse proposals show no established improvement; commit-time KV refinement does not beat the best selected baseline in its cost screen. These experiments motivate explicit numerical contracts and cost accounting.

Replace “software tuning is exhausted” with: **the tested DFlash block/tree-rule family is near a plateau on this workload and cost basis**. New predictors, corrected numerical semantics, other workloads, or complete state costs could change the result.

## 6. Correctness, quality and throughput are different questions

| Question | Evidence now | Consequence |
|---|---|---|
| Does live speculation reproduce its own sequential numerical target? | Six saved quantized tree checks diverged. Masked values can change shared INT6 scales. Historical BF16/FP16 checks also have mismatches. | Oracle replay does not certify an exact decoder. The scale defect is demonstrated, but not isolated as the cause of every divergence. |
| Is NF4 target quality acceptable vs BF16? | Nov 17: paired difference −0.31, 95% interval [−0.94,+0.19], 16 questions. | Now preliminarily measured, but too uncertain for a tight quality constraint. |
| Is typical acceptance an acceptable lossy option? | BF16 N64: −0.17 [−0.69,+0.36]; N32: +0.11 [−0.36,+0.58], 64 questions. | Inconclusive overall, not equivalent quality. Coding decline is exploratory and needs task-based checks. |
| Does the method lead survive omitted state/control work? | DFlash 26.60 vs EAGLE 24.83 tokens/s before omitted work. | A modest differential cost can reverse the ranking. |

![Paired quality uncertainty](figures_20261117/06_quality_intervals.png)

The study uses a single judge pass and first turns truncated at 256 tokens. Compare paired differences, not unmatched raw means. Question-bootstrap intervals do not capture all judge/systematic uncertainty. Typical acceptance is a separate lossy operating point, not distribution-preserving speculative sampling.

![Overhead error budget](figures_20261117/08_overhead_sensitivity.png)

Charging only DFlash about **12.3 extra ms/round**, or **2.67 ms/output token**, ties the current EAGLE projection. This is a one-sided sensitivity, not an estimate of actual controller or KV cost. Both methods need complete accounting.

## 7. Next steps: a bounded, validated configuration evaluator

Keep the [November 3 scope](../../deliverables/dse_framing_20261027/dse_vision_and_roadmap_2026-11-03.md). Lead with the mechanism as the strongest current finding; hardware redesign is an extension, not the promised contribution.

| Priority | Deliverable | Completion criterion | Why it matters |
|---|---|---|---|
| P0: Freeze/audit | Manifest: model/tokenizer revisions, complete precision/cache rules, context/shapes, compiler/hardware, provenance, new evaluation split. Pilot: plain/chain/EAGLE/DFlash-tree × BF16/NF4. | Every row has compatible behavior/cost evidence and explicit unknowns. Check whether the proposed chain-k4 N5 compile is still missing. Previously inspected prompts become development data. | Prevents false rankings from incompatible cohorts or quantizers. |
| P0: Hardware anchor | N1 MVU and N≥2 matrix calibration; representative layout and layer-extrapolation checks. | Sustained feed confirmed, or uncertainty bracket retained. | Separates physical penalty from model/baseline pricing. |
| P0: Numerical validity | Scale isolation, state commit/rollback, rejection, EOS and cache-boundary tests. | Live paths pass against the declared numerical reference, or failures are localized. A changed quantizer becomes a new target preset needing new quality measurements. | Converts oracle tuning into a candidate exact decoder. |
| P1: Complete comparison | Draft/verify/carry/selection/control/KV costs; peak live memory; target quality; available energy components. | Auditable table with unknown terms, no silent zeros; uncertainty smaller than a claimed ranking margin. | Establishes feasibility and reliable ordering. |
| P1: Precision/quality | Measure INT8 acceptance/quality; expand NF4 quality; executable coding/math checks; recollect acceptance after numerical fixes. | Paired evidence supports a predeclared quality tolerance. Typical remains separately labeled. | Determines the feasible precision choices. |
| P2: Recommendations | Freeze candidates, select on development data, evaluate on genuinely untouched questions and longer/multiturn cases. | Regret vs best feasible tested configuration, uncertainty, infeasible queries and evaluation cost reported. | Tests usefulness beyond retrospective plots. |

Latency and peak memory can form the first complete frontier. Include total energy only with adequate coverage; streamed bytes are not peak storage, and traffic is not energy. Unsupported energy queries remain explicit. Native KIVI and long-context behavior need separate validation from floating-KV results.

Only after those gates: known-bonus forecasting ablation, selected-layer/operator precision, context/KV sensitivity, calibrated overlap, then possibly another accelerator. No paid evaluations are needed just to prepare this presentation.

## 8. Three decisions for the group

1. Who can confirm or measure sustained MVU weight delivery for the exact NF4 layout alongside matrix calibration rows?
2. Must the first deliverable preserve the existing quantizer exactly, or may it evaluate a new branch-isolated preset with separately measured quality?
3. Agree on one validated fixed-Sphinx latency/memory/quality comparison and recommendation test before further methods or hardware changes; identify available energy inputs.

**Closing:** “The repo has moved from asking how many tokens we can propose to asking which useful tokens are worth their complete execution cost. The next step is to make that choice valid and testable on a fixed numerical and hardware contract.”

## 9. Revision decisions and deliverables

Changes from the draft: 43 main slides became 24; restored configuration-selection scope; replaced mixed-era leaderboard with compatible November numbers; separated measurements/replay/models/sensitivities; incorporated the new quality pilot and negative results; qualified the claims about multiplication, MVU baseline, INT8 acceptance, software-search saturation and quality equivalence.

- [SLIDES.md](SLIDES.md): timing, speaker notes, transitions, backup slides and anticipated questions.
- [PRESENTATION.html](PRESENTATION.html): readable outline and slide notes with embedded core images.
- [FIGURE_CATALOG.md](FIGURE_CATALOG.md), [FIGURE_GALLERY.html](FIGURE_GALLERY.html): all charts in the research/report figure collections, with current/historical/caution labels.
- [presentation_figure_numbers.csv](presentation_figure_numbers.csv), [presentation_figure_manifest.json](presentation_figure_manifest.json): new plotted values, source paths and hashes.
- [make_presentation_assets.py](make_presentation_assets.py), [build_presentation_package.py](build_presentation_package.py): local regeneration, no cloud jobs.

Principal evidence: [current-method protocol](../sphinx_vllm_methods_20261113/README.md), [DFlash policy search](../dflash_ddtree_opt_20261112/README.md), [hardware campaign](../fig2_sphinx_calibrated_20261103/README.md), [quality study](../typical_quality_20261117/README.md), [acceptance/correctness audit](../../deliverables/eagle_acceptance_20261013/report.md), [branch analysis](../../deliverables/eagle_branch_analysis_20261014/report.md), [spare rows](../../research2/specmquant_20260929/experiments/spare_rows/README.md), [future features](../../research2/specmquant_20260929/experiments/future_features/README.md), [historical ledger](../../deliverables/research_map_20261027/experiment_ledger.md).

All new quantitative figures are derived from saved repository data. This revision did not run new model evaluations, GPU timing, judge calls, or hardware measurements.
