# Speaker outline: When is speculation worth it?

**Quantization and decoding choices on Sphinx** · Ryan Li · Raina Lab · November 2026

Revised November 17. **24 main slides, 35 minutes speaking + 5 minutes discussion.** These are slide specifications and speaker notes, not a completed PowerPoint. One takeaway per slide; keep on-screen text to the stated bullets. Sources, caveats and transitions belong in notes except where they determine the interpretation of the figure.

Persistent footer on quantitative slides: **“GPU behavior / oracle replay + Voyager cost estimates; not silicon timing.”** Add “historical basis,” “borrowed acceptance,” “hypothetical hardware,” or “analytic sensitivity” when applicable.

## Timing map

| Slide | Title | Minutes | Cumulative |
|---:|---|---:|---:|
| 1 | When is speculation worth it? | 0.5 | 0.5 |
| 2 | Choose a configuration under explicit constraints | 1 | 1.5 |
| 3 | Speculation tries to reuse a streamed weight matrix | 1.5 | 3 |
| 4 | Optimize useful tokens per complete round | 1.5 | 4.5 |
| 5 | The repo explores four connected questions | 1.5 | 6 |
| 6 | Methods differ in prediction quality and serial work | 2 | 8 |
| 7 | Our evidence joins behavior with execution cost | 1.5 | 9.5 |
| 8 | One-pass tree drafting currently wins the modeled comparison | 1.5 | 11 |
| 9 | Quantization changes three terms in the speedup equation | 1.5 | 12.5 |
| 10 | The BF16 speculative multiplier does not transfer unchanged | 1.5 | 14 |
| 11 | The largest NF4 cost increase is at N1→N2 | 2 | 16 |
| 12 | DRAM bytes and array weight delivery are different limits | 2 | 18 |
| 13 | The baseline still needs a hardware calibration answer | 1.5 | 19.5 |
| 14 | The best tree depends on the cost curve | 1.5 | 21 |
| 15 | More relative speedup can mean less absolute throughput | 1.5 | 22.5 |
| 16 | More speculative work did not guarantee useful progress | 2 | 24.5 |
| 17 | Precision changes proposal quality and state semantics | 1 | 25.5 |
| 18 | The first quality study is informative but inconclusive | 2 | 27.5 |
| 19 | Oracle acceptance does not certify live exactness | 1.5 | 29 |
| 20 | Omitted overhead can reverse a modest method lead | 1.5 | 30.5 |
| 21 | We have an explanation; the recommender is not yet validated | 1 | 31.5 |
| 22 | Close the validation gaps before widening the search | 1.5 | 33 |
| 23 | Three decisions would unblock the next stage | 1 | 34 |
| 24 | Useful tokens must earn their complete execution cost | 1 | 35 |
| — | Group discussion | 5 | 40 |

## Main slides

### 1. When is speculation worth it?

**Time:** 0:00–0:30. **Visual:** title only, with subtitle “Quantization and decoding choices on Sphinx.”

**On screen:** Research question: which configuration should we use, and why?

**Say:** “I started by trying to use idle matrix capacity during decoding. I now have a much more specific question: when do the extra tokens we propose earn their full cost after quantization?” Establish that this is a work-in-progress group discussion, with modeled hardware performance.

**Transition:** “First, here is the decision I want this research to support.”

### 2. Choose a configuration under explicit constraints

**Time:** 0:30–1:30. **Visual:** compact input/output table.

| Inputs | Decision | Outputs |
|---|---|---|
| Fixed Sphinx contract; target/draft precision; workload; allowed quality/memory limits | Plain, chain or tree; drafter; length/depth/width | Time/token, peak memory, quality and energy coverage |

**On screen:** One hardware basis first; valid configurations only; keep each metric separate.

**Say:** “The goal is not a universal winning algorithm. It is a small set of defensible choices under constraints. The mechanism I'll show explains an important part of that decision. Energy is in the goal but not yet sufficiently characterized for a total-energy recommendation.”

**Source:** [November 3 scope](../../deliverables/dse_framing_20261027/dse_vision_and_roadmap_2026-11-03.md). **Transition:** “Why should speculation help at all?”

### 3. Speculation tries to reuse a streamed weight matrix

**Time:** 1:30–3:00. **Visual:** [BF16 premise](figE_bf16_premise.png), historical draft figure E; use its left cost panel and explain its own acceptance cohort if displaying the right panel.

**On screen:** Sequential decode uses one row; verification checks multiple candidate positions; useful output is one accepted path, not all N rows.

**Say:** “On this November BF16 cost basis, N1 costs about 262 ms, N64 about 286 ms. A much larger matrix-shaped operation costs only about 9% more. The attractive premise is weight reuse. But branching means many checked tokens will never be emitted.” Do not present the chip-deck's old ~3% utilization as a new measurement of this graph.

**Source:** [cost data](../fig2_sphinx_calibrated_20261103/bandwidth.csv), [figure-E provenance](make_figures.py). **Transition:** “So the numerator must be useful tokens, and the denominator must include everything.”

### 4. Optimize useful tokens per complete round

**Time:** 3:00–4:30. **Visual:** equation plus a three-row accounting table.

`S = A × Tplain / (Tdraft + Tverify + Tstate/control)`

| Term | Includes |
|---|---|
| A | Committed tokens, counting the target root/correction once |
| Draft | Proposals, feature carry/catch-up, required heads |
| Remaining round | Verification, selection, KV/state commit and control |

**Say:** “For variable rounds we sum times and output tokens before dividing. Drafting can improve A and still lose overall. Quantization can improve absolute throughput and still reduce the relative speculative multiplier.” State the fixed-round formula is a simplification, not the full variable-round estimator.

**Transition:** “This equation connects the otherwise scattered experiments.”

### 5. The repo explores four connected questions

**Time:** 4:30–6:00. **Visual:** table; no performance numbers from incompatible studies.

| Question | Exploration |
|---|---|
| Can we generate useful candidates? | Standard SD, Medusa, EAGLE, DFlash/DDTree; lookup and forecast pilots |
| Which candidates are worth checking? | Tree size/depth/width, branch analysis, stopping and policy search |
| What does Sphinx charge? | Compiler mapping, precision/bandwidth/feed sweeps and component accounting |
| Is the resulting configuration valid? | Scale isolation, cache state, live exactness checks, target/typical quality |

**Say:** “I won't show every experiment chronologically. I'll show which result changed the next decision.” Mention earlier Vicuna/model screens as history, current Llama-3.1-8B-Instruct as the core study.

**Source:** [ledger](../../deliverables/research_map_20261027/experiment_ledger.md). **Transition:** “Here is the minimum method background needed to read the results.”

### 6. Methods differ in prediction quality and serial work

**Time:** 6:00–8:00. **Visual:** explanatory table, not a mixed-era numerical leaderboard.

| Method family | Proposal mechanism | Cost consequence |
|---|---|---|
| Lookup | Copy a matching continuation | Low neural cost; depends on repetition |
| Conventional SD | Small LM predicts token by token | Sequential draft passes |
| Medusa | Multiple heads on target features | Parallel guesses; head cost matters |
| EAGLE | Feature-conditioned recurrent drafting | Tree coverage, but depth adds serial passes/carry |
| DFlash + DDTree | One parallel block proposal; select a prefix-closed tree | One neural drafting pass plus selection; branch assumptions affect quality |

**Say:** “All are ways to spend work producing candidates that the target must check. The recurrent-versus-parallel distinction will matter more than the model name. DDTree assembles high-scoring branches from positional proposal distributions; it does not magically make every branch correct.” Typical acceptance changes the acceptance/output contract, so introduce it with quality later.

**Transition:** “Now separate what was measured from what was priced.”

### 7. Our evidence joins behavior with execution cost

**Time:** 8:00–9:30. **Visual:** evidence table.

| Behavior evidence | Cost evidence | Joined result |
|---|---|---|
| Proposal replay on saved sequential references; live runs where available | Target/draft/carry shapes compiled with Voyager | Modeled time per committed token |

**On screen:** 16 shared first-turn prompts, ≤160 tokens; best tested shapes chosen on that set; fake-quant NF4 oracle, not live exact hardware execution.

**Say:** “The current headline comparison uses one cohort and prompt template. The 80-prompt DFlash search is a separate cross-validated result. Earlier BF16/quantized rows sometimes borrowed acceptance or changed workloads; those stay out of this core chart.” State one-layer ×32 extrapolation, fixed context1024/cache2048, dense attention, no native KIVI. Compiler calibration is partial, not chip validation.

**Source:** [comparison protocol](../sphinx_vllm_methods_20261113/README.md). **Transition:** “Within those limits, what is the current ordering?”

### 8. One-pass tree drafting currently wins the modeled comparison

**Time:** 9:30–11:00. **Visual:** new figure 01.

![Current comparison](figures_20261117/01_current_comparison.png)

**On screen:** NF4: DFlash chain 20.5, EAGLE tree 24.8, DFlash tree 26.6 tokens/s; cost per output token explains the ordering.

**Say:** “At NF4 N40, target cost is identical for the two tree methods. DFlash has about 28 ms draft cost, EAGLE about 39 ms including carry, with very similar yield. This is the concrete advantage. It is a modeled lead on tested configurations, not a proven universal algorithm ranking.”

**Transition:** “But both methods lose a large fraction of their BF16 speculative multiplier. Why?”

### 9. Quantization changes three terms in the speedup equation

**Time:** 11:00–12:30. **Visual:** new figure 02.

![Fixed-shape factorization](figures_20261117/02_factor_decomposition.png)

**On screen:** Fixed N40 DFlash: acceptance ×0.973; plain time ×0.297; inverse round time ×1.889.

**Say:** “Acceptance barely falls here. The plain baseline becomes much faster than the speculative round does. This exact accounting explains the multiplier loss without changing tree size. The intermediate points are algebra, not experiments.”

**Transition:** “That explains why two separately impressive speedups cannot simply be reused together.”

### 10. The BF16 speculative multiplier does not transfer unchanged

**Time:** 12:30–14:00. **Visual:** three equations/table; avoid a seven-basis plot before explaining normalization.

| Quantity | Current modeled value |
|---|---:|
| NF4 plain vs BF16 plain | 3.37× |
| BF16 DFlash-tree vs BF16 plain | 3.85× |
| NF4 DFlash-tree vs NF4 plain | 2.06× |
| Combined vs BF16 plain | 3.37 × 2.06 = **6.96×**, not 3.37 × 3.85 = 12.98× |

**Say:** “Multiplication still holds when the baselines match. What fails is independence: the speculative multiplier is different after quantization.” All numbers are best tested block-13 shapes, 16-prompt summary; the preceding fixed-shape chart uses N40 for both precisions.

**Optional visual:** [original figure C](figC_speedups_do_not_multiply.png), only with the clarified interpretation and same-bandwidth baseline note. **Transition:** “The cost curve reveals the hardware reason.”

### 11. The largest NF4 cost increase is at N1→N2

**Time:** 14:00–16:00. **Visual:** new figure 09, focus on the left panel.

![Verification dispatch](figures_20261117/09_ingest_mechanism.png)

**On screen:** NF4 77.6→132.1 ms at N1→N2; only about 21 ms more through N64; BF16 has no comparable jump.

**Say:** “A roofline-only explanation suggests gradual compute growth. Here the striking event is engine dispatch. Linear projections use the MVU for one row and the matrix array for multiple rows. The cost of entering that path matters before we even ask how many additional rows to use.”

**Transition:** “What differs between those engines in the current model?”

### 12. DRAM bytes and array weight delivery are different limits

**Time:** 16:00–18:00. **Visual:** same figure 09, now right panel; add small rate table.

| At 1 GHz, 64 GB/s | Nominal DRAM supply | Modeled array fill |
|---|---:|---:|
| BF16 | 32 weights/cycle | 64 weights/cycle |
| NF4 | 128 weights/cycle | 64 weights/cycle |

**Say:** “Compression reduces bytes, but the array still takes in weights at its modeled row rate. Once supply outruns that rate, smaller weights do not deliver the same reduction in verification time. The right panel organizes the saved precision/bandwidth points by this mismatch.” Rates omit metadata; scheduling/dequantization change magnitudes. Avoid “all quantization effects are explained by this one law.”

**Transition:** “The matrix path has calibration evidence, but the comparison baseline still has one important unresolved contract.”

### 13. The baseline still needs a hardware calibration answer

**Time:** 18:00–19:30. **Visual:** new figure 07.

![MVU baseline sensitivity](figures_20261117/07_mvu_sensitivity.png)

**On screen:** Confirm sustained NF4 MVU feed; distinguish baseline-only sensitivity from repricing the system.

**Say:** “The compiler's N1 consumption and the HLS channel description don't yet give us one confirmed sustained rate. This graph varies only N1 cost. The split changes while the total stays fixed by construction. If the hardware answer also changes draft or verification kernels, we must reprice them; I am not claiming total performance is invariant.”

**Ask to retain:** representative N1/N≥2 Calibration rows and hardware owner. **Transition:** “Within the current cost basis, what configuration choices does the model actually suggest?”

### 14. The best tree depends on the cost curve

**Time:** 19:30–21:00. **Visual:** new figure 04.

![Tree budget](figures_20261117/04_tree_budget.png)

**On screen:** BF16/64: N56; NF4/64: N40; NF4/32 or 2× feed: N24; these are sampled optima/plateaus.

**Say:** “Acceptance keeps rising after throughput peaks. The preferred budget changes because additional output has to pay the marginal cost of that hardware path. A larger fixed verification overhead can make a larger tree worthwhile to amortize it.” The 80-prompt search separately finds about 2.04× NF4 speedup; do not treat 2.04 vs 2.06 as a gain/regression.

**Transition:** “Also, a larger multiplier does not always mean the system got faster.”

### 15. More relative speedup can mean less absolute throughput

**Time:** 21:00–22:30. **Visual:** new figure 03.

![Absolute vs relative](figures_20261117/03_absolute_vs_relative.png)

**On screen:** NF4 64→32 GB/s: 2.06→3.36× but 26.6→22.7 tokens/s; INT8 requires measured acceptance; faster feed remains hypothetical.

**Say:** “Bandwidth is a diagnostic here. I am not recommending slower memory. INT8 nearly ties NF4 in projected absolute throughput, which motivates measuring its acceptance and quality rather than assuming four bits must win.” The 2× feed is an explanatory control, not a chip redesign promised by this project.

**Transition:** “The hardware curves also tell us how to interpret the ideas that did not work.”

### 16. More speculative work did not guarantee useful progress

**Time:** 22:30–24:30. **Visual:** new figure 05.

![Negative experiments](figures_20261117/05_negative_experiments.png)

**On screen:** Deeper/copy trees lost on cost; endpoint coverage did not fix forecasting; useful conditioning is the next question.

**Say:** “Depth 9 gained about 2.2% in committed tokens but lost about 9.6% throughput on its historical matched basis. Copying saved only two rounds. In a separate BF16 pilot, the best endpoint grid got 2.20 tokens versus 3.57 for ordinary DFlash; it would need 38% lower complete round time just to tie. That is why I would test known-bonus conditioning before adding more forecast rows.” Keep the two study bases separate. These small adaptations do not refute a pretrained forecasting architecture.

**Transition:** “Some of the most useful experiments were about the numerical state, not the proposal tree.”

### 17. Precision changes proposal quality and state semantics

**Time:** 24:30–25:30. **Visual:** three-row evidence table; the draft-precision plot is backup.

| Exploration | Lesson |
|---|---|
| Drafter/activation precision | Precision-cost/acceptance tradeoff is model-dependent; expensive BF16 drafting lost the tested controlled pairs. |
| Canonical scale state and branch isolation | Masking does not by itself prevent shared-scale contamination. |
| Precision-diverse branches / KV refinement | No established improvement over the selected controls in those screens. |

**Say:** “Changing precision may change the reference model and the persistent cache state. A fix that changes scaling rules is a new numerical preset, not automatically the same target implemented faster.” Historical E26–E35 details stay in backup.

**Transition:** “That means we need two separate checks: quality of the numerical target and exactness of execution.”

### 18. The first quality study is informative but inconclusive

**Time:** 25:30–27:30. **Visual:** new figure 06.

![Quality intervals](figures_20261117/06_quality_intervals.png)

**On screen:** NF4 vs BF16: −0.31 [−0.94,+0.19], n16; BF16 typical N64: −0.17 [−0.69,+0.36], n64; zero-crossing is not equivalence.

**Say:** “This was added November 17 and supersedes the old 'quality not measured' statement. We have a pilot, not a quality guarantee. Typical is a lossy mode. The coding-category decline deserves executable checks; it is one exploratory category among eight. Judgments use one pass and truncated first-turn answers, so the limits matter.” NF4 typical speedup elsewhere is estimated from other acceptance runs; do not join it to these quality means as a certified matched frontier.

**Transition:** “Even acceptable answer quality would not certify a lossless decoding implementation.”

### 19. Oracle acceptance does not certify live exactness

**Time:** 27:30–29:00. **Visual:** distinction table.

| Replay establishes | Live verification must establish |
|---|---|
| Proposed path matches a saved sequential reference | Tree execution, numerical scales, KV state and commit produce that same reference |

**On screen:** Six saved NF4 tree checks diverged; shared INT6 scales can cross branch boundaries; fix and test the full numerical contract.

**Say:** “A masked speculative value was shown to change a committed attention result through a shared scale. That proves a mechanism, not the cause of every mismatch. We also have floating-point backend/output mismatches to diagnose. Primitive token-local tests help, but they are not a full-model pass.”

**Source:** [correctness audit](../../deliverables/eagle_acceptance_20261013/report.md). **Transition:** “And after correctness, the ranking still needs the missing time terms.”

### 20. Omitted overhead can reverse a modest method lead

**Time:** 29:00–30:30. **Visual:** new figure 08.

![Overhead sensitivity](figures_20261117/08_overhead_sensitivity.png)

**On screen:** About 12.3 ms extra per DFlash round erases its current NF4 lead if EAGLE cost stays fixed; measure both sides.

**Say:** “This is an error budget, not a controller benchmark. It tells us the accuracy the comparison needs. Each method's state/control cost must be divided by its own yield; equal added milliseconds per round are not necessarily equal cost per output token.”

**Transition:** “So what can we say today, and what remains before a recommendation?”

### 21. We have an explanation; the recommender is not yet validated

**Time:** 30:30–31:30. **Visual:** status table.

| Supported now | Pending |
|---|---|
| Measured proposal behavior, compiler cost trends, multiple explored design axes | Calibrated full hardware contract and live exactness |
| A conditional rate-mismatch explanation and latency-only candidates | Complete costs, peak memory, broader quality and energy coverage |
| Useful negative results | Frozen selection and untouched recommendation evaluation |

**Say:** “The result is more than a method benchmark, but less than an end-to-end validated optimizer. That is a productive place for a group presentation: the next experiments have clear decision value.”

### 22. Close the validation gaps before widening the search

**Time:** 31:30–33:00. **Visual:** ordered table, not a calendar promise.

| Gate | Deliverable |
|---|---|
| Contract | Frozen manifest and new evaluation split; MVU/matrix calibration |
| Validity | Live BF16/NF4 paths against declared numerical reference |
| Complete comparison | Cost + peak memory + quality + energy coverage table |
| Recommendation | Feasible frontier and held-out regret vs best tested feasible choice |

**Say:** “Start with plain, chain, EAGLE and DFlash-tree at BF16/NF4 on fixed Sphinx. Measure INT8 next because its near-tie could change the precision choice. Include energy only to the extent our model actually covers it.” Give stop/go outcomes: invalid numerical path remains oracle-only; uncertain hardware gets bounded results; infeasible query returns no recommendation.

### 23. Three decisions would unblock the next stage

**Time:** 33:00–34:00. **Visual:** three questions.

- Who can confirm the sustained NF4 MVU feed and representative matrix calibration?
- Preserve the current quantizer exactly, or evaluate a new branch-isolated preset with its own quality measurements?
- Agree on the fixed-Sphinx validation/evaluator scope, and identify usable energy inputs?

**Say:** “I would prioritize these over another method sweep. Each can change what the headline means or which configuration is feasible.”

### 24. Useful tokens must earn their complete execution cost

**Time:** 34:00–35:00. **Visual:** three takeaways and the original question.

- Quantization changes the relative economics of drafting and verification.
- Current cost curves favor different trees; extra candidates and deeper predictions can lose.
- Next: validate numerical/hardware contracts and complete the comparison before recommending configurations.

**Close:** “We have moved from finding unused compute to deciding which useful tokens are worth computing. The next contribution is a valid, explainable choice on a fixed numerical and hardware basis.”

**Discussion:** 35:00–40:00. Keep slide 23 accessible.

## Backup slides and a 40-minute speaking variant

For **40 minutes speaking**, insert B1 after slide 14 (+2 min), B2 after slide 16 (+1 min), and B3 after slide 18 (+2 min). Discussion is then outside the 40 minutes. Do not add all backups.

| Backup | Purpose and message | Figure/source | Caveat |
|---|---|---|---|
| B1 — Which branches are useful? | Side branches matter, but most unused nodes lie below rejected parents. Explain conditional coverage versus emitted tokens. | [rank attribution](../../deliverables/eagle_branch_analysis_20261014/figures/01_rank_attribution.png), [waste](../../deliverables/eagle_branch_analysis_20261014/figures/02_waste_and_stop_reasons.png) | Historical 12-prompt quantized oracle; approximate CPU replay; not November acceptance. |
| B2 — Why not keep a BF16 drafter? | In tested controlled pairs, acceptance changes are small relative to cost. | [draft precision](../../deliverables/eagle_acceptance_20261013/figures/07_drafter_precision.png) | Three historical configurations; does not settle every precision preset. |
| B3 — Does typical hurt coding? | Overall average can hide category effects; motivate executable tests. | [quality overview](../typical_quality_20261117/fig_quality_overview.png), [summary](../typical_quality_20261117/summary.md) | Eight coding questions, one judge, eight categories inspected; no equivalence claim. Speed/quality joins in overview are not a fully matched frontier. |
| B4 — How much DFlash tuning helped | Separate chain→tree gain from tiny incremental policy tuning. | [policy ladder](../dflash_ddtree_opt_20261112/figC_ladder.png) | Saved ladder/generator use measured NF4 oracle acceptance for NF4 groups; the README description is stale. Sixteen-prompt display, with separate policy-selection protocol. |
| B5 — Does prompt template change ranking? | Narrower BF16 lead under EAGLE's system template; NF4 lead persists in this screen. | [template check](../dflash_ddtree_opt_20261112/figE_templates.png) | Sixteen prompts, selected best shapes; references not always token-identical across stacks. |
| B6 — Is this also seen on a GPU? | Small vLLM sweep gives a qualitative cross-check. | [GPU throughput](../sphinx_vllm_methods_20261113/fig4_vllm_throughput_speedup.png) | Five questions, RTX PRO 6000 despite stale L4 metadata, chains, different checkpoints and BF16 drafters. INT8 kernel confound. Not a controlled architecture comparison. |
| B7 — What about earlier methods? | Historical Medusa/EAGLE/standard-SD results explain the exploration sequence. | [project arc](figA_project_arc.png) | Mixed models, precision acceptance and compiler eras; no longitudinal improvement claim. |
| B8 — Could hardware changes help? | Wider/faster-feed arrays are explanatory sensitivities. | [iso-area figure](../fig2_sphinx_calibrated_20261103/out_isoarea/isoarea_plain.png) | Area proxy and modeled hardware; not synthesized design, fixed-Sphinx scope unchanged. |
| B9 — What resources look idle? | Old phase/resource traces motivated overlap ideas. | [resource occupancy](../../research2/specmquant_20260929/briefing/c_resource_busy.png) | Pre-calibration schedule; occupancy is not useful utilization; idle DRAM alone does not prove legal overlap or available buffer capacity. |
| B10 — Why not conventional SD? | Sequential drafter expense and weaker agreement in small-model screens. | [SD report](../../deliverables/sd_acceptance_20261013/report.md), [current five-question table](../method_comparison_20261112/numbers.csv) | Different cohorts; cannot claim matched numerical superiority from current headline table. |
| B11 — What did numerical experiments establish? | Small isolation/state tests work; gains and target contracts are limited. | [ledger E26–E35](../../deliverables/research_map_20261027/experiment_ledger.md#e26) | Primitive/full-model probes do not validate a deployed tree decoder; encoding savings are not whole-model speedups. |
| B12 — What does oracle replay mean? | Fixed-boundary fidelity differs from free-running policy replay. | [replay provenance](../fig2_sphinx_calibrated_20261103/eagle3_replay_rows_20261103.md) | Earlier CPU replay has ~3% quantized acceptance uncertainty; newer cohort must retain its own provenance. |

## Questions likely to come from the group

**“Is 6.96× measured on the chip?”** No. It combines measured fake-quant oracle behavior with compiler-modeled costs. No silicon throughput is claimed.

**“Why is N2 BF16 faster than N1?”** The engine/schedule changes. Explain the saved dispatch and verify with kernel calibration; do not force a monotonically increasing roofline interpretation onto the schedule.

**“Does the array mechanism establish novelty?”** It establishes a repo-grounded finding to validate. This presentation does not establish a literature-wide novelty claim. The contribution should be bounded to a validated mechanism/evaluator and useful configuration decisions.

**“Is DFlash really better?”** In the saved compatible table it has lower modeled time/token. The lead is small, shapes are selected in-sample, references are not always identical across stacks, and state/control costs are incomplete. Treat it as the leading tested candidate.

**“Why not always use INT8?”** Its projected near-tie is interesting but its acceptance is borrowed in this table, and deployable numerical support and quality must be established. Precision choice is precisely a question for the evaluator.

**“Why not use all spare rows?”** More rows can have low marginal target cost, but prediction errors, candidate dependencies, draft serial work, memory and selection cost remain. The negative experiments quantify this distinction.

**“Can you fix scales per token and claim exactness?”** Only against the newly declared quantizer if the change alters numerical semantics. Revalidate quality, compiler compatibility, persistent cache state and live output equivalence.

**“What would disprove the explanation?”** A confirmed MVU rate that reprices N1 enough to remove the jump; calibrated matrix costs inconsistent with the modeled fill; or complete execution costs dominated by other terms. The evaluation framework should remain useful even if the dominant mechanism changes.

**“What is the smallest useful next result?”** One fixed hardware/numerical manifest and a valid, complete comparison table; then a constrained choice evaluated on untouched prompts. No elaborate search algorithm is required first.

## Presenter guardrails

Use “modeled,” “oracle,” “fake-quant,” and “hypothetical” where needed, once clearly per figure. Avoid repeatedly apologizing for the same limitation. Do not call attention-mask isolation numerical equivalence; DRAM traffic energy; total streamed weights peak memory; a selected point a universal optimum; a zero-crossing quality interval equivalence; or 32 GB/s faster because its normalized speedup is larger. Keep physical chip specifications separate from assumed bandwidth/bank configuration.
