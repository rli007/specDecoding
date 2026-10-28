# Experiment ledger

Snapshot: October 27, 2026. The 49 entries are campaign families or derived analyses, not 49 independent trials. All numbers below are transcribed from the linked saved reports/summaries; this audit did not rerun experiments. Approximate values retain the source report’s rounding. The file census provides finer-grained discoverability.

“Projection” means acceptance joined with a compiler schedule, not measured chip or GPU serving throughput. “Counterfactual” and “bound” denote work not implemented as a complete decoder. A failed correctness check is retained as a result.

See [current configurations](current_testbench.md), [source excerpts](code_and_shapes.md), and [folder coverage](ledger_coverage.md).

| ID | Campaign | Evidence |
| --- | --- | --- |
| [E01](#e01) | Decoder correctness and smoke runs | functional / historical |
| [E02](#e02) | Medusa tree size and acceptance | numerical acceptance |
| [E03](#e03) | Early target/roofline and buffer sweeps | compiler projection / superseded |
| [E04](#e04) | Medusa five-head cost and precision | compiler + acceptance projection |
| [E05](#e05) | Full BF16 Vicuna baseline and isolated P=1 heads | compiler projection / partial sweep |
| [E06](#e06) | Selected quantized Medusa comparison | compiler + acceptance projection |
| [E07](#e07) | Conventional assisted decoding on Vicuna | numerical acceptance + compiler projection |
| [E08](#e08) | EAGLE-1 official reproduction and hardware accounting | official numerical acceptance + compiler projection |
| [E09](#e09) | Official Medusa-2 and EAGLE-3 follow-ups | official numerical acceptance + compiler projection |
| [E10](#e10) | Compiler revision rechecks | compiler regression |
| [E11](#e11) | Context and KV-traffic classification | compiler diagnostic |
| [E12](#e12) | Llama-2 small-drafter screen | FP16 acceptance + compiler projection |
| [E13](#e13) | Llama-2 breadth and lookup hybrids | FP16 acceptance + compiler projection |
| [E14](#e14) | Base Llama-3.1 drafter breadth | FP16 acceptance + compiler projection |
| [E15](#e15) | Instruct Llama-3.1 drafter breadth | FP16 acceptance + compiler projection |
| [E16](#e16) | Initial native quantization/KIVI acceptance audit | numerical acceptance / replay |
| [E17](#e17) | Matched standard-SD policy search | numerical acceptance + policy replay + projection |
| [E18](#e18) | Conventional SD tree/topology search | proposal replay + compiler projection |
| [E19](#e19) | Active-cache and repository efficiency audit | compiler counterfactual / diagnostic |
| [E20](#e20) | Confidence/margin stopping and codegen plan | numerical diagnostic + policy replay + projection |
| [E21](#e21) | EAGLE-3 search and quantized-verifier failure | oracle proposal replay + projection; failed live correctness |
| [E22](#e22) | Legacy Qwama fixed-k sweep | FP16 acceptance + compiler projection |
| [E23](#e23) | Matched Qwama quantized SD and quality | numerical acceptance + projection |
| [E24](#e24) | Diverse-workload standard-SD check | numerical acceptance + projection |
| [E25](#e25) | Fixed-vanilla matrix and two-qconfig tables | derived analysis |
| [E26](#e26) | Primitive scale isolation and copy-on-write | CPU numerical mechanism probe |
| [E27](#e27) | Residual-boundary removal upper bound | replay counterfactual |
| [E28](#e28) | Layer-wise precision repair diagnostic | CPU trained-checkpoint numerical probe |
| [E29](#e29) | Saved activation-precision rescue | paired replay + cost comparison |
| [E30](#e30) | Ideal roofline parameter grid | analytical counterfactual |
| [E31](#e31) | Compiler resource sensitivity | compiler projection / failed point |
| [E32](#e32) | Full-model canonical scale-state factoring | numerical mechanism + accounting |
| [E33](#e33) | Precision-diverse branches | numerical proposal diagnostic |
| [E34](#e34) | Precision pulse and cache memory | numerical mechanism probe |
| [E35](#e35) | Commit-time KV refinement in SD | actual diagnostic rollouts + ideal cost screen |
| [E36](#e36) | Controlled Sphinx mapping campaign | compiler shape/cost experiment |
| [E37](#e37) | Controlled hardware/layout ablations | compiler shape/cost experiment |
| [E38](#e38) | Kernel cost-model and batch-1 efficiency audit | source/schedule analysis |
| [E39](#e39) | Spare rows: lookup augmentation | proposal replay + compiler projection |
| [E40](#e40) | Spare rows: deeper EAGLE and reserved paths | proposal replay + compiler projection |
| [E41](#e41) | Shared-backbone forecast pilot | training + numerical proposal pilot |
| [E42](#e42) | Jacobi refinement pilot | numerical rollout |
| [E43](#e43) | Future features: endpoint grid and shared-target bank | training + oracle proposal replay |
| [E44](#e44) | Future-bank 37/61-row hardware anchors | compiler projection |
| [E45](#e45) | Standard-SD acceptance and waste audit | derived trace analysis / counterfactual |
| [E46](#e46) | EAGLE acceptance/utilization audit | derived trace analysis |
| [E47](#e47) | CPU EAGLE branch replay and failure taxonomy | numerical replay + derived analysis |
| [E48](#e48) | Direct 7B verification/compiler identity check | compiler regression |
| [E49](#e49) | Partial jobs, raw suites and infrastructure evidence | inventory / incomplete historical evidence |

<a id="e01"></a>
## E01. Decoder correctness and smoke runs

**When / evidence:** July–August · functional / historical.

**Setup:** HF manual versus library greedy/sampling, no-assistant/ngram controls, and local decoder smoke tests.

**Result:** Historical notes report agreement for the tested manual/HF paths; raw answer/trace files remain. These are functional checks, not accelerator throughput measurements.

**Interpretation and limits:** Not rerun in this audit; exact coverage varies by surviving log. Successful local decoder checks do not certify later quantized tree implementations.

**Saved report(s):**

- [README.md](/Users/rli7/Desktop/specDecoding/README.md)
- [CLAUDE.md](/Users/rli7/Desktop/specDecoding/CLAUDE.md)

**Data / schedules / traces:**

- [run_logs/archive](/Users/rli7/Desktop/specDecoding/run_logs/archive)
- [run_logs/latest_three_run_analysis.txt](/Users/rli7/Desktop/specDecoding/run_logs/latest_three_run_analysis.txt)
- [run_logs/medusa_mtbench_greedy_rerun_answers.jsonl](/Users/rli7/Desktop/specDecoding/run_logs/medusa_mtbench_greedy_rerun_answers.jsonl)
- [run_logs/medusa_mtbench_greedy_rerun_answers.traces.jsonl](/Users/rli7/Desktop/specDecoding/run_logs/medusa_mtbench_greedy_rerun_answers.traces.jsonl)
- [run_logs/medusa_mtbench_tree_rerun_answers.jsonl](/Users/rli7/Desktop/specDecoding/run_logs/medusa_mtbench_tree_rerun_answers.jsonl)
- [run_logs/medusa_mtbench_tree_rerun_answers.traces.jsonl](/Users/rli7/Desktop/specDecoding/run_logs/medusa_mtbench_tree_rerun_answers.traces.jsonl)
- [run_logs/vicuna_mtbench_baseline_rerun_answers.jsonl](/Users/rli7/Desktop/specDecoding/run_logs/vicuna_mtbench_baseline_rerun_answers.jsonl)
- [run_logs/vicuna_mtbench_baseline_rerun_answers.traces.jsonl](/Users/rli7/Desktop/specDecoding/run_logs/vicuna_mtbench_baseline_rerun_answers.traces.jsonl)

**Under the hood:** [code and shapes: chain](code_and_shapes.md#chain).

<a id="e02"></a>
## E02. Medusa tree size and acceptance

**When / evidence:** July–August · numerical acceptance.

**Setup:** Medusa trees of 4–64 nodes, greedy and typical acceptance; Vicuna workloads including 20 questions, two turns, 512-token caps.

**Result:** The saved greedy 64-node configuration yields about 2.40 committed tokens/step, versus about 2.51 for the assisted baseline in the cited comparison.

**Interpretation and limits:** Typical acceptance has a different output contract. Historical traces and prompt subsets must be matched before comparing means.

**Saved report(s):**

- [docs/voyager_medusa_results_2026-08-12.md](/Users/rli7/Desktop/specDecoding/docs/voyager_medusa_results_2026-08-12.md)
- [docs/plots/latency_breakdowns/README.md](/Users/rli7/Desktop/specDecoding/docs/plots/latency_breakdowns/README.md)

**Data / schedules / traces:**

- [run_logs/archive](/Users/rli7/Desktop/specDecoding/run_logs/archive)
- [run_logs/medusa_mtbench_greedy_rerun_answers.jsonl](/Users/rli7/Desktop/specDecoding/run_logs/medusa_mtbench_greedy_rerun_answers.jsonl)
- [run_logs/medusa_mtbench_greedy_rerun_answers.traces.jsonl](/Users/rli7/Desktop/specDecoding/run_logs/medusa_mtbench_greedy_rerun_answers.traces.jsonl)
- [run_logs/medusa_mtbench_tree_rerun_answers.jsonl](/Users/rli7/Desktop/specDecoding/run_logs/medusa_mtbench_tree_rerun_answers.jsonl)
- [run_logs/medusa_mtbench_tree_rerun_answers.traces.jsonl](/Users/rli7/Desktop/specDecoding/run_logs/medusa_mtbench_tree_rerun_answers.traces.jsonl)

**Under the hood:** [code and shapes: medusa](code_and_shapes.md#medusa).

<a id="e03"></a>
## E03. Early target/roofline and buffer sweeps

**When / evidence:** July–August · compiler projection / superseded.

**Setup:** Target width and hardware screens in milestone1, m1_probe and m1_quick; legacy array/scratchpad/vector settings.

**Result:** Early measured-by-compiler width curves depart from an ideal roofline; a knee near N ≈ 65 appeared in the legacy settings. Later hardware corrections changed the relevant comparisons.

**Interpretation and limits:** Early 2.5 MiB/64-wide assumptions and omitted head work are not the corrected Sphinx baseline. Retain these as mapping history, not current headline evidence.

**Saved report(s):**

- [docs/voyager_medusa_results_2026-08-12.md](/Users/rli7/Desktop/specDecoding/docs/voyager_medusa_results_2026-08-12.md)
- [docs/all_configs_and_isscc_comparison.md](/Users/rli7/Desktop/specDecoding/docs/all_configs_and_isscc_comparison.md)

**Data / schedules / traces:**

- [voyager_out/m1_probe](/Users/rli7/Desktop/specDecoding/voyager_out/m1_probe)
- [voyager_out/m1_quick](/Users/rli7/Desktop/specDecoding/voyager_out/m1_quick)
- [voyager_out/milestone1](/Users/rli7/Desktop/specDecoding/voyager_out/milestone1)
- [voyager_out/milestone1_64gbs](/Users/rli7/Desktop/specDecoding/voyager_out/milestone1_64gbs)
- [voyager_out/milestone1_64gbs_current](/Users/rli7/Desktop/specDecoding/voyager_out/milestone1_64gbs_current)
- [voyager_out/milestone1_64gbs_n128](/Users/rli7/Desktop/specDecoding/voyager_out/milestone1_64gbs_n128)

**Under the hood:** [code and shapes: compiler](code_and_shapes.md#compiler).

<a id="e04"></a>
## E04. Medusa five-head cost and precision

**When / evidence:** August 12 · compiler + acceptance projection.

**Setup:** Compile five proposal heads and combine their cost with target verification and saved acceptance; includes two-bit-head variants.

**Result:** The corrected NF4 comparison peaks at 1.872× for N = 32; the separately reported P = 1 treatment gives 1.881×. Two-bit heads did not automatically improve performance.

**Interpretation and limits:** Older plots omitting proposal-head cost are superseded. Head precision, number of projected rows and hardware corrections must travel with each number.

**Saved report(s):**

- [docs/voyager_medusa_results_2026-08-12.md](/Users/rli7/Desktop/specDecoding/docs/voyager_medusa_results_2026-08-12.md)

**Data / schedules / traces:**

- [voyager_out/milestone3_2bit_64gbs_current](/Users/rli7/Desktop/specDecoding/voyager_out/milestone3_2bit_64gbs_current)
- [voyager_out/milestone3_64gbs](/Users/rli7/Desktop/specDecoding/voyager_out/milestone3_64gbs)
- [voyager_out/milestone3_64gbs_current](/Users/rli7/Desktop/specDecoding/voyager_out/milestone3_64gbs_current)

**Under the hood:** [code and shapes: medusa_cost](code_and_shapes.md#medusa_cost).

<a id="e05"></a>
## E05. Full BF16 Vicuna baseline and isolated P=1 heads

**When / evidence:** August 13 · compiler projection / partial sweep.

**Setup:** Full 32-layer target and P = 1 Medusa heads at context 512.

**Result:** Full target baseline: 219.623101 ms. Isolated five-head P = 1 cost: 23.788240 ms, constant across the saved N = 1…128 head invocations. Broad sweeps include interrupted partial output.

**Interpretation and limits:** Do not count a partial directory as a completed width sweep; the head cost is independent of N only for the fixed P = 1 construction.

**Saved report(s):**

- [docs/voyager_medusa_results_2026-08-12.md](/Users/rli7/Desktop/specDecoding/docs/voyager_medusa_results_2026-08-12.md)

**Data / schedules / traces:**

- [voyager_out/medusa_p1_bf16_N64_ctx512_20260813-223309](/Users/rli7/Desktop/specDecoding/voyager_out/medusa_p1_bf16_N64_ctx512_20260813-223309)
- [voyager_out/medusa_p1_bf16_selected_isolated_ctx512_20260813](/Users/rli7/Desktop/specDecoding/voyager_out/medusa_p1_bf16_selected_isolated_ctx512_20260813)
- [voyager_out/medusa_p1_bf16_sweep_ctx512_20260813-225955](/Users/rli7/Desktop/specDecoding/voyager_out/medusa_p1_bf16_sweep_ctx512_20260813-225955)
- [voyager_out/medusa_p1_bf16_sweep_ctx512_20260813-231923](/Users/rli7/Desktop/specDecoding/voyager_out/medusa_p1_bf16_sweep_ctx512_20260813-231923)
- [voyager_out/vicuna_bf16_decode_ctx512_20260813-220519](/Users/rli7/Desktop/specDecoding/voyager_out/vicuna_bf16_decode_ctx512_20260813-220519)

**Under the hood:** [code and shapes: medusa_cost](code_and_shapes.md#medusa_cost).

<a id="e06"></a>
## E06. Selected quantized Medusa comparison

**When / evidence:** August 13 · compiler + acceptance projection.

**Setup:** Corrected context-512 target/head schedules in selected comparison runs.

**Result:** The completed selected comparison records a 74.003206 ms target baseline and 6.281248 ms quantized P = 1 head cost.

**Interpretation and limits:** The earlier selected-run folders include failed/incomplete attempts; use the completed 235830 result. This is not native NVFP4.

**Saved report(s):**

- [docs/voyager_medusa_results_2026-08-12.md](/Users/rli7/Desktop/specDecoding/docs/voyager_medusa_results_2026-08-12.md)

**Data / schedules / traces:**

- [voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235547](/Users/rli7/Desktop/specDecoding/voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235547)
- [voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235640](/Users/rli7/Desktop/specDecoding/voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235640)
- [voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235830](/Users/rli7/Desktop/specDecoding/voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235830)

**Under the hood:** [code and shapes: medusa_cost](code_and_shapes.md#medusa_cost).

<a id="e07"></a>
## E07. Conventional assisted decoding on Vicuna

**When / evidence:** August 14–16 · numerical acceptance + compiler projection.

**Setup:** k = 5, context-512 comparison with incremental draft and target costs.

**Result:** Mean committed tokens/step 2.511392; projected BF16 10.084 tok/s (2.214×) and quantized 17.940 tok/s (1.328×).

**Interpretation and limits:** Acceptance and cost precisions are not necessarily the same numerical implementation; early broad k sweeps and smoke outputs are separate artifacts.

**Saved report(s):**

- [docs/llama_assisted_sphinx_results.md](/Users/rli7/Desktop/specDecoding/docs/llama_assisted_sphinx_results.md)

**Data / schedules / traces:**

- [voyager_out/llama_assisted_k_sweep_ctx512_20260814](/Users/rli7/Desktop/specDecoding/voyager_out/llama_assisted_k_sweep_ctx512_20260814)
- [voyager_out/llama_assisted_sphinx_ctx512_20260814-004300](/Users/rli7/Desktop/specDecoding/voyager_out/llama_assisted_sphinx_ctx512_20260814-004300)
- [voyager_out/llama_assisted_sphinx_ctx512_20260814_smoke](/Users/rli7/Desktop/specDecoding/voyager_out/llama_assisted_sphinx_ctx512_20260814_smoke)
- [voyager_out/vicuna_assisted_sphinx_ctx512_20260816](/Users/rli7/Desktop/specDecoding/voyager_out/vicuna_assisted_sphinx_ctx512_20260816)

**Under the hood:** [code and shapes: chain](code_and_shapes.md#chain).

<a id="e08"></a>
## E08. EAGLE-1 official reproduction and hardware accounting

**When / evidence:** August 16 · official numerical acceptance + compiler projection.

**Setup:** Vicuna target, official EAGLE-1; draft frontier/carry costs.

**Result:** Official acceptance is 3.609177 committed tokens/step. Matched projection: BF16 11.974 tok/s (2.630×); quantized 21.126 tok/s (1.563×).

**Interpretation and limits:** Earlier local 3.119 acceptance is invalid as an official reproduction. Preserve incremental carry and frontier widths 4, 8, 8, 3, 2 in cost accounting.

**Saved report(s):**

- [docs/eagle1_sphinx_results.md](/Users/rli7/Desktop/specDecoding/docs/eagle1_sphinx_results.md)

**Data / schedules / traces:**

- [voyager_out/eagle1_comparison_ctx512_20260816](/Users/rli7/Desktop/specDecoding/voyager_out/eagle1_comparison_ctx512_20260816)
- [voyager_out/eagle1_target_bf16_ctx512_20260816](/Users/rli7/Desktop/specDecoding/voyager_out/eagle1_target_bf16_ctx512_20260816)
- [voyager_out/eagle1_target_quant_ctx512_20260816](/Users/rli7/Desktop/specDecoding/voyager_out/eagle1_target_quant_ctx512_20260816)
- [voyager_out/eagle_drafter](/Users/rli7/Desktop/specDecoding/voyager_out/eagle_drafter)
- [voyager_out/eagle_drafter_fp16_ctx512_20260816](/Users/rli7/Desktop/specDecoding/voyager_out/eagle_drafter_fp16_ctx512_20260816)
- [voyager_out/eagle_drafter_fp16_p5p6_ctx512_20260816](/Users/rli7/Desktop/specDecoding/voyager_out/eagle_drafter_fp16_p5p6_ctx512_20260816)
- [voyager_out/eagle_drafter_quant_p5p6_ctx512_20260816](/Users/rli7/Desktop/specDecoding/voyager_out/eagle_drafter_quant_p5p6_ctx512_20260816)

**Under the hood:** [code and shapes: eagle_legacy](code_and_shapes.md#eagle_legacy).

<a id="e09"></a>
## E09. Official Medusa-2 and EAGLE-3 follow-ups

**When / evidence:** August 16 · official numerical acceptance + compiler projection.

**Setup:** Separate official checkpoints/workloads with compiler-derived target/draft costs.

**Result:** Medusa-2: about 2.8887 tokens/step and 10.76 BF16 / 18.84 quantized tok/s. EAGLE-3: about 5.1289 tokens/step and 15.02 / 28.21 tok/s.

**Interpretation and limits:** Different targets and workload details prevent direct algorithm ranking; the saved follow-up report flags unresolved exact-output agreement on some turns.

**Saved report(s):**

- [docs/plots/latency_breakdowns/README.md](/Users/rli7/Desktop/specDecoding/docs/plots/latency_breakdowns/README.md)

**Data / schedules / traces:**

- [voyager_out/eagle3_drafter_bf16_ctx512_20260816](/Users/rli7/Desktop/specDecoding/voyager_out/eagle3_drafter_bf16_ctx512_20260816)
- [voyager_out/eagle3_drafter_quant_ctx512_20260816](/Users/rli7/Desktop/specDecoding/voyager_out/eagle3_drafter_quant_ctx512_20260816)
- [voyager_out/eagle3_target_ctx512_20260816](/Users/rli7/Desktop/specDecoding/voyager_out/eagle3_target_ctx512_20260816)
- [voyager_out/followups_steps1_3_ctx512_20260816](/Users/rli7/Desktop/specDecoding/voyager_out/followups_steps1_3_ctx512_20260816)

**Under the hood:** [code and shapes: eagle_legacy](code_and_shapes.md#eagle_legacy).

<a id="e10"></a>
## E10. Compiler revision rechecks

**When / evidence:** August–September · compiler regression.

**Setup:** Recompile selected old best points from inferred 2fc1428b to 4c6579f; retain acceptance.

**Result:** Standard-SD projection changes 25.248646 → 25.238052 tok/s; EAGLE-3 28.208744 → 28.373705. A killed exit-137 sweep was retried at an isolated width.

**Interpretation and limits:** This checks compiler sensitivity, not new numerical acceptance. Distinguish completed retries from failed broad runs.

**Saved report(s):**

- [voyager_out/recompile_best_4c6579f/README.md](/Users/rli7/Desktop/specDecoding/voyager_out/recompile_best_4c6579f/README.md)
- [docs/voyager_run_provenance.md](/Users/rli7/Desktop/specDecoding/docs/voyager_run_provenance.md)

**Data / schedules / traces:**

- [voyager_out/compiler_recheck_4c6579f](/Users/rli7/Desktop/specDecoding/voyager_out/compiler_recheck_4c6579f)
- [voyager_out/recompile_best_4c6579f](/Users/rli7/Desktop/specDecoding/voyager_out/recompile_best_4c6579f)

**Under the hood:** [code and shapes: compiler](code_and_shapes.md#compiler).

<a id="e11"></a>
## E11. Context and KV-traffic classification

**When / evidence:** August 31 · compiler diagnostic.

**Setup:** 18 points: N = 1, 6, 60; C = 128, 1024, 2048; two precision settings.

**Result:** The old zero-KV-byte label concealed traffic attributed as weights. Context deltas are 4096 B/token/layer in BF16 and 1568 B/token/layer in the tested quantized graph.

**Interpretation and limits:** Traffic-label correction is not a new cache implementation. Quantized byte slopes include that graph’s representation; do not infer generic KV4 storage.

**Saved report(s):**

- [voyager_out/compiler_campaign_20260831/02_kv_context/summary.md](/Users/rli7/Desktop/specDecoding/voyager_out/compiler_campaign_20260831/02_kv_context/summary.md)

**Data / schedules / traces:**

- [voyager_out/compiler_campaign_20260831](/Users/rli7/Desktop/specDecoding/voyager_out/compiler_campaign_20260831)

**Under the hood:** [code and shapes: compiler](code_and_shapes.md#compiler).

<a id="e12"></a>
## E12. Llama-2 small-drafter screen

**When / evidence:** September 1 · FP16 acceptance + compiler projection.

**Setup:** AMD-135M, JackFram-160M/68M; k = 3, 5, 8; writing IDs81–85, two turns.

**Result:** At k = 8: AMD135 5.049 tokens/step, 2.534× quantized / 4.285× BF16 projected speedup; Jack160 5.089, 2.521× / 4.196×; Jack68 4.238, 2.354× / 3.955×.

**Interpretation and limits:** Five-question screen with repetitive base-model tails. Only 7/10 turns have identical FP16 continuations across configurations; width-sensitive argmax differs on three turns.

**Saved report(s):**

- [docs/llama2_draft_sweep_results_2026-09-01.md](/Users/rli7/Desktop/specDecoding/docs/llama2_draft_sweep_results_2026-09-01.md)

**Data / schedules / traces:**

- [run_logs/modal/gpu_suite_limit5_llama2_amd135](/Users/rli7/Desktop/specDecoding/run_logs/modal/gpu_suite_limit5_llama2_amd135)
- [run_logs/modal/gpu_suite_limit5_llama2_jack160](/Users/rli7/Desktop/specDecoding/run_logs/modal/gpu_suite_limit5_llama2_jack160)
- [run_logs/modal/gpu_suite_limit5_llama2_jack68](/Users/rli7/Desktop/specDecoding/run_logs/modal/gpu_suite_limit5_llama2_jack68)
- [voyager_out/llama2_draft_sweep_ctx512_20260901](/Users/rli7/Desktop/specDecoding/voyager_out/llama2_draft_sweep_ctx512_20260901)

**Under the hood:** [code and shapes: legacy_sweep](code_and_shapes.md#legacy_sweep).

<a id="e13"></a>
## E13. Llama-2 breadth and lookup hybrids

**When / evidence:** September 2 · FP16 acceptance + compiler projection.

**Setup:** Wider k sweep, small drafters and lookup-assisted hybrids; legacy context512/64 GB/s cost basis.

**Result:** AMD135 k = 14 projects about 39.17 tok/s; a lookup hybrid n64/g4/m3 about 53.24 tok/s in the saved breadth screen.

**Interpretation and limits:** Legacy accounting omits later catch-up corrections; repetitive tails strongly affect results. These are not comparable to the later native-quant/KIVI search.

**Saved report(s):**

- [docs/llama2_throughput_breadth_results_2026-09-02.md](/Users/rli7/Desktop/specDecoding/docs/llama2_throughput_breadth_results_2026-09-02.md)

**Data / schedules / traces:**

- [voyager_out/llama2_throughput_breadth_ctx512_20260902](/Users/rli7/Desktop/specDecoding/voyager_out/llama2_throughput_breadth_ctx512_20260902)

**Under the hood:** [code and shapes: legacy_sweep](code_and_shapes.md#legacy_sweep).

<a id="e14"></a>
## E14. Base Llama-3.1 drafter breadth

**When / evidence:** September 4 · FP16 acceptance + compiler projection.

**Setup:** Base 8B target, aligned 1B and 3B draft candidates plus community candidates.

**Result:** 1B peaks near 25.98 quantized tok/s at k = 12; BF16 best is about 10.17 at k = 5. The 3B projected upper bound is ≤19.97 tok/s; weak 340M/500M candidates fail the screen.

**Interpretation and limits:** Upper bounds are not measured attained throughput. Base-model response quality and old cost basis limit generalization.

**Saved report(s):**

- [docs/llama31_draft_breadth_results_2026-09-04.md](/Users/rli7/Desktop/specDecoding/docs/llama31_draft_breadth_results_2026-09-04.md)

**Data / schedules / traces:**

- [voyager_out/llama31_draft_breadth_ctx512_20260904](/Users/rli7/Desktop/specDecoding/voyager_out/llama31_draft_breadth_ctx512_20260904)

**Under the hood:** [code and shapes: legacy_sweep](code_and_shapes.md#legacy_sweep).

<a id="e15"></a>
## E15. Instruct Llama-3.1 drafter breadth

**When / evidence:** September 4 · FP16 acceptance + compiler projection.

**Setup:** Instruct target with aligned 1B-Instruct and 3B alternatives.

**Result:** 1B-Instruct best: 19.42 quantized tok/s at k = 5 and 8.08 BF16 at k = 4. The 3B upper bound is ≤16.48 tok/s.

**Interpretation and limits:** Do not combine this acceptance with the base-target results as if only draft size changed.

**Saved report(s):**

- [docs/llama31_instruct_draft_breadth_results_2026-09-04.md](/Users/rli7/Desktop/specDecoding/docs/llama31_instruct_draft_breadth_results_2026-09-04.md)

**Data / schedules / traces:**

- [voyager_out/llama31_instruct_draft_breadth_ctx512_20260904](/Users/rli7/Desktop/specDecoding/voyager_out/llama31_instruct_draft_breadth_ctx512_20260904)

**Under the hood:** [code and shapes: legacy_sweep](code_and_shapes.md#legacy_sweep).

<a id="e16"></a>
## E16. Initial native quantization/KIVI acceptance audit

**When / evidence:** September 7 · numerical acceptance / replay.

**Setup:** Recheck old conclusions under deployed-style quantization and KIVI2/residual128.

**Result:** Reported committed tokens/verification: AMD/7B 6.684 and 1B/8B 6.132 versus an older 8B value of 7.250; width 64 lookup replay gives 10.199 and 4.890 for the two targets.

**Interpretation and limits:** No matched end-to-end rate follows from these means alone. This audit motivated the later matched searches.

**Saved report(s):**

- [docs/repo_review_throughput_2026-09-07.md](/Users/rli7/Desktop/specDecoding/docs/repo_review_throughput_2026-09-07.md)

**Data / schedules / traces:**

- [scratch/repo_review_20260907/acceptance_audit.json](/Users/rli7/Desktop/specDecoding/scratch/repo_review_20260907/acceptance_audit.json)

**Under the hood:** [code and shapes: chain](code_and_shapes.md#chain).

<a id="e17"></a>
## E17. Matched standard-SD policy search

**When / evidence:** September 7 · numerical acceptance + policy replay + projection.

**Setup:** Ten draft/precision configurations ×302 policies; 32 GB/s, 1.75 MiB, C1024, S2048, KIVI2; five writing questions.

**Result:** Frozen 7B heuristic4_32: 35.32 tok/s and held-out 40.83 versus 35.00 fixed control on selection data. Frozen 8B recent4_12/.8: 16.56 and held-out 23.61 versus 23.57 control. Screen maxima 35.38/16.82 are not the same frozen configurations.

**Interpretation and limits:** Small gains and consumed holdouts require fresh confirmation. Draft precision can improve agreement despite similar cost; screen winner and selected policy must remain distinct.

**Saved report(s):**

- [docs/standard_sd_search_results_2026-09-07.md](/Users/rli7/Desktop/specDecoding/docs/standard_sd_search_results_2026-09-07.md)

**Data / schedules / traces:**

- [run_logs/standard_sd_search_20260907](/Users/rli7/Desktop/specDecoding/run_logs/standard_sd_search_20260907)
- [voyager_out/standard_sd_search_20260907](/Users/rli7/Desktop/specDecoding/voyager_out/standard_sd_search_20260907)

**Under the hood:** [code and shapes: chain](code_and_shapes.md#chain).

<a id="e18"></a>
## E18. Conventional SD tree/topology search

**When / evidence:** September 7 · proposal replay + compiler projection.

**Setup:** 2, 139 topologies/controllers across three drafts; explicit runtime masks/positions.

**Result:** 7B/160M tree 34.15 versus chain35.32 tok/s (−3.3%); 68M approximately ties at31.05. 8B tree17.32 versus 16.56 (+4.6%) on selection, but −3.7% on held-out. Alternate8B17.69 was not the tuning-selected winner.

**Interpretation and limits:** More candidates do not ensure benefit; tree depth, drafting work and holdout variance matter. Tree numerical validity must be considered independently.

**Saved report(s):**

- [docs/standard_sd_tree_search_results_2026-09-07.md](/Users/rli7/Desktop/specDecoding/docs/standard_sd_tree_search_results_2026-09-07.md)

**Data / schedules / traces:**

- [run_logs/standard_sd_tree_search_20260907](/Users/rli7/Desktop/specDecoding/run_logs/standard_sd_tree_search_20260907)
- [voyager_out/standard_sd_tree_search_20260907](/Users/rli7/Desktop/specDecoding/voyager_out/standard_sd_tree_search_20260907)

**Under the hood:** [code and shapes: tree](code_and_shapes.md#tree).

<a id="e19"></a>
## E19. Active-cache and repository efficiency audit

**When / evidence:** September 7 · compiler counterfactual / diagnostic.

**Setup:** Change allocated attention length, folding, vector/buffer settings and cache precision controls.

**Result:** S2048 → 1152: 7B/N17 166.47 → 148.41 ms, 8B/N17 172.65 → 157.41 ms, EAGLE/N24 166.20 → 152.66 ms. Conditional EAGLE projection20.24 → 21.62 tok/s. KIVI split172.65 ms, split-BF16 174.17, full BF16/no split with changed attention161.19.

**Interpretation and limits:** The last comparison changes more than storage precision. Shorter active-cache graph is not a validated deployed optimization; count fold and runtime bucket costs.

**Saved report(s):**

- [docs/repo_efficiency_audit_2026-09-07.md](/Users/rli7/Desktop/specDecoding/docs/repo_efficiency_audit_2026-09-07.md)

**Data / schedules / traces:**

- [voyager_out/repo_efficiency_20260907](/Users/rli7/Desktop/specDecoding/voyager_out/repo_efficiency_20260907)

**Under the hood:** [code and shapes: compiler](code_and_shapes.md#compiler).

<a id="e20"></a>
## E20. Confidence/margin stopping and codegen plan

**When / evidence:** September 7 · numerical diagnostic + policy replay + projection.

**Setup:** 192 policies; 34, 816 off-path neural forwards and 10, 240 matching-prefix statistics; bounded stopping controllers.

**Result:** Selected projections: 7B37.19 versus 35.32; 8B18.49 versus 16.56 tok/s. Margin controls35.90/17.63. A later k≤4 restriction drops to27.73/15.41. Context-bucket code emission succeeded.

**Interpretation and limits:** The 10µs controller charge is assumed, not measured. Code emission is not a deployed-chip test; off-path calls are collection cost, not online algorithm cost.

**Saved report(s):**

- [docs/standard_sd_stopping_and_chip_plan_2026-09-07.md](/Users/rli7/Desktop/specDecoding/docs/standard_sd_stopping_and_chip_plan_2026-09-07.md)

**Data / schedules / traces:**

- [run_logs/standard_sd_stopping_20260907](/Users/rli7/Desktop/specDecoding/run_logs/standard_sd_stopping_20260907)
- [voyager_out/standard_sd_stopping_20260907](/Users/rli7/Desktop/specDecoding/voyager_out/standard_sd_stopping_20260907)

**Under the hood:** [code and shapes: stopping](code_and_shapes.md#stopping).

<a id="e21"></a>
## E21. EAGLE-3 search and quantized-verifier failure

**When / evidence:** September 7 · oracle proposal replay + projection; failed live correctness.

**Setup:** 19 initial configurations, 22 neighbors, 6 controllers, 3 BF16-draft checks and19 BF16 screen points; Instruct target, BF16 persistent cache.

**Result:** Frozen N24/D5/K6:20.24 tok/s versus N60/D5/K10:19.53 (+3.6%); held-out +2.3%, paired interval[−3.1%, 9.7%]. Alternate N28 gives20.32. All6 live quantized verification cases disagree with sequential output. A BF16 drafter raises acceptance3.72 → 3.76 but reduces projected rate19.55 → 14.26.

**Interpretation and limits:** Oracle replay measures proposal efficiency, not a correct live quantized decoder. Masked sibling scale coupling is a demonstrated failure. Standard-SD base/KIVI results are not matched controls.

**Saved report(s):**

- [docs/eagle3_search_results_2026-09-07.md](/Users/rli7/Desktop/specDecoding/docs/eagle3_search_results_2026-09-07.md)

**Data / schedules / traces:**

- [run_logs/eagle3_search_20260907](/Users/rli7/Desktop/specDecoding/run_logs/eagle3_search_20260907)
- [run_logs/modal_eagle3_weights_nf4_20261014](/Users/rli7/Desktop/specDecoding/run_logs/modal_eagle3_weights_nf4_20261014)
- [voyager_out/eagle3_search_20260907](/Users/rli7/Desktop/specDecoding/voyager_out/eagle3_search_20260907)

**Under the hood:** [code and shapes: eagle](code_and_shapes.md#eagle).

<a id="e22"></a>
## E22. Legacy Qwama fixed-k sweep

**When / evidence:** September 8 · FP16 acceptance + compiler projection.

**Setup:** Qwama0.5B → base8B; writing/mixed subsets; context512, 64 GB/s, 2 MiB.

**Result:** Writing optimum k11:31.15 quantized/13.55 BF16 tok/s; mixed k10:32.48/14.26; pooled quantized k12:31.55, robust k10:31.50. Pooled BF16 k10:13.83.

**Interpretation and limits:** Legacy FP16 agreement is reused for quantized timing. Width-sensitive output termination and repetitive tails limit tiny ranking differences.

**Saved report(s):**

- [docs/qwama_llama31_k_sweep_results_2026-09-08.md](/Users/rli7/Desktop/specDecoding/docs/qwama_llama31_k_sweep_results_2026-09-08.md)

**Data / schedules / traces:**

- [run_logs/modal/qwama_llama31_8b_diverse5_k10](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k10)
- [run_logs/modal/qwama_llama31_8b_diverse5_k11](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k11)
- [run_logs/modal/qwama_llama31_8b_diverse5_k12](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k12)
- [run_logs/modal/qwama_llama31_8b_diverse5_k13](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k13)
- [run_logs/modal/qwama_llama31_8b_diverse5_k14](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k14)
- [run_logs/modal/qwama_llama31_8b_diverse5_k15](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k15)
- [run_logs/modal/qwama_llama31_8b_diverse5_k18](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k18)
- [run_logs/modal/qwama_llama31_8b_diverse5_k3](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k3)
- [run_logs/modal/qwama_llama31_8b_diverse5_k32](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k32)
- [run_logs/modal/qwama_llama31_8b_diverse5_k5](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k5)
- [run_logs/modal/qwama_llama31_8b_diverse5_k7](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k7)
- [run_logs/modal/qwama_llama31_8b_diverse5_k8](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k8)
- [run_logs/modal/qwama_llama31_8b_diverse5_k9](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_diverse5_k9)
- [run_logs/modal/qwama_llama31_8b_writing5_k10](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k10)
- [run_logs/modal/qwama_llama31_8b_writing5_k11](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k11)
- [run_logs/modal/qwama_llama31_8b_writing5_k12](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k12)
- [run_logs/modal/qwama_llama31_8b_writing5_k13](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k13)
- [run_logs/modal/qwama_llama31_8b_writing5_k14](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k14)
- [run_logs/modal/qwama_llama31_8b_writing5_k15](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k15)
- [run_logs/modal/qwama_llama31_8b_writing5_k18](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k18)
- [run_logs/modal/qwama_llama31_8b_writing5_k3](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k3)
- [run_logs/modal/qwama_llama31_8b_writing5_k32](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k32)
- [run_logs/modal/qwama_llama31_8b_writing5_k5](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k5)
- [run_logs/modal/qwama_llama31_8b_writing5_k7](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k7)
- [run_logs/modal/qwama_llama31_8b_writing5_k8](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k8)
- [run_logs/modal/qwama_llama31_8b_writing5_k9](/Users/rli7/Desktop/specDecoding/run_logs/modal/qwama_llama31_8b_writing5_k9)
- [voyager_out/qwama_llama31_k_sweep_ctx512_20260908](/Users/rli7/Desktop/specDecoding/voyager_out/qwama_llama31_k_sweep_ctx512_20260908)

**Under the hood:** [code and shapes: legacy_sweep](code_and_shapes.md#legacy_sweep).

<a id="e23"></a>
## E23. Matched Qwama quantized SD and quality

**When / evidence:** September 8 · numerical acceptance + projection.

**Setup:** Same 32 GB/s, 1.75 MiB, C1024, KIVI2 basis as standard-SD; fixed tokenizer/vocabulary handling.

**Result:** Frozen recent4_8/.6:17.20 tok/s writing and16.26 mixed; screen maximum17.53; fixedk6 = 16.35. BF16-reference argmax agreement falls92.32 → 82.25% writing and92.37 → 79.36% mixed after the tested quantization.

**Interpretation and limits:** A vocabulary padding bug was corrected before final results. Rollout/cache-boundary checks are not proof that all batched quantized verifier layouts are exact.

**Saved report(s):**

- [docs/qwama_llama31_matched_standard_sd_results_2026-09-08.md](/Users/rli7/Desktop/specDecoding/docs/qwama_llama31_matched_standard_sd_results_2026-09-08.md)
- [docs/qwama_llama31_results_2026-09-08.md](/Users/rli7/Desktop/specDecoding/docs/qwama_llama31_results_2026-09-08.md)

**Data / schedules / traces:**

- [run_logs/standard_sd_search_20260908](/Users/rli7/Desktop/specDecoding/run_logs/standard_sd_search_20260908)
- [voyager_out/qwama_standard_sd_20260908](/Users/rli7/Desktop/specDecoding/voyager_out/qwama_standard_sd_20260908)

**Under the hood:** [code and shapes: chain](code_and_shapes.md#chain).

<a id="e24"></a>
## E24. Diverse-workload standard-SD check

**When / evidence:** September 8 · numerical acceptance + projection.

**Setup:** One question from each of five categories, two turns; writing comparison and first128-token controls.

**Result:** 7B fixed 33.39 → 28.67 tok/s and adaptive 35.32 → 30.90; 8B16.56 → 15.68. First128-token rates22.53 → 21.60 and13.80 → 13.14.

**Interpretation and limits:** A small directional workload shift, not a representative serving benchmark; repeated diagnostic use consumes the holdout.

**Saved report(s):**

- [docs/standard_sd_diverse5_results_2026-09-08.md](/Users/rli7/Desktop/specDecoding/docs/standard_sd_diverse5_results_2026-09-08.md)

**Data / schedules / traces:**

- [voyager_out/standard_sd_diverse5_20260908](/Users/rli7/Desktop/specDecoding/voyager_out/standard_sd_diverse5_20260908)

**Under the hood:** [code and shapes: chain](code_and_shapes.md#chain).

<a id="e25"></a>
## E25. Fixed-vanilla matrix and two-qconfig tables

**When / evidence:** September 8 · derived analysis.

**Setup:** Reformat existing matched traces/costs into fixed-k and qconfig comparisons.

**Result:** Provides matched fixed-width reference tables; no additional neural experiment is implied by these reports.

**Interpretation and limits:** Count this as derived analysis, not new independent confirmation.

**Saved report(s):**

- [docs/fixed_vanilla_sd_matrix_2026-09-08.md](/Users/rli7/Desktop/specDecoding/docs/fixed_vanilla_sd_matrix_2026-09-08.md)
- [docs/fixed_vanilla_sd_two_qconfig_tables_2026-09-08.md](/Users/rli7/Desktop/specDecoding/docs/fixed_vanilla_sd_two_qconfig_tables_2026-09-08.md)

**Data / schedules / traces:**

- [voyager_out/standard_sd_search_20260907](/Users/rli7/Desktop/specDecoding/voyager_out/standard_sd_search_20260907)

**Under the hood:** [code and shapes: chain](code_and_shapes.md#chain).

<a id="e26"></a>
## E26. Primitive scale isolation and copy-on-write

**When / evidence:** September 23 · CPU numerical mechanism probe.

**Setup:** 256 scale/masking tests plus canonical cache-copy checks.

**Result:** Unsafe grouping changes177 outputs and178 encodings; token-local variant passes256/256 tested cases; committed-storage copy-on-write passes54/54.

**Interpretation and limits:** Token-local scales can change the target quantizer contract. Small primitive tests do not establish full-model exactness.

**Saved report(s):**

- [docs/sd_quant_hardware_research_notebook_2026-09-23.md](/Users/rli7/Desktop/specDecoding/docs/sd_quant_hardware_research_notebook_2026-09-23.md)

**Data / schedules / traces:**

- [voyager_out/research_directions_20260923](/Users/rli7/Desktop/specDecoding/voyager_out/research_directions_20260923)

**Under the hood:** [code and shapes: scale](code_and_shapes.md#scale).

<a id="e27"></a>
## E27. Residual-boundary removal upper bound

**When / evidence:** September 23 · replay counterfactual.

**Setup:** Remove boundary restrictions in saved replay without charging an implementation.

**Result:** Projected gains:160M5.22%, 135M7.26%, Qwama3.33%, 1B2.86%.

**Interpretation and limits:** No exact boundary-free verifier or overhead is implemented by this counterfactual. It is an opportunity bound, not an achieved speedup.

**Saved report(s):**

- [docs/sd_quant_hardware_research_notebook_2026-09-23.md](/Users/rli7/Desktop/specDecoding/docs/sd_quant_hardware_research_notebook_2026-09-23.md)

**Data / schedules / traces:**

- [voyager_out/research_directions_20260923](/Users/rli7/Desktop/specDecoding/voyager_out/research_directions_20260923)

**Under the hood:** [code and shapes: scale](code_and_shapes.md#scale).

<a id="e28"></a>
## E28. Layer-wise precision repair diagnostic

**When / evidence:** September 23 · CPU trained-checkpoint numerical probe.

**Setup:** 160M; 15 settings ×8 prompts ×64 positions = 120 forwards; FP32 arithmetic; W4A4/W4A8 block32; one layer restored at a time.

**Result:** Reference agreement/prefix:FP32 72.19%/2.909; W4A8 70.31%/2.730; W4A4 63.13%/1.870. Repair layer 4 (zero-indexed):62.50%/2.249; prefix-gain interval[−0.025, 0.961].

**Interpretation and limits:** The best repair is not statistically decisive; argmax and contiguous-prefix metrics disagree. This quantizer is not NVFP4 or the block64 Voyager path.

**Saved report(s):**

- [docs/sd_quant_hardware_research_notebook_2026-09-23.md](/Users/rli7/Desktop/specDecoding/docs/sd_quant_hardware_research_notebook_2026-09-23.md)

**Data / schedules / traces:**

- [voyager_out/research_directions_20260923](/Users/rli7/Desktop/specDecoding/voyager_out/research_directions_20260923)

**Under the hood:** [code and shapes: layer_precision](code_and_shapes.md#layer_precision).

<a id="e29"></a>
## E29. Saved activation-precision rescue

**When / evidence:** September 23 · paired replay + cost comparison.

**Setup:** Swap saved NF4 activation to INT6 activation agreement for selected drafts.

**Result:** 160M cost 4.849807 → 4.851067 ms; 271 rescued versus 92 harmed positions; held-out projection34.247 → 40.022 tok/s. 135M33.726 → 36.627; 1B18.013 → 17.965.

**Interpretation and limits:** Acceptance changes are model-dependent; nearly identical modeled cost does not guarantee identical deployed packing or energy.

**Saved report(s):**

- [docs/sd_quant_hardware_research_notebook_2026-09-23.md](/Users/rli7/Desktop/specDecoding/docs/sd_quant_hardware_research_notebook_2026-09-23.md)

**Data / schedules / traces:**

- [voyager_out/research_directions_20260923](/Users/rli7/Desktop/specDecoding/voyager_out/research_directions_20260923)

**Under the hood:** [code and shapes: layer_precision](code_and_shapes.md#layer_precision).

<a id="e30"></a>
## E30. Ideal roofline parameter grid

**When / evidence:** September 23 · analytical counterfactual.

**Setup:** 48 saved points over bits4/8/16, DRAM32/64/256/1024 GB/s and compute2.048/8.192/32.768/131.072 TOPS, with saved acceptance.

**Result:** The analytical grid includes regimes where ordinary autoregression is selected (two points in the saved selection). It motivates testing architecture-dependent algorithm winners.

**Interpretation and limits:** The notebook says 192 operating points, but experiments.json contains 48 rows and the source loops are 3×4×4 = 48. Acceptance is held fixed; attention, tile padding, controller and detailed scheduling overhead are omitted. Not an empirical hardware sweep.

**Saved report(s):**

- [docs/sd_quant_hardware_research_notebook_2026-09-23.md](/Users/rli7/Desktop/specDecoding/docs/sd_quant_hardware_research_notebook_2026-09-23.md)
- [voyager_out/research_directions_20260923/experiments.json](/Users/rli7/Desktop/specDecoding/voyager_out/research_directions_20260923/experiments.json)

**Data / schedules / traces:**

- [voyager_out/research_directions_20260923](/Users/rli7/Desktop/specDecoding/voyager_out/research_directions_20260923)

**Under the hood:** [code and shapes: roofline](code_and_shapes.md#roofline).

<a id="e31"></a>
## E31. Compiler resource sensitivity

**When / evidence:** September 23 · compiler projection / failed point.

**Setup:** Seven successful sensitivity profiles plus failed MXINT8; C512, KIVI, 64 GB/s, 2 MiB baseline.

**Result:** N1 = 76.905 ms, N8 = 144.855 ms; BW256 gives139.978; array 128 gives147.724; vector64 gives144.854; SRAM512 KiB gives144.957; no L2 double buffer212.824.

**Interpretation and limits:** The first invalid boolean request is excluded; MXINT8 failure is not a timing result. This generation differs from September29.

**Saved report(s):**

- [docs/sd_quant_hardware_research_notebook_2026-09-23.md](/Users/rli7/Desktop/specDecoding/docs/sd_quant_hardware_research_notebook_2026-09-23.md)

**Data / schedules / traces:**

- [voyager_out/research_directions_20260923](/Users/rli7/Desktop/specDecoding/voyager_out/research_directions_20260923)

**Under the hood:** [code and shapes: compiler](code_and_shapes.md#compiler).

<a id="e32"></a>
## E32. Full-model canonical scale-state factoring

**When / evidence:** September 23 · numerical mechanism + accounting.

**Setup:** 14 full-model cases/196 nodes; canonical path and branch-state sharing.

**Result:** Unsafe sharing changes two argmax outputs; canonical representation is bitwise equal in14/14 cases. Exact incremental encoding saving is1.60%, not the naive27.24%. 504 prefix/36 packing/42 gather checks are retained.

**Interpretation and limits:** The saving concerns encoding work under the stated baseline, not whole-decoder latency.

**Saved report(s):**

- [docs/sd_quant_hardware_novelty_followup_2026-09-23.md](/Users/rli7/Desktop/specDecoding/docs/sd_quant_hardware_novelty_followup_2026-09-23.md)

**Data / schedules / traces:**

- [voyager_out/research_novelty_20260923](/Users/rli7/Desktop/specDecoding/voyager_out/research_novelty_20260923)

**Under the hood:** [code and shapes: scale_state](code_and_shapes.md#scale_state).

<a id="e33"></a>
## E33. Precision-diverse branches

**When / evidence:** September 23 · numerical proposal diagnostic.

**Setup:** JackFram and Qwama, 1280 positions/model; compare complementary candidates from precision variants.

**Result:** Selected Jack top2 coverage 700/896 baseline; Qwama coverage 732 → 730. No useful improvement is established.

**Interpretation and limits:** Coverage is not contiguous acceptance or throughput; precision diversity may duplicate or worsen proposals.

**Saved report(s):**

- [docs/sd_quant_hardware_novelty_followup_2026-09-23.md](/Users/rli7/Desktop/specDecoding/docs/sd_quant_hardware_novelty_followup_2026-09-23.md)

**Data / schedules / traces:**

- [voyager_out/research_novelty_20260923](/Users/rli7/Desktop/specDecoding/voyager_out/research_novelty_20260923)

**Under the hood:** [code and shapes: precision_memory](code_and_shapes.md#precision_memory).

<a id="e34"></a>
## E34. Precision pulse and cache memory

**When / evidence:** September 23 · numerical mechanism probe.

**Setup:** Eight raised-precision steps then56 low-precision steps; W4A4/A8 computation with FP32 stored cache.

**Result:** K/V differences persist at76/392 elements; matches 288 → 298 (+10); resetting the cache removes persistence. History diagnostic differs68/640.

**Interpretation and limits:** This studies precision of cache-producing computation, not four-/eight-bit persistent KV storage.

**Saved report(s):**

- [docs/sd_quant_hardware_novelty_followup_2026-09-23.md](/Users/rli7/Desktop/specDecoding/docs/sd_quant_hardware_novelty_followup_2026-09-23.md)

**Data / schedules / traces:**

- [voyager_out/research_novelty_20260923](/Users/rli7/Desktop/specDecoding/voyager_out/research_novelty_20260923)

**Under the hood:** [code and shapes: precision_memory](code_and_shapes.md#precision_memory).

<a id="e35"></a>
## E35. Commit-time KV refinement in SD

**When / evidence:** September 23 · actual diagnostic rollouts + ideal cost screen.

**Setup:** 120 rollouts: six policies ×k4/8 ×10 questions, 128-token cap.

**Result:** k4 rounds:A4 = 345, A8 = 297, always-high-KV = 333, repair = 333 plus repair cost; k8:301, 236, 281, 289 respectively. Cost screen yields about0.81–1.04× versus the selected baseline.

**Interpretation and limits:** Refinement reduces some errors but does not beat the posthoc best of all baselines; screen costs are ideal assumptions, not measured hardware time.

**Saved report(s):**

- [docs/sd_quant_hardware_novelty_followup_2026-09-23.md](/Users/rli7/Desktop/specDecoding/docs/sd_quant_hardware_novelty_followup_2026-09-23.md)

**Data / schedules / traces:**

- [voyager_out/research_novelty_20260923](/Users/rli7/Desktop/specDecoding/voyager_out/research_novelty_20260923)

**Under the hood:** [code and shapes: refinement](code_and_shapes.md#refinement).

<a id="e36"></a>
## E36. Controlled Sphinx mapping campaign

**When / evidence:** September 29 · compiler shape/cost experiment.

**Setup:** 18 successful runs and one failed MXINT8; pinned source hashes; C1024, S2048, BF16 cache, 64 GB/s, 2 MiB, 128vector.

**Result:** NF4 target N1 = 77.428558 ms, N7 = 137.238828, N24 ≈ 142.663, N60 ≈ 154.387; BF16 N1 ≈ 260.99, N60 ≈ 283.8. Quantization improves AR about3.37× but N60 verify about1.84×. EAGLE round193.92 ms needs2.505 committed tokens to beat quantized AR; chain-k6 round231.20 ms needs2.986.

**Interpretation and limits:** Seeded weights and layer extrapolation measure architecture costs, not trained-model quality or acceptance; control/selection work is incomplete. Its chain-k6 scenario prices six warm one-token draft forwards and omits catch-up; this differs from the carried-logit accounting in the policy search.

**Saved report(s):**

- [research/specmquant_20260929/profile_report.md](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/profile_report.md)
- [research/specmquant_20260929/research_notes.md](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/research_notes.md)

**Data / schedules / traces:**

- [research/specmquant_20260929](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929)

**Under the hood:** [code and shapes: controlled](code_and_shapes.md#controlled).

<a id="e37"></a>
## E37. Controlled hardware/layout ablations

**When / evidence:** September 29 · compiler shape/cost experiment.

**Setup:** Bandwidth, vector width, array shape, two-layer and mask-layout controls within the controlled campaign.

**Result:** NF4 N60 BW256 = 136.579 ms (−11.53%); vector256 = 163.246 ms due to padding. 8×64 array atN7 = 164.435 ms (+19.82%).Two-layer check agrees with the layer model; chain/tree masks have the same modeled dense cost.

**Interpretation and limits:** Not area-matched hardware; identical dense mask cost does not prove sparse tree attention has no opportunity. Wider vector lanes can increase padded work.

**Saved report(s):**

- [research/specmquant_20260929/profile_report.md](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929/profile_report.md)

**Data / schedules / traces:**

- [research/specmquant_20260929](/Users/rli7/Desktop/specDecoding/research/specmquant_20260929)

**Under the hood:** [code and shapes: controlled](code_and_shapes.md#controlled).

<a id="e38"></a>
## E38. Kernel cost-model and batch-1 efficiency audit

**When / evidence:** September 29–October 5 · source/schedule analysis.

**Setup:** Inspect per-kernel operations, folded traces, padding, resource reservations and weight-load assumptions.

**Result:** Explains the tiler's 66-cycle weight-load term, why vector reservation is not physical useful utilization, and why KV traffic must be attributed from actual operations.

**Interpretation and limits:** This is analysis of existing profiles. A session-note-only dual-row loading result (~76.7 versus 76.9 ms) lacks a preserved reproducible run and is not promoted to a finding.

**Saved report(s):**

- [research2/specmquant_20260929/briefing/decisions_hidden_in_code.md](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/briefing/decisions_hidden_in_code.md)
- [research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md)
- [research2/specmquant_20260929/briefing/roofline_progress_summary.md](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/briefing/roofline_progress_summary.md)

**Data / schedules / traces:**

- [research2/specmquant_20260929/briefing](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/briefing)

**Under the hood:** [code and shapes: dispatch](code_and_shapes.md#dispatch).

<a id="e39"></a>
## E39. Spare rows: lookup augmentation

**When / evidence:** October · proposal replay + compiler projection.

**Setup:** 48 lookup variants and augmenting the existing EAGLE tree within row budgets.

**Result:** Lookup alone best ≈ 1.248 committed tokens/round overall, 1.268 held-out. Augmented EAGLE4.292 → 4.313 tokens/round but20.235 → 19.934 tok/s (−1.5%).

**Interpretation and limits:** Extra accepted tokens do not compensate for extra target work. Oracle proposal replay remains the evidence boundary.

**Saved report(s):**

- [research2/specmquant_20260929/experiments/spare_rows/README.md](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/spare_rows/README.md)

**Data / schedules / traces:**

- [research2/specmquant_20260929/experiments/spare_rows](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/spare_rows)

**Under the hood:** [code and shapes: spare](code_and_shapes.md#spare).

<a id="e40"></a>
## E40. Spare rows: deeper EAGLE and reserved paths

**When / evidence:** October · proposal replay + compiler projection.

**Setup:** Ten depth/width/path configurations; new carryN16 cost anchor.

**Result:** D9/K4 yields4.386 tokens/round but18.291 tok/s (−9.6%); D13 gives16.316 tok/s. Reserved paths also lose. CarryN16 = 8.274 ms. Even zero drafting atD9 caps the modeled improvement at ≈ 1.29× control.

**Interpretation and limits:** Deeper serial draft work is not free array capacity; the zero-cost-draft figure is a bound.

**Saved report(s):**

- [research2/specmquant_20260929/experiments/spare_rows/README.md](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/spare_rows/README.md)

**Data / schedules / traces:**

- [research2/specmquant_20260929/experiments/spare_rows](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/spare_rows)

**Under the hood:** [code and shapes: spare](code_and_shapes.md#spare).

<a id="e41"></a>
## E41. Shared-backbone forecast pilot

**When / evidence:** October · training + numerical proposal pilot.

**Setup:** 120 updates, six prompts, 12 mask rows; rank8 Q/V adapters, 3.457M parameters.

**Result:** BF16 held-out mean ≈ 1.91765 tokens/round. Forecast perturbation isolation passes, but packed versus sequential execution has one argmax mismatch (maximum logit difference1.03125).

**Interpretation and limits:** A structural isolation test is not exact-output equivalence; tiny training scale limits algorithm conclusions.

**Saved report(s):**

- [research2/specmquant_20260929/experiments/spare_rows/README.md](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/spare_rows/README.md)

**Data / schedules / traces:**

- [research2/specmquant_20260929/experiments/spare_rows](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/spare_rows)

**Under the hood:** [code and shapes: shared](code_and_shapes.md#shared).

<a id="e42"></a>
## E42. Jacobi refinement pilot

**When / evidence:** October · numerical rollout.

**Setup:** Horizons8, 16, 32 on the shared-backbone pilot.

**Result:** Held-out tokens/round ≈ 1.01875, 1.025157, 1.01875. Greedy equality4/6, 5/6, 4/6 held-out (all-split9/12, 8/12, 6/12).

**Interpretation and limits:** No exactness or useful throughput gain established.

**Saved report(s):**

- [research2/specmquant_20260929/experiments/spare_rows/README.md](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/spare_rows/README.md)

**Data / schedules / traces:**

- [research2/specmquant_20260929/experiments/spare_rows](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/spare_rows)

**Under the hood:** [code and shapes: shared](code_and_shapes.md#shared).

<a id="e43"></a>
## E43. Future features: endpoint grid and shared-target bank

**When / evidence:** October 5 · training + oracle proposal replay.

**Setup:** Five campaigns, 7000 optimizer updates, 26 trained configurations; 56 train/8 tune/16 held prompts; BF16 target; 2101 held-out tokens.

**Result:** Frozen DFlash control 3.567 tokens/round. Selected grid2.200, normalized2.120, distilled2.150, bankQ/V1.272, bankall1.326. Best grid needs38.3% lower complete-round latency merely to match control; no2× result established.

**Interpretation and limits:** Same holdout reused across exploratory campaigns; only509 training proposal cases. Does not reproduce a fully pretrained published DPara system or measure overlap speedup. Raw checkpoints/round traces remain remote.

**Saved report(s):**

- [research2/specmquant_20260929/experiments/future_features/README.md](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/future_features/README.md)

**Data / schedules / traces:**

- [research2/specmquant_20260929/experiments/future_features](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/future_features)

**Reported remote artifacts (not fetched or independently inventoried):**

- Modal volume specdecoding-results/eagle3_search_20260907/future_grid_20261005
- Modal volume specdecoding-results/eagle3_search_20260907/future_grid_normalized_20261005
- Modal volume specdecoding-results/eagle3_search_20260907/future_grid_distilled_20261005
- Modal volume specdecoding-results/eagle3_search_20260907/future_bank_20261005
- Modal volume specdecoding-results/eagle3_search_20260907/future_bank_all_20261005
- Modal volume specdecoding-results/eagle3_search_20260907/future_data_20261005

**Under the hood:** [code and shapes: future](code_and_shapes.md#future).

<a id="e44"></a>
## E44. Future-bank 37/61-row hardware anchors

**When / evidence:** October 5 · compiler projection.

**Setup:** 13 verification rows plus24/48 forecast rows; old32 GB/s, 1.75 MiB, vector64 fallback, C1024, BF16cache.

**Result:** Ordinary target shape anchors:N37 = 176.487615 ms, N61 = 197.567646 ms. Old2× EAGLE objective would require7.143/7.996 committed tokens even if all other costs were zero.

**Interpretation and limits:** Adapters, mixers, conditional head, logit storage and controller work are excluded; this is a feasibility lower bound, not a compiled complete future-bank system.

**Saved report(s):**

- [research2/specmquant_20260929/experiments/future_features/README.md](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/future_features/README.md)

**Data / schedules / traces:**

- [research2/specmquant_20260929/experiments/future_features/target_N37.json](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/future_features/target_N37.json)
- [research2/specmquant_20260929/experiments/future_features/target_N61.json](/Users/rli7/Desktop/specDecoding/research2/specmquant_20260929/experiments/future_features/target_N61.json)

**Under the hood:** [code and shapes: future](code_and_shapes.md#future).

<a id="e45"></a>
## E45. Standard-SD acceptance and waste audit

**When / evidence:** October 13 · derived trace analysis / counterfactual.

**Setup:** Reanalyse chain and tree traces, repeated tails and compacted topology.

**Result:** Invalidated tails after the first mismatch account for 84.0%, 89.3%, 70.5% of unused proposals in the three reported adaptive-chain configurations. A compacted 11-node7B tree projects 35.67 tok/s ( ≈ 1% over chain; held-out ≈ 0.16%). Repeated 4-grams account for 84.4%/70.1% of eligible 7B/8B target positions (first three positions excluded).

**Interpretation and limits:** Compaction is a replay projection and needs live verification. Previously held-out samples are now diagnostic data.

**Saved report(s):**

- [deliverables/sd_acceptance_20261013/report.md](/Users/rli7/Desktop/specDecoding/deliverables/sd_acceptance_20261013/report.md)

**Data / schedules / traces:**

- [deliverables/sd_acceptance_20261013](/Users/rli7/Desktop/specDecoding/deliverables/sd_acceptance_20261013)

**Under the hood:** [code and shapes: audit](code_and_shapes.md#audit).

<a id="e46"></a>
## E46. EAGLE acceptance/utilization audit

**When / evidence:** October 13 · derived trace analysis.

**Setup:** Reanalyse selected 24-node versus 60-node oracle proposal traces and cost components.

**Result:** Selected useful speculative-node utilization 14.32% versus 6.47%; target verification ≈ 78.4% of modeled time, draft 20.5%, control 1.1%; headline 20.24 tok/s retained.

**Interpretation and limits:** Node utilization is not systolic PE utilization. The original 6/6 quantized-verifier failures still apply.

**Saved report(s):**

- [deliverables/eagle_acceptance_20261013/report.md](/Users/rli7/Desktop/specDecoding/deliverables/eagle_acceptance_20261013/report.md)

**Data / schedules / traces:**

- [deliverables/eagle_acceptance_20261013](/Users/rli7/Desktop/specDecoding/deliverables/eagle_acceptance_20261013)

**Under the hood:** [code and shapes: audit](code_and_shapes.md#audit).

<a id="e47"></a>
## E47. CPU EAGLE branch replay and failure taxonomy

**When / evidence:** October 14 · numerical replay + derived analysis.

**Setup:** Reconstruct trees from saved weights/features on CPU; 1218saved rounds.

**Result:** 1066/1218 rounds faithful (87.5%). 81.4% of accepted draft tokens are their parent’s top-1 child; 36.3% are at or below a non-top-1 node. 67% of unused nodes descend from a wrong parent; 38% of rounds stop at a budget cut; 21% of rounds have an exact tie at the selection cutoff. 24 → 20 nodes reduces projected rate ≈ 1.3%; safe early-stop ceiling ≈ 9% of expansion calls.

**Interpretation and limits:** Use each source-defined denominator; these percentages are not one partition. Nonfaithful rounds cannot support exact branch attribution.

**Saved report(s):**

- [deliverables/eagle_branch_analysis_20261014/report.md](/Users/rli7/Desktop/specDecoding/deliverables/eagle_branch_analysis_20261014/report.md)

**Data / schedules / traces:**

- [deliverables/eagle_branch_analysis_20261014](/Users/rli7/Desktop/specDecoding/deliverables/eagle_branch_analysis_20261014)
- [run_logs/eagle3_tree_replay_20261014](/Users/rli7/Desktop/specDecoding/run_logs/eagle3_tree_replay_20261014)

**Under the hood:** [code and shapes: audit](code_and_shapes.md#audit).

<a id="e48"></a>
## E48. Direct 7B verification/compiler identity check

**When / evidence:** September · compiler regression.

**Setup:** NoKIVI, C1024, 32 GB/s, 1.75 MiB, array 64; compare 9dc7e5… with pinned 67a0e90 snapshot.

**Result:** N1 full-model estimate 138.101301 ms; N6 142.875823 versus 142.869999 ms; N64 215.203392 versus 215.197120 ms.

**Interpretation and limits:** These are 7B target graphs, not the 8B controlled campaign. Small compiler differences do not establish quality or end-to-end decoder correctness.

**Saved report(s):**

- [docs/voyager_run_provenance.md](/Users/rli7/Desktop/specDecoding/docs/voyager_run_provenance.md)

**Data / schedules / traces:**

- [voyager_out/llama2_7b_spec_verify_32gbs_1p75m_mxnf4_attn_head_int6](/Users/rli7/Desktop/specDecoding/voyager_out/llama2_7b_spec_verify_32gbs_1p75m_mxnf4_attn_head_int6)
- [voyager_out/llama2_7b_spec_verify_32gbs_1p75m_mxnf4_attn_head_int6_upstream_67a0e90](/Users/rli7/Desktop/specDecoding/voyager_out/llama2_7b_spec_verify_32gbs_1p75m_mxnf4_attn_head_int6_upstream_67a0e90)

**Under the hood:** [code and shapes: compiler](code_and_shapes.md#compiler).

<a id="e49"></a>
## E49. Partial jobs, raw suites and infrastructure evidence

**When / evidence:** All dates · inventory / incomplete historical evidence.

**Setup:** Raw Modal suites, retry logs, smoke runs, code-emission checks and archived outputs not uniquely summarized as separate scientific campaigns.

**Result:** Every local result-folder group is indexed. Complete manifests, partial files and failure logs are kept separately in the metadata inventory; no unsupported numeric outcome is inferred from directory presence.

**Interpretation and limits:** This catch-all preserves discoverability without claiming every historical launch succeeded or every cloud artifact is local. The campaign ledger is not a count of individual jobs.

**Saved report(s):**

- [docs/voyager_run_provenance.md](/Users/rli7/Desktop/specDecoding/docs/voyager_run_provenance.md)

**Data / schedules / traces:**

- [run_logs/archive](/Users/rli7/Desktop/specDecoding/run_logs/archive)
- [run_logs/modal](/Users/rli7/Desktop/specDecoding/run_logs/modal)

**Under the hood:** [code and shapes: compiler](code_and_shapes.md#compiler).
