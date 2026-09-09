Standard speculative decoding search — September 7, 2026

**Scope:** the existing Llama-2-7B and Llama-3.1-8B base targets, greedy single-chain neural speculative decoding. All rates below are **Sphinx projections**, using measured draft agreement on saved quantized target continuations. They are not measured GPU throughput or end-to-end Sphinx runs.

**Hardware:** 32 GB/s DRAM, 1.75 MiB scratchpad, 16 banks × 32 bytes, 64×64 array, 1 GHz; the newer profiler's inherited vector width is 64. Cost context is 1024 with a static 2048-slot cache. Targets use `mxnf4_attn_head_int6`, BF16 norms/softmax and KIVI uint2 caches with 128-token residuals. Only draft precision and draft policy change.

**Evidence:** ten completed drafter/precision configurations, 302 policies per configuration, five writing questions × two turns × 512 target tokens per configuration. Fixed lengths 1–32, confidence-selected lengths, recent-acceptance controllers, and +2/−1 controllers were screened. The target checkpoint and saved continuation stay fixed within each target. No trees, lookup, new training, or target precision changes.

| Target | Matched current control | Best screened setting | Projected tok/s | Speedup over normal decoding | Gain over control |
|---|---|---|---:|---:|---:|
| Llama-2-7B | AMD 135M, fixed_k14, 29.97 tok/s | JackFram 160M, NF4 weights / INT6 activations, `confidence_6_24_0.8` | 35.38 | 4.87× | +18.1% |
| Llama-3.1-8B | Llama 3.2 1B, fixed_k12, 13.09 tok/s | Llama 3.2 1B, NF4 weights / BF16 activations, `heuristic_2_24` | 16.82 | 2.52× | +28.6% |

The top two 8B precision variants differ by less than 0.3%, so treat them as tied. Selecting both precision and policy on the tuning questions favors INT6 with the recent-acceptance controller listed below; that combination is the practical default for the next implementation check.

**How to run the leading policies:**

- 7B screen winner: JackFram 160M, NF4 weights with INT6 activations. Before each chain, use k=24 when the carried draft distribution's maximum probability is at least 0.8; otherwise k=6.
- 7B policy selected without looking at held-out questions: the same drafter/precision, start k=8, add 2 after full acceptance and subtract 1 after a rejection, bounded to [4,32].
- 8B screen winner: Llama 3.2 1B, start k=8, use the same +2/−1 update bounded to [2,24]. INT6 and BF16 draft activations are effectively tied.
- 8B policy selected without looking at held-out questions: INT6 draft activations; initialize recent agreement to 0.5, update it as 0.75×old + 0.25×accepted/k after speculative steps, and choose k=12 if it is at least 0.8, otherwise k=4.

All budgets are capped by remaining output and the pending-root KIVI boundary guard. State resets per turn. Confidence means the current carried draft distribution, not future target agreement. The confidence policy chooses the whole budget before drafting; per-token confidence stopping is a separate, untested controller.

**Every completed candidate:**

| Drafter | Draft precision | Best fixed k | Fixed tok/s | Best adaptive policy | Adaptive tok/s |
|---|---|---:|---:|---|---:|
| JackFram 160M | NF4 weights / INT6 activations | 14 | 33.39 | `confidence_6_24_0.8` | 35.38 |
| AMD 135M | NF4 weights / INT6 activations | 14 | 32.20 | `recent_6_16_0.4` | 33.38 |
| AMD 135M | NF4 weights / BF16 activations | 14 | 30.48 | `heuristic_4_32` | 32.76 |
| AMD 135M | Original NF4/INT6 mix | 14 | 29.97 | `heuristic_8_24` | 31.41 |
| JackFram 68M | NF4 weights / INT6 activations | 14 | 30.49 | `confidence_4_16_0.4` | 31.05 |
| JackFram 68M | Original NF4/INT6 mix | 14 | 30.18 | `recent_8_16_0.4` | 30.54 |
| JackFram 160M | Original NF4/INT6 mix | 14 | 28.29 | `heuristic_4_16` | 29.18 |
| Llama 3.2 1B | NF4 weights / BF16 activations | 5 | 14.98 | `heuristic_2_24` | 16.82 |
| Llama 3.2 1B | NF4 weights / INT6 activations | 7 | 15.10 | `heuristic_2_24` | 16.79 |
| Llama 3.2 1B | Original NF4/INT6 mix | 5 | 14.66 | `recent_4_32_0.95` | 16.31 |

Plain `mxint4` was also attempted. Its two-token cost probe fails inside the compiler tiler with `ValueError: dtype is not a valid dtype: None`. The remote sweep was stopped once this was identified. This is a blocked compiler path, not evidence that INT4 has poor acceptance.

**Selection and workload checks:** questions 81–83 select a policy and drafter; questions 84–85 are then evaluated without retuning. The all-five-question screen winner above uses evaluation data for selection and is consequently optimistic.

| Target | Training-selected policy | Held-out tok/s | Held-out control tok/s | Held-out gain | Screen winner, first 128 tokens | First-128 control |
|---|---|---:|---:|---:|---:|---:|
| llama2 | `heuristic_4_32` | 40.83 | 35.00 | +16.6% | 21.74 | 20.77 |
| llama31 | `recent_4_12_0.8` | 23.61 | 23.57 | +0.2% | 14.01 | 10.51 |

The first-128 result reruns each policy with generation truncated to 128 tokens, including its terminal budget cap. The saved base-model continuations are often repetitive; the full 512-token results do not establish performance on natural, diverse continuations. In particular, the 8B held-out gain is much smaller than the best all-five-question screen gain.

**Diversified follow-up (not included in the tables above):** the original result remains frozen on writing questions 81–85 for provenance. The completed [diverse-five evaluation](standard_sd_diverse5_results_2026-09-08.md) uses IDs 86, 96, 106, 116, and 126, spanning writing, roleplay, reasoning, math, and coding. The frozen 7B fixed-`k=14` result falls from 33.39 to **28.67 tok/s**; the first-128 comparison changes much less. New runs default to this separate set and append `_diverse5` to their artifact names. Pass `--question-set writing5` only when reproducing the original workload.

**Cost accounting and verification:**

- A target verification prices N=k+1 positions: the pending committed token plus k guesses. The initial prompt prefill is excluded.
- The first draft guess uses carried logits. Remaining guesses require k−1 single-token forwards. Rejection costs one correction forward; full acceptance requires processing the last guess plus the bonus token. A two-position catch-up is priced explicitly, or as two single-token calls across a residual boundary.
- Token rate is total committed tokens divided by total modeled target and draft time. It is not an average of per-turn rates. No free assistant maintenance or future-target budget oracle is used.
- Native compiler graphs use the acceptance runner's quantization definitions and signed FP8 KIVI scale parameters. The compiler is pinned to `67a0e907f02c8af29ec4061187e786fb89b97d23`; its relevant acceptance/quantization files are unchanged from the saved target traces' `4439baa` revision.
- Target N={1,2,5,9,13,17,25,33}, additional leading widths, and each drafter N={1,2} have direct local compiler probes. Other widths use linear interpolation. One- and two-layer probes agree at target N=1 and N=17 within 0.11%; this is a consistency check, not full-model hardware validation.
- The 7B cost probes use seeded random weights with the exact target architecture because its checkpoint is cached remotely. Dense schedule shapes drive the estimate; these probes do not measure target output quality. Other probes use cached checkpoint weights.
- Five no-download tests check replay against autoregressive proposals, BF16 tie ordering, cache-boundary safety, and correction/bonus accounting. A real BF16 argmax/tie bug in the first collector was fixed; older uncorrected smoke data is rejected by the analyzer.
- GPU rollout checks compare accepted prefixes and adaptive budget decisions against the agreement replay. The separate tables record which policies were actually checked.

**Remaining crucial assumptions and next directions, in order:**

1. Execute the actual quantized target block verifier and two-token draft catch-up, comparing logits/argmax and committed cache against single-token execution, especially near residual folds. This search executes the draft autoregressively against a saved sequential target. It does not prove that the deployed N>1 target or draft catch-up produces identical numerical results. Whole-request throughput also needs prefill, cache fold/commit, controller, and transfer costs.
2. Use the 7B INT6-activation 160M drafter as the next default candidate. Its original precision was inferior to AMD; changing activation precision reverses that ranking. Selecting a drafter by parameter count or by one fixed precision would miss this result.
3. For 8B, cut wasted sequential draft work. Fixed k=12 is too long for difficult prefixes in this workload; adaptive lengths produce the major gain. Test per-token confidence stopping next, using actual wrong-path rollouts to price every generated guess. A pre-step confidence table alone cannot recover those costs after the first wrong guess.
4. Collect additional held-out target continuations before claiming a general winner. The two-question held-out result gives little evidence for a durable 8B gain. Keep early-output and full-output rates separate.
5. Optimize the remaining cost shares shown in `recommendations.json`: target verification dominates the 7B candidate; the 1B sequential drafter remains a large part of 8B time. A smaller quantization-aware distilled 8B drafter is a longer-term standard-SD direction, but no training result is claimed here.

**Artifacts and reproduction:**

- [Policy rankings and source cost bundles](../voyager_out/standard_sd_search_20260907/policy_search/)
- [Compact recommendations and checks](../voyager_out/standard_sd_search_20260907/recommendations.json)
- [Collector, policy definitions, and rollout validator](../tools/standard_sd_search.py)
- [Pinned native cost profiler](../tools/profile_standard_sd_cost.py) and [resumable cost sweep](../tools/run_standard_sd_cost_sweep.py)
- [Modal runner](../scripts/run_standard_sd_search_on_modal.py): code-only uploads; model cache and target traces already on the existing Modal volumes.

Run `python tools/summarize_standard_sd_search.py` then `python tools/report_standard_sd_search.py`. Run `python -m unittest tools.test_standard_sd_search -v` for local correctness checks. Raw agreement/validation files are under gitignored `run_logs/standard_sd_search_20260907/` and the existing `specdecoding-results` Modal volume's `standard_sd_search_20260907/` directory. Preserve those files to reproduce acceptance. The frozen compiler snapshot is ignored; recreate it from the pinned commit if needed.

GPU spending is tracked separately in [spend.json](../voyager_out/standard_sd_search_20260907/spend.json). Resource estimates use [Modal's published rates](https://modal.com/pricing), not an invoice; stopped jobs, startup and image build may add charges. Cost compilation and all 3,020-policy screening evaluations run locally.
