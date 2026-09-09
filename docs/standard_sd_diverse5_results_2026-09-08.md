# Standard speculative decoding diversified evaluation — September 8, 2026

**Scope:** frozen-policy follow-up to the September 7 standard-SD search. The five official MT-Bench questions are IDs 86, 96, 106, 116, and 126: one each from writing, roleplay, reasoning, math, and coding. They are disjoint from the original standard-SD questions 81–85 and the earlier EAGLE tuning/held-out IDs. Each question has two turns and a 512-token generation cap.

The target configuration and Sphinx cost model are unchanged: `mxnf4_attn_head_int6` target, BF16 norms/softmax, KIVI uint2 cache with 128-token residuals, context-cost shape 1024, static 2048-slot cache, 32 GB/s DRAM, and projected steady-state decode with prefill excluded. These are projections using measured draft agreement, not measured Sphinx or GPU throughput.

## Frozen-policy results

| Target / draft | Policy | Writing-only tok/s | Diverse-five tok/s | Change | Diverse speedup vs matched AR |
|---|---|---:|---:|---:|---:|
| Llama-2-7B / JackFram-160M | fixed `k=14` | 33.39 | **28.67** | **-14.1%** | 3.95× |
| Llama-2-7B / JackFram-160M | frozen `heuristic_4_32` | 35.32 | **30.90** | **-12.5%** | 4.26× |
| Llama-3.1-8B / Llama-3.2-1B | frozen `recent_4_12_0.8` | 16.56 | **15.68** | **-5.3%** | 2.34× |
| Llama-3.1-8B / Llama-3.2-1B | fixed `k=12` | 13.09 | **12.83** | **-1.9%** | 1.92× |

The 7B headline fixed-policy projection therefore changes from **33.39 to 28.67 tok/s** on the diverse set. Do not replace the old number silently: retain 33.39 as the dated writing-only result and report 28.67 beside it as the frozen diverse-five result.

The 7B target produced all 5,120 capped output tokens. The 8B target produced 5,057 because coding question 126 turn 1 reached EOS at 449 tokens; total-rate calculations use actual committed tokens.

## Category breakdown

There is only one question per category, so these values expose workload sensitivity but are not category-level population estimates.

| Category | 7B fixed `k=14` | 7B frozen `heuristic_4_32` | 8B frozen `recent_4_12_0.8` |
|---|---:|---:|---:|
| Writing | 16.02 | 17.90 | 14.72 |
| Roleplay | 28.39 | 28.56 | 16.83 |
| Reasoning | 42.61 | 46.49 | 19.10 |
| Math | 48.00 | 56.36 | 24.00 |
| Coding | 30.79 | 31.56 | 10.03 |
| **Ratio-of-totals aggregate** | **28.67** | **30.90** | **15.68** |

The large spread is real for these traces. In particular, the 8B/1B pair falls to **10.03 tok/s on coding**, while long math continuations become unusually easy to draft. The five-category mix removes the writing-only selection bias, but the 512-token cap still rewards repetitive tails from these base models.

Truncating every turn to its first 128 target tokens reduces that tail effect:

| Frozen policy | Writing-only first-128 tok/s | Diverse-five first-128 tok/s | Change |
|---|---:|---:|---:|
| 7B fixed `k=14` | 20.67 | **19.78** | -4.3% |
| 7B `heuristic_4_32` | 22.53 | **21.60** | -4.1% |
| 8B `recent_4_12_0.8` | 13.80 | **13.14** | -4.8% |

This is stronger evidence that the much larger full-512 difference is driven partly by how repetition develops later in each answer, not only by the prompt category.

## Validation and artifacts

Actual autoregressive draft rollouts passed for both frozen policies on all ten turns. This validates the agreement replay and controller decisions; it still does not prove numerical equivalence of the deployed multi-token target verifier.

- [Five-question source set](../examples/mtbench_diverse5_questions.jsonl)
- [7B answers and target traces](../run_logs/modal/quantized_standard_sd_20260908/quantized_standard_sd/llama2_7b_mxnf4_attn_head_int6_kivi_diverse5/)
- [8B answers and target traces](../run_logs/modal/quantized_standard_sd_20260908/quantized_standard_sd/llama31_8b_mxnf4_attn_head_int6_kivi_diverse5/)
- [7B JackFram agreement and rollout validation](../run_logs/standard_sd_search_20260908/diverse5/jack160_mxnf4_int6_kivi_turns10/jack160_mxnf4_int6_kivi_turns10_diverse5/agreement.json)
- [8B Llama-1B agreement and rollout validation](../run_logs/standard_sd_search_20260908/diverse5/llama1b_mxnf4_int6_kivi_turns10/llama1b_mxnf4_int6_kivi_turns10_diverse5/agreement.json)
- [7B policy replay](../voyager_out/standard_sd_diverse5_20260908/jack160_mxnf4_int6.json)
- [8B policy replay](../voyager_out/standard_sd_diverse5_20260908/llama1b_mxnf4_int6.json)

The new Modal runners default to `--question-set diverse5` and append `_diverse5` to remote artifact names. Use `--question-set writing5` only to reproduce the original September 7 workload.
