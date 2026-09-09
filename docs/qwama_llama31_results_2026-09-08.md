# Qwama-0.5B draft results for base Llama-3.1-8B

> The current matched 32 GB/s, 1.75 MiB standard-SD projection is in
> `docs/qwama_llama31_matched_standard_sd_results_2026-09-08.md`. The initial
> gate and follow-up fixed-K sweep below use the older hardware model.

## Outcome

The completed K and hardware-cost sweep is reported in
`docs/qwama_llama31_k_sweep_results_2026-09-08.md`. Its robust combined-workload
recommendation is `k=10`; the set-specific projected optima are `k=11` for
writing and `k=10` for the mixed set.

`turboderp/Qwama-0.5B-Instruct` loads successfully with the Llama-3 tokenizer
and works as a conventional neural draft for `meta-llama/Meta-Llama-3.1-8B`.
At fixed `k=8`, it produced **5.255 output tokens per target verification** on
the five-question writing set and **5.538** on the diverse-five set.

On the same writing workload, the existing `meta-llama/Llama-3.2-1B` `k=8`
run produced 5.894 output tokens per verification. Qwama therefore gives up
10.8% of the 1B draft's acceptance efficiency, but is much smaller. Do not
select between them from acceptance alone: Qwama needs its own compiled draft
cost before a Sphinx throughput comparison is valid.

## Aggregate results

| Set | Questions / turns | Output tokens | Target verifications | Accepted draft tok/verification | Output tok/verification | Accepted draft tok/draft call | Fully accepted blocks | Reference A10 tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Writing IDs 81--85 | 5 / 10 | 5,087 | 968 | 4.255 | 5.255 | 0.534 | 39.8% | 20.78 |
| Diverse IDs 86/96/106/116/126 | 5 / 10 | 4,641 | 838 | 4.538 | 5.538 | 0.571 | 43.9% | 21.14 |

The A10 rate is retained only as a reference-run measurement. This inspectable
runner rebuilds target and assistant KV state, so it is not an optimized GPU
benchmark or a Sphinx hardware projection.

## Diverse-five category breakdown

There is one two-turn question per category, so these numbers expose workload
sensitivity rather than estimating category-level performance.

| Category (question) | Output tokens | Target verifications | Output tok/verification |
|---|---:|---:|---:|
| Writing (86) | 1,024 | 213 | 4.808 |
| Roleplay (96) | 1,024 | 226 | 4.531 |
| Reasoning (106) | 545 | 70 | 7.786 |
| Math (116) | 1,024 | 151 | 6.781 |
| Coding (126) | 1,024 | 178 | 5.753 |

## Scope and interpretation

- Target: base `meta-llama/Meta-Llama-3.1-8B`, not the Instruct checkpoint.
- Draft: `turboderp/Qwama-0.5B-Instruct`; greedy FP16, constant `k=8`.
- Workload: both turns, up to 512 generated tokens per turn. The writing set is
  official MT-Bench IDs 81--85. The separate diverse set is IDs 86, 96, 106,
  116, and 126, one each from writing, roleplay, reasoning, math, and coding.
- The diverse run generated fewer than 5,120 tokens because reasoning question
  106 turn 1 reached EOS after 33 tokens. Writing question 81 turn 2 reached EOS
  after 479 tokens, giving the writing run 5,087 tokens.
- These base-model continuations contain repetitive long tails and weak visible
  answers. The run measures lossless draft agreement, not answer quality.
- This file records the initial `k=8` gate. The follow-up report sweeps 13 K
  values, compiles Qwama hardware costs, and compares projected throughput.

## Artifacts

- Writing summary: `run_logs/modal/qwama_llama31_8b_writing5_k8/summary.json`
- Diverse summary: `run_logs/modal/qwama_llama31_8b_diverse5_k8/summary.json`
- Each directory also contains answers, full step traces, component logs, and
  the exact run configuration.
- Reproducible narrow Modal launcher: `scripts/run_qwama_on_modal.py`
