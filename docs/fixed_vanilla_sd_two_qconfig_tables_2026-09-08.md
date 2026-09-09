# Fixed vanilla SD: two draft-qconfig tables — September 8, 2026

## Scope

These tables compare fixed-length, greedy, single-chain speculative decoding
on the matched Sphinx hardware model: 32 GB/s DRAM, 1.75 MiB scratchpad,
16 banks x 32 B, a 64x64 array, and 1 GHz. The target always uses
`mxnf4_attn_head_int6`; the two tables vary the **draft** qconfig. Both target
and draft use KIVI uint2 KV caches with a 128-token residual. Context cost is
modeled at 1,024 tokens with a static 2,048-slot cache. Prefill is excluded.

Each measured row chooses the throughput-maximizing fixed `k` on that
benchmark. Consequently, the mixed-set `k` is mixed-set-selected rather than
frozen from writing. `N/R` means that exact draft-qconfig/benchmark combination
was not run; model costs are still shown where an applicable compiler probe
exists.

Pair labels denote `JackFram/llama-160m` with Llama-2-7B, AMD-Llama-135M with
Llama-2-7B, Qwama-0.5B-Instruct with Llama-3.1-8B, and Llama-3.2-1B with
Llama-3.1-8B, respectively.

Cost and latency columns are milliseconds:

- **Target N=1** is the target's normal one-token autoregressive cost.
- **Draft N=1/N=2** gives the draft's one- and two-position forward costs.
- **Target verify** is the nominal target cost at `N=k+1` positions.
- **Avg target/step** and **avg draft/step** include actual KIVI-boundary and
  end-of-output caps over the benchmark.
- **Latency/output** is `1000 / throughput`; it is steady-state decode latency,
  not time to first token.

## Draft qconfig: `mxnf4_attn_head_int6`

| Pair | Benchmark | Best k | Proposal acceptance | Full blocks | Accepted draft tok/step | Output tok/step | Target N=1 | Draft N=1/N=2 | Target verify | Avg target/step | Avg draft/step | Throughput | Speedup vs AR | Latency/output |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 160M/7B | Writing | 14 | 42.12% | 21.88% | 5.259 | 6.259 | 137.757 | 4.850 / 5.196 | 163.005 | 160.371 | 60.849 | **28.29 tok/s** | 3.898x | 35.343 |
| 160M/7B | Mixed | N/R | N/R | N/R | N/R | N/R | 137.757 | 4.850 / 5.196 | N/R | N/R | N/R | N/R | N/R | N/R |
| 135M/7B | Writing | 14 | 43.72% | 25.09% | 5.424 | 6.424 | 137.757 | 4.342 / 4.678 | 163.005 | 160.232 | 54.150 | **29.97 tok/s** | 4.128x | 33.372 |
| 135M/7B | Mixed | N/R | N/R | N/R | N/R | N/R | 137.757 | 4.342 / 4.678 | N/R | N/R | N/R | N/R | N/R | N/R |
| 500M/8B Qwama | Writing | 6 | 49.16% | 33.58% | 2.762 | 3.762 | 149.525 | 13.072 / 13.209 | 156.609 | 156.106 | 73.935 | **16.35 tok/s** | 2.445x | 61.150 |
| 500M/8B Qwama | Mixed | 5 | 50.20% | 32.64% | 2.383 | 3.383 | 149.525 | 13.072 / 13.209 | 155.036 | 154.719 | 62.458 | **15.58 tok/s** | 2.329x | 64.204 |
| 1B/8B | Writing | 5 | 68.34% | 53.61% | 3.197 | 4.197 | 149.525 | 27.862 / 28.064 | 155.036 | 154.651 | 131.653 | **14.66 tok/s** | 2.192x | 68.221 |
| 1B/8B | Mixed | N/R | N/R | N/R | N/R | N/R | 149.525 | 27.862 / 28.064 | N/R | N/R | N/R | N/R | N/R | N/R |

## Draft qconfig: `mxnf4_int6`

| Pair | Benchmark | Best k | Proposal acceptance | Full blocks | Accepted draft tok/step | Output tok/step | Target N=1 | Draft N=1/N=2 | Target verify | Avg target/step | Avg draft/step | Throughput | Speedup vs AR | Latency/output |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 160M/7B | Writing | 14 | 51.52% | 32.76% | 6.356 | 7.356 | 137.757 | 4.851 / 5.198 | 163.005 | 160.103 | 60.217 | **33.39 tok/s** | 4.600x | 29.950 |
| 160M/7B | Mixed | 11 | 49.71% | 29.32% | 4.981 | 5.981 | 137.757 | 4.851 / 5.198 | 158.054 | 156.307 | 48.927 | **29.14 tok/s** | 4.015x | 34.313 |
| 135M/7B | Writing | 14 | 47.75% | 28.13% | 5.891 | 6.891 | 137.757 | 4.343 / 4.680 | 163.005 | 160.110 | 53.901 | **32.20 tok/s** | 4.436x | 31.057 |
| 135M/7B | Mixed | N/R | N/R | N/R | N/R | N/R | 137.757 | 4.343 / 4.680 | N/R | N/R | N/R | N/R | N/R | N/R |
| 500M/8B Qwama | Writing | N/R | N/R | N/R | N/R | N/R | 149.525 | N/R | N/R | N/R | N/R | N/R | N/R | N/R |
| 500M/8B Qwama | Mixed | N/R | N/R | N/R | N/R | N/R | 149.525 | N/R | N/R | N/R | N/R | N/R | N/R | N/R |
| 1B/8B | Writing | 7 | 63.64% | 49.35% | 4.115 | 5.115 | 149.525 | 27.867 / 28.073 | 158.182 | 157.458 | 181.387 | **15.10 tok/s** | 2.257x | 66.247 |
| 1B/8B | Mixed | 5 | 67.97% | 53.07% | 3.200 | 4.200 | 149.525 | 27.867 / 28.073 | 155.036 | 154.681 | 132.313 | **14.64 tok/s** | 2.188x | 68.329 |

## Reading the results

On writing, moving the 160M draft from `mxnf4_attn_head_int6` to
`mxnf4_int6` raises proposal acceptance from 42.12% to 51.52% and throughput
from 28.29 to 33.39 tok/s. The 135M pair also improves, from 29.97 to 32.20
tok/s. For 1B/8B the change is smaller: 14.66 to 15.10 tok/s. Qwama remains
the faster tested 8B draft under its available qconfig despite substantially
lower acceptance than the 1B draft, because its N=1 draft cost is 13.072 ms
instead of about 27.9 ms.

The normal target-only rates are 7.259 tok/s for Llama-2-7B and 6.688 tok/s
for Llama-3.1-8B. `Full blocks` uses all verification steps as its denominator,
including boundary/end steps with no proposals; it is therefore lower than a
conditional full-nonempty-block rate.

## Coverage and caveats

1. The target stays at `mxnf4_attn_head_int6` in both tables. There is no
   target-side `mxnf4_int6` cost sweep, so the second table changes only the
   draft qconfig.
2. Mixed results were collected only for 160M/7B and 1B/8B at `mxnf4_int6`,
   and Qwama/8B at `mxnf4_attn_head_int6`. The missing rows cannot be derived
   honestly from another precision because acceptance changes with draft
   quantization.
3. These are compiler-model projections using measured quantized-draft
   agreement, not measured end-to-end chip latency. Prefill, host/controller
   work, transfers, cache commit/fold overhead, and serving contention are
   excluded.
4. Best `k` is selected on each displayed benchmark. Mixed-set maxima are
   optimistic compared with freezing the writing-selected `k` before mixed
   evaluation.
5. The target block verifier is costed rather than executed during policy
   replay. Saved quantized-target continuations and autoregressive draft
   execution determine the greedy acceptance schedule. Qwama's quantized
   `fixed_k12` replay was separately validated on all writing and mixed turns.
6. Writing contains MT-Bench questions 81--85, two turns each and 512 target
   tokens per turn. Mixed contains questions 86, 96, 106, 116, and 126. The
   8B mixed set has 5,057 tokens because question 126 turn 1 reached EOS at 449
   tokens; the other completed workloads contain 5,120 tokens.

## Sources

- Writing policy results and model costs:
  `voyager_out/standard_sd_search_20260907/policy_search/`
- Mixed 160M and 1B results:
  `voyager_out/standard_sd_diverse5_20260908/`
- Quantized Qwama writing and mixed results:
  `voyager_out/qwama_standard_sd_20260908/`
- Acceptance records: `run_logs/standard_sd_search_20260907/results/` and
  `run_logs/standard_sd_search_20260908/diverse5/`
