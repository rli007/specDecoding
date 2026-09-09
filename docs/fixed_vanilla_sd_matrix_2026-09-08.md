# Fixed-length vanilla speculative-decoding matrix — September 8, 2026

## Scope and comparison rule

This report includes only greedy, single-chain, fixed-length vanilla
speculative decoding. It excludes adaptive controllers, confidence stopping,
trees, EAGLE, Medusa, lookup drafting, and batching. The primary table is the
strict apples-to-apples comparison in which both target and draft cost graphs
use `mxnf4_attn_head_int6`. A second table shows the best tested fixed-length
draft precision, because that is the source of several higher numbers in the
September 7 report.

All throughput and latency results are Sphinx hardware projections, not GPU
throughput and not end-to-end measurements on fabricated silicon.

For the same pairs split into separate `mxnf4_attn_head_int6` and
`mxnf4_int6` tables, with writing/mixed subrows and expanded model-cost
columns, see `docs/fixed_vanilla_sd_two_qconfig_tables_2026-09-08.md`.

## Common speculative-decoding parameters

| Parameter | Value |
|---|---|
| Algorithm | Lossless greedy vanilla SD; one autoregressive draft chain |
| Sampling | Greedy argmax for target and draft; no sampling temperature |
| User batch | 1 |
| Fixed draft sweep | Requested `k = 1..32` |
| Target verification input | `N = k + 1`: pending committed token plus `k` guesses |
| Output per ordinary step | Accepted draft prefix plus one target correction/bonus token |
| Draft work | First guess uses carried logits; `k-1` sequential draft forwards; then one-token correction catch-up or two-token full-accept catch-up |
| Boundary rule | Requested `k` is capped near KIVI residual folds and the end of output; therefore “fixed k” is a fixed maximum, not literally the width of every step |
| Target continuation | Saved greedy continuation from the quantized target |
| Writing set | MT-Bench IDs 81–85, all writing; 2 turns/question; 512-token cap; 5,120 output tokens per pair |
| Mixed set | IDs 86, 96, 106, 116, 126: writing, roleplay, reasoning, math, coding; 2 turns/question; 512-token cap |
| Rate aggregation | Total output tokens / total modeled target-plus-draft time; never an average of turn rates |
| Prefill | Excluded |

## Common hardware and numerical parameters

| Parameter | Value |
|---|---|
| DRAM | 16 GiB, 32 GB/s, 100 ns modeled access latency |
| Scratchpad | 1.75 MiB = 1,835,008 bytes |
| Memory organization | 16 banks × 32 bytes; double-buffered L2 |
| Compute | 64×64 PE array, 1 GHz; inherited vector width 64 |
| Local buffers | Input 1,024; weight 1,024; accumulation 1,024 in compiler configuration units |
| Cost context | 1,024 tokens |
| Static cache | 2,048 slots |
| KV cache | KIVI uint2, 128-token residual, baked; signed FP8 scale parameters |
| Target qconfig | `mxnf4_attn_head_int6` for both targets |
| Norm / softmax | BF16 |
| Cost compiler | Voyager `67a0e907f02c8af29ec4061187e786fb89b97d23` |

## Pair and runtime matrix

| Short name | Target | Draft | Strict draft cost qconfig | Vocab | Acceptance runtime |
|---|---|---|---|---:|---|
| 160M/7B | `meta-llama/Llama-2-7b-hf` | `JackFram/llama-160m` | `mxnf4_attn_head_int6` | 32,000 | Quantized draft, teacher-forced agreement |
| 135M/7B | `meta-llama/Llama-2-7b-hf` | `amd/AMD-Llama-135m` | `mxnf4_attn_head_int6` | 32,000 | Quantized draft, teacher-forced agreement |
| 500M/8B | `meta-llama/Meta-Llama-3.1-8B` | `turboderp/Qwama-0.5B-Instruct` | `mxnf4_attn_head_int6` | 128,256 model logits | Quantized draft, teacher-forced agreement |
| 1B/8B | `meta-llama/Meta-Llama-3.1-8B` | `meta-llama/Llama-3.2-1B` | `mxnf4_attn_head_int6` | 128,256 | Quantized draft, teacher-forced agreement |

## Strict-qconfig writing results

These are the best `k` values after screening all 32 fixed lengths on the same
five writing questions. “Proposal acceptance” is accepted draft tokens divided
by actually proposed tokens after boundary caps. “Full blocks” is the number of
nonempty steps with all proposals accepted divided by all verification steps.
The latter denominator deliberately retains boundary/end steps, so its value is
lower than a conditional full-block rate.

| Pair | Best k | Proposal acceptance | Full blocks | Accepted draft tok/step | Output tok/step | Throughput | Speedup vs AR | Mean latency/output tok |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 160M/7B | 14 | 42.12% | 21.88% | 5.259 | 6.259 | **28.29 tok/s** | 3.898× | 35.343 ms |
| 135M/7B | 14 | 43.72% | 25.09% | 5.424 | 6.424 | **29.97 tok/s** | 4.128× | 33.372 ms |
| 500M/8B Qwama | 6 | 49.16% | 33.58% | 2.762 | 3.762 | **16.35 tok/s** | 2.445× | 61.150 ms |
| 1B/8B | 5 | 68.34% | 53.61% | 3.197 | 4.197 | **14.66 tok/s** | 2.192× | 68.221 ms |

The key result is that acceptance alone does not determine throughput. The 1B
draft has the highest acceptance, but its 27.862 ms single-token draft forward
makes it the slowest pair. Quantized Qwama has lower acceptance than the 1B
draft but is more than twice as cheap per sequential draft call.

## Strict-qconfig component costs

The target AR latency is 137.757 ms/token (7.259 tok/s) for Llama-2-7B and
149.525 ms/token (6.688 tok/s) for Llama-3.1-8B. Nominal verification cost is
the target `N=k+1` anchor; average step costs are slightly different because
budgets are capped at residual boundaries and output ends.

| Pair | Draft N=1 | Draft N=2 | Nominal target verify | Avg target/step | Avg draft/step | Target / draft time share | Modeled time for workload |
|---|---:|---:|---:|---:|---:|---:|---:|
| 160M/7B, k=14 | 4.850 ms | 5.196 ms | N=15: 163.005 ms | 160.371 ms | 60.849 ms | 72.5% / 27.5% | 180.958 s |
| 135M/7B, k=14 | 4.342 ms | 4.678 ms | N=15: 163.005 ms | 160.232 ms | 54.150 ms | 74.7% / 25.3% | 170.863 s |
| 500M/8B, k=6 | 13.072 ms | 13.209 ms | N=7: 156.609 ms | 156.106 ms | 73.935 ms | 67.9% / 32.1% | 313.086 s |
| 1B/8B, k=5 | 27.862 ms | 28.064 ms | N=6: 155.036 ms | 154.651 ms | 131.653 ms | 54.0% / 46.0% | 349.291 s |

## Best tested fixed-length draft precision

This table is not strictly qconfig-matched: it allows each pair to use its best
completed fixed-k draft precision. The targets and hardware remain identical.

| Pair | Draft precision | Best k | Proposal acceptance | Full blocks | Output tok/step | Throughput | Latency/output tok | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 160M/7B | NF4 weights / INT6 activations (`mxnf4_int6`) | 14 | 51.52% | 32.76% | 7.356 | **33.39 tok/s** | 29.950 ms | 4.600× |
| 135M/7B | NF4 weights / INT6 activations (`mxnf4_int6`) | 14 | 47.75% | 28.13% | 6.891 | **32.20 tok/s** | 31.057 ms | 4.436× |
| 500M/8B Qwama | Original mix (`mxnf4_attn_head_int6`) | 6 | 49.16% | 33.58% | 3.762 | **16.35 tok/s** | 61.150 ms | 2.445× |
| 1B/8B | NF4 weights / INT6 activations (`mxnf4_int6`) | 7 | 63.64% | 49.35% | 5.115 | **15.10 tok/s** | 66.247 ms | 2.257× |

For reference, the other completed writing-only fixed maxima were AMD-135M
BF16 activations at 30.48 tok/s, Llama-1B BF16 activations at 14.98 tok/s, and
Llama-1B original mix at 14.66 tok/s. No second Qwama draft precision has been
collected.

## Mixed-set fixed-length results

The frozen column applies the writing-selected `k` without retuning. The final
column chooses `k` on the mixed evaluation itself and is therefore optimistic.
The completed mixed collectors used the best INT6-activation variant for 160M
and 1B, and the original quantized mix for Qwama.

| Pair | Draft precision | Writing-selected k | Frozen mixed acceptance | Frozen mixed tok/s | Mixed-screen best k | Mixed-screen acceptance | Mixed-screen tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| 160M/7B | `mxnf4_int6` | 14 | 42.44% | **28.67** | 11 | 49.71% | **29.14** |
| 135M/7B | — | 14 | N/R | N/R | N/R | N/R | N/R |
| 500M/8B Qwama | `mxnf4_attn_head_int6` | 6 | 44.95% | **15.38** | 5 | 50.20% | **15.58** |
| 1B/8B | `mxnf4_int6` | 7 | 58.91% | **14.22** | 5 | 67.97% | **14.64** |

The mixed collector was not run for AMD-135M, so no honest mixed result exists
for that pair. The mixed set produced 5,120 target tokens for 7B and 5,057 for
8B because coding question 126 turn 1 reached EOS at 449 tokens.

## Complete strict-qconfig writing throughput sweep

Values are projected output tokens/second. Boldface is omitted so that rounded
near-ties remain visible; the exact maxima are identified above.

| k | 160M/7B | 135M/7B | 500M/8B | 1B/8B |
|---:|---:|---:|---:|---:|
| 1 | 12.60 | 12.75 | 11.03 | 10.50 |
| 2 | 16.97 | 17.25 | 13.52 | 12.63 |
| 3 | 20.12 | 20.43 | 15.14 | 13.88 |
| 4 | 22.30 | 23.12 | 16.02 | 14.47 |
| 5 | 24.14 | 24.85 | 16.19 | 14.66 |
| 6 | 25.44 | 26.41 | 16.35 | 14.66 |
| 7 | 26.22 | 27.50 | 16.30 | 14.59 |
| 8 | 27.10 | 28.55 | 16.11 | 14.18 |
| 9 | 27.27 | 29.51 | 15.81 | 14.02 |
| 10 | 27.34 | 29.67 | 15.50 | 13.71 |
| 11 | 28.07 | 29.57 | 15.10 | 13.41 |
| 12 | 27.73 | 29.58 | 14.74 | 13.09 |
| 13 | 27.89 | 29.69 | 14.42 | 12.65 |
| 14 | 28.29 | 29.97 | 14.00 | 12.34 |
| 15 | 27.79 | 29.62 | 13.59 | 12.04 |
| 16 | 27.57 | 29.49 | 13.20 | 11.68 |
| 17 | 27.28 | 29.53 | 12.90 | 11.31 |
| 18 | 26.82 | 29.17 | 12.64 | 11.05 |
| 19 | 26.60 | 29.30 | 12.33 | 10.73 |
| 20 | 26.52 | 29.04 | 12.12 | 10.43 |
| 21 | 26.11 | 28.66 | 11.85 | 10.21 |
| 22 | 25.97 | 28.23 | 11.56 | 9.97 |
| 23 | 25.58 | 27.83 | 11.36 | 9.75 |
| 24 | 25.25 | 27.71 | 11.20 | 9.52 |
| 25 | 24.85 | 27.42 | 10.94 | 9.32 |
| 26 | 24.84 | 27.18 | 10.71 | 9.10 |
| 27 | 24.57 | 26.91 | 10.51 | 8.91 |
| 28 | 24.41 | 27.02 | 10.29 | 8.72 |
| 29 | 24.07 | 26.62 | 10.08 | 8.56 |
| 30 | 23.71 | 26.23 | 9.88 | 8.39 |
| 31 | 23.41 | 25.96 | 9.69 | 8.26 |
| 32 | 23.08 | 25.64 | 9.51 | 8.09 |

## Caveats

1. These are compiler-model projections using measured agreement, not measured
   end-to-end Sphinx latency. Prefill, host/controller work, transfers, cache
   commit/fold implementation overhead, and serving contention are excluded.
2. The target block verifier was priced but not executed during policy replay.
   Saved quantized target continuations and sequential draft execution determine
   the greedy acceptance schedule. This is exact for ideal lossless greedy SD,
   but does not prove that a deployed quantized multi-token verifier has
   identical logits or cache state.
3. Qwama acceptance is now executable and quantized. The earlier embedding
   failure came from an out-of-vocabulary right-padding alias, not the real
   prompt tokens or an activation-codebook index. The older BF16-agreement
   23.21/23.03 tok/s figures are superseded by 16.35/15.58 tok/s.
4. Selecting the best `k` on all five questions uses evaluation data. Frozen-k
   mixed results are less selection-biased than mixed-screen maxima, but neither
   five-question set is large enough for a population claim.
5. The 512-token cap often includes repetitive base-model tails. Early-output
   results are lower and the diverse set materially reduces the 160M/7B rate.
6. Compiler costs extrapolate one decoder layer to the full model and linearly
   interpolate missing target widths. Direct target anchors cover the important
   widths. The 7B cost probe uses seeded random weights with the exact
   architecture; schedule shapes, rather than output quality, drive cost.
7. “Mean latency/output tok” is exactly 1/throughput for steady-state decode. It
   is not time to first token and should not be combined with prefill latency.
8. Qwama's tokenizer exposes an extra ID-128256 padding alias outside its
   128,256-logit model vocabulary. No evaluated prompt or target uses that
   alias, but block-aligned right padding did. The runner now replaces only an
   out-of-range padding ID with an in-vocabulary EOS before prefill.

## Source artifacts

- Strict writing policy curves: `voyager_out/standard_sd_search_20260907/policy_search/`
- Qwama matched curves: `voyager_out/qwama_standard_sd_20260908/`
- Mixed replays: `voyager_out/standard_sd_diverse5_20260908/`
- Agreement records: `run_logs/standard_sd_search_20260907/results/` and
  `run_logs/standard_sd_search_20260908/diverse5/`
- Direct compiler costs: `voyager_out/standard_sd_search_20260907/costs*/`
