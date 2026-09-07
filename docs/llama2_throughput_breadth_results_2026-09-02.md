# Llama-2-7B throughput breadth sweep

## Outcome

The breadth-stage winner is `hybrid n64/g4/m3 + AMD k14`: selective n-gram lookup at width 64 for suffix matches of at least three tokens, falling back to AMD-135M at `k=14`. It reached 8.245 output tokens per target verification and projects to 3.854x Sphinx throughput (53.2 tok/s) and 6.513x BF16 throughput (29.7 tok/s). The BF16-only optimum shifts narrowly to `hybrid n96/g4/m3 + AMD k14` at 6.556x (29.9 tok/s).

## Sphinx-quantized ranking

| rank | method | kind | tok/step | neural calls/step | projected speedup | projected tok/s |
|---:|---|---|---:|---:|---:|---:|
| 1 | AMD-135M hybrid n64/g4/m3 + AMD k14 | hybrid | 8.245 | 9.92 | 3.854x | 53.2 |
| 2 | AMD-135M hybrid n96/g4/m3 + AMD k14 | hybrid | 8.519 | 10.25 | 3.752x | 51.8 |
| 3 | AMD-135M hybrid n32/g4/m3 + AMD k14 | hybrid | 7.585 | 9.13 | 3.639x | 50.3 |
| 4 | AMD-135M hybrid n32/g4/m4 + AMD k14 | hybrid | 7.596 | 9.58 | 3.622x | 50.0 |
| 5 | none ngram_n32_g4 | ngram_lookup | 4.429 | 0.00 | 2.885x | 39.9 |
| 6 | AMD-135M k14 | neural_draft | 6.275 | 13.91 | 2.835x | 39.2 |
| 7 | AMD-135M k12 | neural_draft | 5.953 | 11.93 | 2.782x | 38.4 |
| 8 | AMD-135M k8 adaptive[4,16] | adaptive | 5.511 | 7.85 | 2.771x | 38.3 |
| 9 | AMD-135M k16 | neural_draft | 6.275 | 15.86 | 2.745x | 37.9 |
| 10 | JackFram-160M k12 | neural_draft | 5.926 | 11.90 | 2.717x | 37.5 |
| 11 | AMD-135M k20 | neural_draft | 6.556 | 19.81 | 2.696x | 37.2 |
| 12 | none ngram_n16_g4 | ngram_lookup | 4.070 | 0.00 | 2.686x | 37.1 |
| 13 | JackFram-160M k16 | neural_draft | 6.206 | 15.84 | 2.650x | 36.6 |
| 14 | AMD-135M k10 | neural_draft | 5.464 | 9.94 | 2.646x | 36.6 |
| 15 | JackFram-68M k16 | neural_draft | 4.947 | 15.80 | 2.600x | 35.9 |
| 16 | JackFram-68M k12 | neural_draft | 4.790 | 11.90 | 2.586x | 35.7 |
| 17 | AMD-135M k8 | neural_draft | 5.049 | 7.97 | 2.534x | 35.0 |
| 18 | JackFram-160M k8 | neural_draft | 5.089 | 7.93 | 2.521x | 34.8 |
| 19 | JackFram-68M k8 | neural_draft | 4.238 | 7.96 | 2.354x | 32.5 |
| 20 | none ngram_n8_g4 | ngram_lookup | 3.445 | 0.00 | 2.257x | 31.2 |
| 21 | AMD-135M k5 | neural_draft | 4.093 | 4.98 | 2.178x | 30.1 |
| 22 | JackFram-160M k5 | neural_draft | 4.031 | 4.98 | 2.123x | 29.3 |
| 23 | JackFram-68M k5 | neural_draft | 3.629 | 4.97 | 2.063x | 28.5 |
| 24 | AMD-135M k3 | neural_draft | 3.159 | 2.99 | 1.749x | 24.2 |
| 25 | JackFram-160M k3 | neural_draft | 3.164 | 2.99 | 1.742x | 24.1 |
| 26 | JackFram-68M k3 | neural_draft | 2.951 | 2.99 | 1.702x | 23.5 |

## BF16 top five

| rank | method | projected speedup | projected tok/s |
|---:|---|---:|---:|
| 1 | AMD-135M hybrid n96/g4/m3 + AMD k14 | 6.556x | 29.9 |
| 2 | AMD-135M hybrid n64/g4/m3 + AMD k14 | 6.513x | 29.7 |
| 3 | AMD-135M hybrid n32/g4/m3 + AMD k14 | 6.199x | 28.2 |
| 4 | AMD-135M hybrid n32/g4/m4 + AMD k14 | 6.166x | 28.1 |
| 5 | AMD-135M k14 | 4.786x | 21.8 |

## What the breadth sweep established

- Fixed neural drafting peaks around AMD-135M `k=14`; `k=16` produced no additional tokens per step and `k=20` did not repay its extra draft work.
- AMD-135M remains better than JackFram-160M after extending both beyond `k=8`. JackFram-68M is cheap but loses too much acceptance.
- Bounded adaptive `k=4..16` helps over `k=8` but does not beat the fixed `k=12–14` frontier on this workload.
- Standalone n-gram lookup wastes too many one-token fallback steps. Selective lookup plus a neural fallback is the important composition.
- The width-32, width-64, and width-96 hybrids used exactly the same 6,160 AMD draft calls. Wider lookup reduced target verifications from 675 to 621 to 601. Width 96 crossed a steep target-schedule cost boundary: it lost to width 64 for Sphinx quantization, while winning BF16 by only 0.7%.
- TinyLlama-1.1B gate: 4.063 tokens/step at `k=8`; it was rejected before a full run.

## Scope and caveats

All ranked acceptance runs use MT-Bench writing questions 81–85, both turns, greedy FP16 on A10G, and 512 generated tokens per turn (5,120 tokens/configuration). The run is intentionally a breadth screen. The plain Llama-2 base target often enters repetitive tails, which makes lookup unusually effective and is not representative of every deployment workload.

The new screening configurations logged approximately 0.77 A10G-hours of generation time. This excludes container/model-loading overhead and reuses the previously collected `k=3,5,8` results.

Projected throughput combines measured acceptance with Voyager warm-decode schedules at context 512. Target widths N=1,4,6,9,15,33,65,97 are direct anchors; other widths are linearly interpolated. Full-model costs are affine extrapolations from one- and two-layer graphs. The target proxy uses Vicuna-7B v1.3 because its scheduled decoder tensor shapes match Llama-2-7B. Voyager estimates are not silicon measurements and currently do not classify KV traffic separately.

Quantized throughput still reuses FP16 acceptance. Also, batched FP16 verification is not bitwise invariant across widths near argmax ties, so some continuations differ even though token-accounting invariants pass. Confirm the winning policy on representative continuations and the deployed numeric format before treating the speedup as production throughput.

## Artifacts

- Machine-readable comparison: `voyager_out/llama2_throughput_breadth_ctx512_20260902/comparison.json`
- Acceptance logs: `run_logs/modal/gpu_suite_limit5_llama2_*`
- Cost anchors: `voyager_out/llama2_draft_sweep_ctx512_20260901/target_proxy`
- Hybrid decoder: `decoders/stripped_down_llama_assisted_decoder.py`
- Modal matrix: `scripts/run_on_modal.py`
- Summarizer: `tools/summarize_llama2_throughput_breadth.py`
