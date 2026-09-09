# Qwama-0.5B / Llama-3.1-8B K sweep

> **Legacy hardware basis:** this sweep uses context 512, 64 GB/s DRAM, and a
> 2 MiB scratchpad. For comparison with the current standard-SD 160M, 135M,
> and 1B results, use
> `docs/qwama_llama31_matched_standard_sd_results_2026-09-08.md` instead.

## Outcome

For `turboderp/Qwama-0.5B-Instruct` drafting base
`meta-llama/Meta-Llama-3.1-8B`, the projected fixed-width optima are:

| Workload | BF16 best | Sphinx-quantized best |
|---|---:|---:|
| Writing IDs 81--85 | `k=11`, **13.55 tok/s** (3.371x normal) | `k=11`, **31.15 tok/s** (2.147x) |
| Mixed IDs 86/96/106/116/126 | `k=10`, **14.26 tok/s** (3.548x) | `k=10`, **32.48 tok/s** (2.239x) |
| Both sets pooled | `k=10`, **13.83 tok/s** (3.441x) | `k=12`, **31.55 tok/s** (2.175x) |

Use **`k=10` as the single robust deployment setting**. It is the pooled BF16
winner and gives 31.50 tok/s in the pooled quantized model, only 0.18% below
the quantized mathematical maximum at `k=12`. The per-set curve is flat enough
near the peak that this distinction is not meaningful on only ten questions.

On the same base-target writing workload, the prior Llama-3.2-1B draft peaked
at 10.17 BF16 tok/s and 25.98 quantized tok/s. Qwama's best writing points are
therefore 33.3% and 19.9% faster, respectively, under the same target cost
anchors.

## Full sweep

| K | Writing tok/step | Writing BF16 tok/s | Writing quant tok/s | Mixed tok/step | Mixed BF16 tok/s | Mixed quant tok/s |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 3.247 | 10.78 | 22.43 | 3.278 | 10.88 | 22.65 |
| 5 | 4.295 | 12.72 | 27.32 | 4.362 | 12.92 | 27.73 |
| 7 | 4.968 | 13.29 | 29.32 | 5.157 | 13.80 | 30.43 |
| 8 | 5.255 | 13.40 | 29.89 | 5.538 | 14.13 | 31.55 |
| 9 | 5.494 | 13.40 | 30.23 | 5.787 | 14.11 | 31.81 |
| 10 | 5.768 | 13.46 | 30.65 | 6.099 | **14.26** | **32.48** |
| 11 | 6.049 | **13.55** | **31.15** | 6.205 | 13.92 | 31.97 |
| 12 | 6.226 | 13.41 | 31.10 | 6.419 | 13.83 | 32.06 |
| 13 | 6.383 | 13.22 | 30.90 | 6.639 | 13.77 | 32.17 |
| 14 | 6.505 | 13.00 | 30.63 | 6.815 | 13.63 | 32.07 |
| 15 | 6.556 | 12.67 | 30.05 | 6.927 | 13.37 | 31.71 |
| 18 | 6.863 | 11.99 | 28.95 | 6.950 | 12.19 | 29.45 |
| 32 | 7.559 | 9.20 | 23.49 | 8.258 | 10.11 | 25.81 |

The mixed set contains one two-turn question from each of writing, roleplay,
reasoning, math, and coding. Pooled throughput is total output tokens divided
by total modeled time, not an average of the two set-level rates.

## Hardware costs and method

| Component | BF16 | Sphinx quantized |
|---|---:|---:|
| Qwama one-token draft | 17.911 ms | 5.895 ms |
| Llama-3.1-8B normal one-token target | 248.785 ms | 68.930 ms |

- Acceptance comes from greedy FP16 A10 runs, both turns, at most 512 output
  tokens per turn. Every K uses its actual draft calls and target verification
  widths from the step traces.
- The Voyager model uses a 64x64 PE array at 1 GHz, 64 GB/s DRAM, and a 2 MiB
  scratchpad at context 512. Rates are compiler schedule projections, not GPU
  timings or measured silicon throughput.
- Qwama's 24-layer cost is affine-extrapolated from direct one- and two-layer
  probes. Llama target widths reuse the matching direct anchors at
  N={1,2,3,4,5,6,9,11,13,19,33}; rare widths are linearly interpolated.
- Graph scope includes decoder layers, final norm, `lm_head`, and warm BF16 KV
  attention, but omits token embedding lookup and prompt prefill. Voyager
  currently classifies zero KV DRAM bytes for these cached-attention graphs.
- The Qwama probes use Voyager compiler `67a0e907f02c`, clean. The saved target
  anchors are the established context-512 base-Llama comparison used by the
  prior 1B sweep.

## Caveats

These are small directional screens. The base target produces repetitive long
tails, so this measures draft agreement rather than answer quality. FP16
batched verification also caused width-dependent termination on one writing
turn and one math turn. Most continuations were unchanged, but rankings that
differ by less than roughly one percent should be treated as tied.

The acceptance run is conventional lossless speculative decoding at each
fixed batch shape. Applying its FP16 agreement to BF16 and quantized hardware
schedules does not prove bit-identical behavior of a deployed quantized
verifier; that still needs an end-to-end implementation check.

## Artifacts

- Machine-readable comparison and detailed table:
  `voyager_out/qwama_llama31_k_sweep_ctx512_20260908/`
- Raw per-K answers, traces, components, steps, and run configurations:
  `run_logs/modal/qwama_llama31_8b_{writing5,diverse5}_k*/`
- Resumable sweep launcher: `scripts/run_qwama_on_modal.py`
- Hardware/acceptance summarizer: `tools/summarize_qwama_k_sweep.py`
