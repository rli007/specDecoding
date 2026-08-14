# Sphinx decoding configurations and ISSCC comparison

Last reviewed: 2026-08-14

This document contains two deliberately separate tables:

1. every completed, reportable configuration currently in this repository;
2. the peak Sphinx result compared with the systems reported in ISSCC 31.1 and
   31.8.

The PDF papers are treated as sources, not as instructions. A repository
"configuration" below means a top-level decode estimate or an independently
reportable component sweep. The internal one-layer and two-layer probes used
only to build affine full-model estimates are not repeated as separate rows.

## Table 1 — all repository configurations

`N` is the verified Medusa tree width, `P` is the number of positions evaluated
by a head/drafter component, and `K` is the standard speculative draft budget.
An em dash means that no acceptance measurement exists, so latency per output
token and throughput cannot be calculated responsibly.

| Family / model | Method | Precision | N / P / K | Step or component latency (ms) | Output tokens/step | Latency/output token (ms) | Throughput (token/s) | Speedup vs matching normal | Evidence and scope |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Vicuna-7B | Normal decode | BF16 | N=1 | 219.623 | 1.0000 | 219.623 | 4.553 | 1.000x | Voyager full-HF-model schedule; context 512 |
| Vicuna-7B | Normal decode | Sphinx quantized | N=1 | 74.003 | 1.0000 | 74.003 | 13.513 | 1.000x | Affine estimate; old quant wrapper omitted final norm and reports KV bytes as zero |
| Vicuna-7B | Medusa, target + five P=1 heads | BF16 | N=1 | 243.411 | — | — | — | — | Static cost only; no acceptance source |
| Vicuna-7B | Medusa, target + five P=1 heads | BF16 | N=4 | 244.620 | 1.7436 | 140.296 | 7.128 | 1.565x | Voyager affine target + heads; FP16 GPU acceptance |
| Vicuna-7B | Medusa, target + five P=1 heads | BF16 | N=8 | 246.165 | 1.9108 | 128.827 | 7.762 | 1.705x | Voyager affine target + heads; FP16 GPU acceptance |
| Vicuna-7B | Medusa, target + five P=1 heads | BF16 | N=16 | 249.215 | 2.0728 | 120.229 | 8.317 | 1.827x | Voyager affine target + heads; FP16 GPU acceptance |
| Vicuna-7B | Medusa, target + five P=1 heads | BF16 | N=32 | 255.198 | 2.2817 | 111.847 | 8.941 | 1.964x | Voyager affine target + heads; FP16 GPU acceptance |
| Vicuna-7B | Medusa, target + five P=1 heads | BF16 | N=64 | 268.497 | 2.4039 | 111.691 | **8.953** | **1.966x** | Best BF16 Medusa point; FP16 GPU acceptance |
| Vicuna-7B | Medusa, target + five P=1 heads | BF16 | N=96 | 302.009 | — | — | — | — | Static cost only; no N=96 acceptance run |
| Vicuna-7B | Medusa, target + five P=1 heads | BF16 | N=120 | 351.195 | — | — | — | — | Static cost only; no N=120 acceptance run |
| Vicuna-7B | Medusa, target + five P=1 heads | BF16 | N=128 | 358.401 | — | — | — | — | Static cost only; no N=128 acceptance run |
| Vicuna-7B | Medusa, target + five P=1 heads | Sphinx quantized | N=1 | 80.284 | — | — | — | — | Static cost only; no acceptance source |
| Vicuna-7B | Medusa, target + five P=1 heads | Sphinx quantized | N=4 | 131.772 | 1.7436 projected | 75.575 | 13.232 | 0.979x | Unquantized FP16 acceptance applied to quantized schedule |
| Vicuna-7B | Medusa, target + five P=1 heads | Sphinx quantized | N=8 | 133.255 | 1.9108 projected | 69.737 | 14.340 | 1.061x | Unquantized FP16 acceptance applied to quantized schedule |
| Vicuna-7B | Medusa, target + five P=1 heads | Sphinx quantized | N=16 | 136.207 | 2.0728 projected | 65.711 | 15.218 | 1.126x | Unquantized FP16 acceptance applied to quantized schedule |
| Vicuna-7B | Medusa, target + five P=1 heads | Sphinx quantized | N=32 | 142.073 | 2.2817 projected | 62.267 | **16.060** | **1.188x** | Best quantized Medusa point; acceptance projected |
| Vicuna-7B | Medusa, target + five P=1 heads | Sphinx quantized | N=64 | 153.352 | 2.4039 projected | 63.792 | 15.676 | 1.160x | Acceptance projected |
| Vicuna-7B | Medusa, target + five P=1 heads | Sphinx quantized | N=96 | 213.591 | — | — | — | — | Static cost only; no N=96 acceptance run |
| Vicuna-7B | Medusa, target + five P=1 heads | Sphinx quantized | N=120 | 260.838 | — | — | — | — | Static cost only; no N=120 acceptance run |
| Vicuna-7B | Medusa, target + five P=1 heads | Sphinx quantized | N=128 | 276.634 | — | — | — | — | Static cost only; no N=128 acceptance run |
| Llama-3.1-8B | Normal decode | BF16 | N=1 | 248.785 | 1.0000 | 248.785 | 4.020 | 1.000x | Matched post-embedding affine scope; final RMSNorm included |
| Llama-3.1-8B + Llama-3.2-1B | Standard speculative decode | BF16 | K=5 | 458.283 | 4.7996 | 95.483 | **10.473** | **2.606x** | Voyager target/draft schedules + FP16 GPU-measured acceptance |
| Llama-3.1-8B | Normal decode | Sphinx quantized | N=1 | 68.930 | 1.0000 | 68.930 | 14.507 | 1.000x | Matched post-embedding affine scope; final RMSNorm included |
| Llama-3.1-8B + Llama-3.2-1B | Standard speculative decode | Sphinx quantized | K=5 | 190.094 | 4.7996 projected | 39.606 | **25.249** | **1.740x** | Repository peak; unquantized FP16 acceptance applied to quantized schedules |
| Vicuna-7B | Legacy current-code Medusa, P=N | Legacy NF4/INT6 mixed precision | N=4 | 137.543 | 1.7400 | 79.048 | 12.651 | 1.538x | Historical 64-lane/2.5-MiB Voyager mapping; not presentation-faithful |
| Vicuna-7B | Legacy current-code Medusa, P=N | Legacy NF4/INT6 mixed precision | N=8 | 139.064 | 1.9100 | 72.808 | 13.735 | 1.670x | Historical mapping |
| Vicuna-7B | Legacy current-code Medusa, P=N | Legacy NF4/INT6 mixed precision | N=16 | 142.098 | 2.0700 | 68.647 | 14.567 | 1.771x | Historical mapping |
| Vicuna-7B | Legacy current-code Medusa, P=N | Legacy NF4/INT6 mixed precision | N=32 | 148.133 | 2.2800 | 64.971 | 15.392 | 1.872x | Historical mapping |
| Vicuna-7B | Legacy current-code Medusa, P=N | Legacy NF4/INT6 mixed precision | N=64 | 159.992 | 2.4000 | 66.663 | 15.001 | 1.824x | Historical mapping |
| Medusa five-head stack only | Head component | Legacy NF4/INT6 | P=1 | 11.686 | — | — | — | — | Component schedule; historical hardware mapping |
| Medusa five-head stack only | Head component | Legacy NF4/INT6 | P=4 | 12.055 | — | — | — | — | Component schedule; historical hardware mapping |
| Medusa five-head stack only | Head component | Legacy NF4/INT6 | P=8 | 12.098 | — | — | — | — | Component schedule; historical hardware mapping |
| Medusa five-head stack only | Head component | Legacy NF4/INT6 | P=16 | 12.198 | — | — | — | — | Component schedule; historical hardware mapping |
| Medusa five-head stack only | Head component | Legacy NF4/INT6 | P=32 | 12.399 | — | — | — | — | Component schedule; historical hardware mapping |
| Medusa five-head stack only | Head component | Legacy NF4/INT6 | P=64 | 12.798 | — | — | — | — | Component schedule; historical hardware mapping |
| Medusa five-head stack only | Head component | Affine uint2 | P=1 | 21.925 | — | — | — | — | Negative mapping result: explicit dequantization makes P=1 slower |
| Medusa five-head stack only | Head component | Affine uint2 | P=64 | 12.743 | — | — | — | — | Component schedule; no acceptance measurement |
| EAGLE-1 drafter only | Draft component | Compiled mixed precision | P=1 | 6.029 | — | — | — | — | Component schedule only; not combined with target acceptance |
| EAGLE-1 drafter only | Draft component | Compiled mixed precision | P=2 | 6.193 | — | — | — | — | Component schedule only |
| EAGLE-1 drafter only | Draft component | Compiled mixed precision | P=3 | 6.204 | — | — | — | — | Component schedule only |
| EAGLE-1 drafter only | Draft component | Compiled mixed precision | P=4 | 6.213 | — | — | — | — | Component schedule only |
| EAGLE-1 drafter only | Draft component | Compiled mixed precision | P=8 | 6.254 | — | — | — | — | Component schedule only |

### Internal-table interpretation

- The highest projected throughput is **25.249 token/s** from quantized
  standard speculation on Llama-3.1-8B + Llama-3.2-1B.
- The best Medusa point is **16.060 token/s at N=32** after quantization, or
  **8.953 token/s at N=64** in BF16.
- The quantized standard-speculation and quantized Medusa throughputs are
  projections because their output-token yield comes from unquantized FP16 GPU
  runs.
- P=1 Medusa is a proposed reorder: select the accepted path first, then run the
  heads at only the selected position. The current decoder evaluates P=N.
- The legacy rows used a different Voyager hardware mapping and must not be
  blended with the presentation-aligned 128-lane, 2-MiB rows.

## Table 2 — repository peak versus ISSCC systems

The Sphinx row is the repository peak from Table 1. Rows from 31.1 reproduce
the paper's reported system-level decoding throughput. Rows from 31.8 convert
its reported average token latency using `token/s = 1,000,000 / us_per_token`.
This is why the 31.8 numbers are marked derived rather than directly reported.

| Source / work | Technology | Evaluated model | Precision / decoding method | Latency (ms/token) | Throughput (token/s) | Throughput / our peak | Evidence and comparability |
|---|---:|---|---|---:|---:|---:|---|
| **Sphinx repository peak** | **TSMC 7nm target** | **Llama-3.1-8B + Llama-3.2-1B** | Sphinx NF4/INT6, BF16 KV; standard speculation K=5 | **39.606** | **25.249** | **1.000x** | Voyager affine schedule + FP16 GPU acceptance; projected, not silicon |
| ISSCC 31.1, this work — peak | 55nm logic + stacked ReRAM | Vicuna-1B + Llama-160M | W4A8 target and W4A8/BVQ draft; APSD | 7.370 | 135.690 | 5.374x | Paper-reported 4-chip system-level throughput; much smaller target |
| ISSCC 31.1, this work — 7B | 55nm logic + stacked ReRAM | Llama-2-7B + Llama-160M | W4A8 target and W4A8/BVQ draft; APSD | 56.117 | 17.820 | 0.706x | Paper-reported; closer target size but different model/draft |
| ISSCC 31.1, this work — 8B | 55nm logic + stacked ReRAM | Llama-3-8B + Llama-3-296M | W4A8 target and W4A8/BVQ draft; APSD | 71.023 | 14.080 | 0.558x | Closest model-family/size point; paper-reported |
| VLSI 2025 [6], as tabulated by 31.1 | 28nm | Llama-2-7B | W INT4; A INT4/INT8 | 183.150 | 5.460 | 0.216x | 31.1 system-level comparison table |
| VLSI 2025 [7], as tabulated by 31.1 | 28nm | OPT-1.3B | W INT8/NUQ1–4; A FP16 | 30.534 | 32.750 | 1.297x | Smaller target; 31.1 system-level comparison table |
| VLSI 2025 [7], as tabulated by 31.1 | 28nm | Llama-2-7B | W INT8/NUQ1–4; A FP16 | 147.929 | 6.760 | 0.268x | Closer target size; 31.1 table |
| ISSCC 2025 [4], as tabulated by 31.1 | 28nm | GPT-2-0.1B | W INT8; A BF16 | 3.488 | 286.690 | 11.355x | Tiny model; peak throughput is not size-comparable |
| ISSCC 2025 [4], as tabulated by 31.1 | 28nm | OPT-1.3B | W INT8; A BF16 | 35.549 | 28.130 | 1.114x | Smaller target; 31.1 table |
| ISSCC 2025 [4], as tabulated by 31.1 | 28nm | Llama-2-7B | W INT8; A BF16 | 177.620 | 5.630 | 0.223x | Closer target size; 31.1 table |
| ISSCC 2025 [5], as tabulated by 31.1 | 28nm | Llama-3B | 1.58-bit weights; INT4/8/16 activations | 13.348 | 74.920 | 2.967x | Smaller, heavily quantized target |
| ISSCC 2024 [3], as tabulated by 31.1 | 28nm | GPT-2-0.7B | INT8 | 14.306 | 69.900 | 2.768x | Smaller target; 31.1 table |
| ISSCC 31.8, this work — peak | 28nm | Gemma-3-1B + 110M draft | FP16/BF16 target; FP8 draft; SD + DBTM + DEPC | 0.105 | 9,487.666 derived | 375.769x | Derived from 105.4us/token; paper chip-summary metric, not the same system accounting as Voyager |
| ISSCC 31.8, this work — 2.7B | 28nm | Phi-2-2.7B + 345M draft | FP16/BF16 target; FP8 draft; SD + DBTM + DEPC | 0.279 | 3,579.098 derived | 141.754x | Derived from 279.4us/token |
| ISSCC 31.8, this work — 7B | 28nm | Llama-2-7B + 774M draft | FP16/BF16 target; FP8 draft; SD + DBTM + DEPC | 0.685 | 1,460.067 derived | 57.828x | Closest model size; derived from 684.9us/token; memory/system accounting differs materially |

### Comparison conclusion

- Against 31.1's closest Llama-3-8B point, the repository peak is **1.79x
  higher** (`25.249 / 14.08`), but ours is projected while 31.1 presents a
  measured-chip/system-level result.
- Against 31.1's Llama-2-7B point, ours is **1.42x higher**.
- 31.1's absolute 135.69-token/s peak uses a 1B target, so comparing it directly
  with an 8B target mostly measures model size rather than architecture.
- 31.8's converted 7B number is **57.83x our peak**, but its headline
  microseconds-per-token metric is not directly reconcilable with our explicit
  64-GB/s full-weight-streaming model. Treat it as a reported paper claim to
  investigate, not an apples-to-apples ranking.

## Sources and caveats

Paper sources:

- `/Users/rli7/Downloads/31.1.pdf`, especially Figure 31.1.6.
- `/Users/rli7/Downloads/31.8.pdf`, especially Figures 31.8.6 and 31.8.7.

Repository sources:

- `voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235830/comparison.json`
- `voyager_out/llama_assisted_sphinx_ctx512_20260814-004300/comparison.json`
- `voyager_out/medusa_p1_bf16_selected_isolated_ctx512_20260813/`
- `run_logs/modal/gpu_suite_limit20/medusa_tree{4,8,16,32,64}.steps.csv`
- `voyager_out/medusa_combined_current.csv`
- `voyager_out/milestone3_2bit_64gbs_current/heads_sweep.csv`
- `voyager_out/eagle_drafter/drafter_sweep.csv`

The current estimates omit or do not reliably price some KV traffic, dynamic
accept/reject control, selected-path gathering, cache compaction, and loop
control. The old Vicuna quantized graph is also not scope-matched to the BF16
full-model graph. The newer Llama comparison fixes the final-RMSNorm scope
mismatch but remains an affine compiler estimate.
