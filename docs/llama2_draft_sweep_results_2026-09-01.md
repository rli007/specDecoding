# Llama-2-7B speculative-decoding draft sweep

## Result

`amd/AMD-Llama-135m` with constant `k=8` is the first configuration to carry forward. `JackFram/llama-160m` at `k=8` is effectively tied and is the best confirmation candidate. The 68M model is much cheaper per draft call, but its acceptance loss outweighs that advantage.

| rank | draft | k | output tok/step | accepted/step | full-width steps | projected Sphinx speedup | projected BF16 speedup |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | AMD-135M | 8 | 5.049 | 4.049 | 99.11% | 2.534x | 4.285x |
| 2 | JackFram-160M | 8 | 5.089 | 4.089 | 98.51% | 2.521x | 4.196x |
| 3 | JackFram-68M | 8 | 4.238 | 3.238 | 98.84% | 2.354x | 3.955x |
| 4 | AMD-135M | 5 | 4.093 | 3.093 | 99.20% | 2.178x | 3.682x |
| 5 | JackFram-160M | 5 | 4.031 | 3.031 | 99.13% | 2.123x | 3.556x |
| 6 | JackFram-68M | 5 | 3.629 | 2.629 | 99.08% | 2.063x | 3.473x |
| 7 | AMD-135M | 3 | 3.159 | 2.159 | 99.51% | 1.749x | 2.960x |
| 8 | JackFram-160M | 3 | 3.164 | 2.164 | 99.63% | 1.742x | 2.929x |
| 9 | JackFram-68M | 3 | 2.951 | 1.951 | 99.48% | 1.702x | 2.873x |

## Scope and interpretation

The acceptance sweep used the first five official MT-Bench questions (writing IDs 81–85), both turns, 512 generated tokens per turn, greedy decoding, and an NVIDIA A10G. Each configuration therefore covers 10 turns and 5,120 output tokens. The A10G wall times are retained in the JSON but are not ranked because the stripped reference runner rebuilds KV caches every step.

The speedups are deployment projections: measured FP16 acceptance is combined with warm incremental draft decode and batched target-verification schedules at context 512. Full 32-layer target and 12-layer draft costs are affine extrapolations from separately compiled one- and two-layer graphs. Target widths N=1,4,6,9 were compiled on Voyager 4c6579f; rare shortened final steps use linear interpolation. The target proxy is Vicuna-7B v1.3, whose scheduled decoder tensor shapes match the Llama-2-7B target.

The standard speculative-decoding accounting invariants passed for every run. Raw FP16 continuations were identical across every configuration on 7/10 turns; the differing turns were 81/1, 83/1, 83/2. This is floating-point width sensitivity in batched verification, not a token-accounting failure: changing matrix width can change an FP16 argmax near a tie. The algorithm is lossless in exact arithmetic but these runs are not bitwise invariant across verification widths.

## Caveats

- Five writing questions are a directional screen, not a final workload estimate. Confirm AMD-135M and JackFram-160M `k=8` on at least 20 questions, ideally all 80.
- Quantized speedups are projections using FP16 acceptance. Rerun acceptance with the deployed quantization before treating them as measured throughput.
- Voyager values are compiler schedule estimates, not RTL or silicon measurements; KV traffic is currently not classified separately in these graphs.
- The plain Llama-2-7B base model follows prompts poorly in this harness and often generates repetitive tails. That affects workload representativeness, though all pairs see the same prompts and token cap.

## Reproduction artifacts

- Machine-readable summary: `voyager_out/llama2_draft_sweep_ctx512_20260901/comparison.json`
- Modal acceptance logs: `run_logs/modal/gpu_suite_limit5_llama2_*`
- Voyager cost probes: `voyager_out/llama2_draft_sweep_ctx512_20260901`
- Sweep pair definitions: `scripts/run_on_modal.py`
- This summarizer: `tools/summarize_llama2_draft_sweep.py`
