Fresh Voyager operation profiles, September 29, 2026.

These are compiler schedule estimates for architecture-matched Llama-3.1-8B-Instruct and the complete one-layer EAGLE-3 adapter. They are **not GPU measurements, silicon measurements, trained-model acceptance results, or measured end-to-end SD speedups**. Standard SD uses a Llama-3.2-1B drafter.

The same compiler and hardware configuration are used throughout: commit `67a0e907f02c8af29ec4061187e786fb89b97d23`, 64×64 matrix array, 128 vector lanes, 1 GHz, 2 MiB scratchpad, 64 GB/s assumed DRAM, 16 banks × 128-byte bank width, double buffering, and 512/1152/512 local buffer elements. See each `runs/*/summary.json` for the complete configuration. DRAM/bank parameters and buffer mapping are modeling assumptions. BF16 is Voyager’s reference schedule; NF4/INT6 is its Sphinx quantized path. Neither is GPU SmoothQuant W8A8.

Weights are seeded random. Target linears use NF4 weights/activations and INT6 attention/head inputs; the EAGLE draft uses NF4 weights and INT6 activations. Norms/softmax and persistent KV storage are BF16. There is no KIVI. The prefix has 1,024 tokens and the static cache has 2,048 slots; dense attention processes the allocated extent even where masked. EAGLE carry concatenates three 4,096-wide target feature streams and uses a 32,000-token draft head; the target head has 128,256 outputs.

Each ordinary Llama probe compiles one decoder layer plus the embedding/head. Full-model estimates multiply only the decoder-block span by the layer count (32 target, 16 draft). The complete EAGLE adapter is compiled directly. `analyze.py` verifies that kernel spans partition elapsed time exactly, expands folded loop event counts for resource accounting, and checks component sums against the extrapolated result. A separate two-layer run checks target extrapolation.

![Phase costs](phase_breakdown.png)

| Precision | Modeled work | Neural time/round (ms) | Break-even output tokens/round |
|---|---|---:|---:|
| bf16 | AR | 260.99 | 1.000 |
| bf16 | Standard SD, k=6 | 546.14 | 2.093 |
| bf16 | EAGLE-3, N=60 | 360.97 | 1.383 |
| nf4 | AR | 77.43 | 1.000 |
| nf4 | Standard SD, k=6 | 231.20 | 2.986 |
| nf4 | EAGLE-3, N=60 | 193.92 | 2.505 |

A standard-SD row prices six warm one-token draft forwards plus seven target verification positions. Draft cache catch-up after rejection/bonus tokens is excluded and must be added in a complete decoder. An EAGLE row prices one four-position accepted-feature carry, five ten-wide frontier forwards and 60 target verification positions. The carry width is a defined profiling scenario, not a measured acceptance length. A binary dense tree mask is a cost surrogate for the target’s actual dynamic tree; the equal-size chain control checks this estimator assumption.

Divide total round time by **measured committed output tokens**, including a correction/bonus token where applicable, before comparing throughput. The break-even column gives a lower bound on the required mean committed tokens because control/state costs are excluded. No acceptance trace from another precision/model is reused.

All rows exclude initial prefill, target feature export, top-k/sampling, posterior checks, tree construction, accepted-path KV compaction and host/controller overhead. The EAGLE draft head log-softmax is included. End-to-end measurements must add the excluded work.

![Target operator breakdown](operator_breakdown.png)

| Target precision / positions | Total ms | FFN ms | Attention projection ms | Attention products + softmax ms | Head ms |
|---|---:|---:|---:|---:|---:|
| bf16 / 1 | 260.99 | 181.67 | 44.02 | 17.85 | 16.84 |
| bf16 / 7 | 257.10 | 181.93 | 43.81 | 13.54 | 16.85 |
| bf16 / 60 | 283.80 | 188.61 | 45.82 | 26.46 | 17.07 |
| nf4 / 1 | 77.43 | 48.42 | 12.15 | 9.02 | 4.40 |
| nf4 / 7 | 137.24 | 91.80 | 22.09 | 10.82 | 8.48 |
| nf4 / 60 | 154.39 | 91.97 | 22.35 | 22.83 | 8.48 |

| 60-position target | Elapsed ms | Compute-unit busy ms | DRAM busy ms | Overlapping busy ms |
|---|---:|---:|---:|---:|
| bf16 | 283.80 | 146.06 | 276.40 | 138.67 |
| nf4 | 154.39 | 147.38 | 90.87 | 83.86 |

Busy times overlap and must not be added as latency. Compute-unit occupancy includes the compiler’s utilization and local data-movement cost; it is not a count of ideal arithmetic cycles alone. NF4 reduces DRAM service substantially while the modeled matrix-side service remains similar, explaining the limited verification gain.


Remaining time is quantization, layout/cache operations, normalization, rotary and other elementwise work. Fused tails are charged to their projection, so this is a kernel attribution, not an artificial separation of operations already fused in hardware.

| NF4 modeled round | FFN share | Head share |
|---|---:|---:|
| AR | 62.5% | 5.7% |
| Standard SD, k=6 | 58.4% | 9.4% |
| EAGLE-3, N=60 | 56.3% | 10.5% |

For the NF4 EAGLE-3 scenario, target verification is 154.39 ms and draft/carry work is 39.53 ms: about 79.6% versus 20.4%. All vocabulary projections and draft log-softmax together occupy 10.5% of the modeled round. Even making that entire head work free could improve this fixed schedule by at most about 1.12x. Halving the target FFN spans alone would give about 1.31x under a fixed-schedule, unchanged-acceptance what-if. These are optimization budgets, not achieved speedups.

Quantization accelerates AR by 260.99/77.43 = 3.37x, while the 60-position target verification improves by only 283.80/154.39 = 1.84x. Its verification/AR ratio therefore rises from 1.087 to 1.994. This explains a loss of relative SD gain in this Sphinx cost model even when the drafter is also quantized. It does not establish the A100 W8A8 mechanism; the formats and hardware differ.


The NF4 gate projection illustrates the tile effect: at N=7 it has about 10.6% modeled matrix utilization; at N=60 it has about 90.9%. Its compute service time is approximately 0.946 ms per layer at both shapes. Consequently, changing proposal count within a tile has a very different cost from the ideal smoothly increasing FLOP model. This is compiler cost-model evidence, not an RTL validation.

| NF4 control | Full target ms | Change vs matched reference |
|---|---:|---:|
| target_nf4_n24 | 142.663 | -7.59% |
| target_nf4_n60_chain | 154.387 | +0.00% |
| target_nf4_n60_bw256 | 136.579 | -11.53% |
| target_nf4_n60_vu256 | 163.246 | +5.74% |
| target_nf4_n7_array8x64 | 164.435 | +19.82% |
| target_nf4_n7_layers2 | 137.239 | +0.00% |

The 8×64 experiment has one eighth the matrix PEs; it is a geometry/cost-model diagnostic, not an equal-area architecture comparison. Hardware changes trigger retile/recompile. Reducing nominal array dimensions is not guaranteed to reduce elapsed time. The bandwidth and vector-width controls hold all other explicit hardware fields fixed.

The wider-vector control is unexpectedly slower: 163.25 ms versus 154.39 ms (+5.7%). FFN and attention-projection costs stay unchanged; quantization/layout/cache and other vector work increase. This non-monotonic result calls for auditing padding, vector tiling and the utilization model before drawing an architectural conclusion. It is not evidence that a physically wider vector unit is intrinsically slower.

The campaign completed 18 successful compiler profiles (including the separate geometry probe) and one failed MXINT8 diagnostic. MXINT8 fails with `ValueError: dtype is not a valid dtype: None` in tiling dtype handling. This is a compiler limitation, not a W8A8 timing result. Inspect `campaign.json` and individual logs; no successful NF4 result should be relabeled W8A8.

The [research analysis and experiment plan](research_notes.md) explains the paper, derives the FP16/W8A8 invariance condition and evaluates research directions against related work. Raw operation records, per-kernel tables, Perfetto traces and compiler workbooks are in `runs/`; `components.csv`, `analysis.json` and `rounds.json` are the compact outputs. All new artifacts are isolated in this directory; the original research/compiler checkouts are read-only inputs.

Reproduce with:

```sh
/opt/anaconda3/bin/python -B research/specmquant_20260929/run_campaign.py
/opt/anaconda3/bin/python -B research/specmquant_20260929/make_report.py
```

The extra array-geometry probe was run with `run_profile.py --kind target --tokens 7 --precision nf4 --array 8,64 --output research/specmquant_20260929/runs/target_nf4_n7_array8x64`. Existing successful outputs are reused by the campaign; use a new output root for a changed implementation or environment.
