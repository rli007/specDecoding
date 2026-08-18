# Official follow-up results: steps 1–3

| Method | Precision | tok/step | Step ms | tok/s | Speedup |
|---|---:|---:|---:|---:|---:|
| official_eagle1 | bf16 | 3.609 | 301.419 | 11.97 | 2.63× |
| official_medusa2 | bf16 | 2.889 | 268.497 | 10.76 | 2.36× |
| official_eagle3 | bf16 | 5.129 | 341.427 | 15.02 | 3.74× |
| official_eagle1 | sphinx_quantized | 3.609 | 170.838 | 21.13 | 1.56× |
| official_medusa2 | sphinx_quantized | 2.889 | 153.352 | 18.84 | 1.39× |
| official_eagle3 | sphinx_quantized | 5.129 | 181.819 | 28.21 | 1.94× |

## Output agreement

| Check | Exact turns | Exact questions |
|---|---:|---:|
| eagle1_official_vs_own_baseline_512 | 33/40 | 15/20 |
| medusa2_vs_own_baseline | 24/40 | 9/20 |
| eagle3_vs_own_baseline | 27/40 | 12/20 |
| eagle1_official_vs_local_implementation_1024 | 4/40 | 0/20 |

## Caveats

- Throughput is Voyager scheduled-cycle projection, not Sphinx RTL or silicon wall-clock measurement.
- Target costs use one-/two-layer affine extrapolation to 32 layers.
- All schedules use a fixed modeled KV/context length of 512; costs are not recompiled or weighted at each observed generation context.
- EAGLE-3 drafter weights are random with exact checkpoint tensor shapes; cycles depend on shapes, but calibration values can perturb quantization scales.
- Candidate selection, top-k, posterior checks, accepted-path KV compaction, and controller overhead are excluded.
- Voyager reports zero DRAM KV bytes for the EAGLE-3 and quantized target graphs, so KV traffic is missing or misclassified.
- Quantized throughput applies FP16 GPU acceptance; actual quantized acceptance and output quality were not measured.
- FP16 tree verification was not text-identical to sequential greedy decoding on every turn; exact-match counts are reported and require first-divergence debugging before lossless claims.
