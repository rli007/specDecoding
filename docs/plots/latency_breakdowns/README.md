# LaTeX latency-breakdown plots

Each `.tex` file is a standalone PGFPlots document:

- `standard_sd_latency_breakdown.tex`: target verification and sequential draft cost across `k=5,8,10,12,18,32`.
- `medusa_latency_breakdown.tex`: target verification and five-head cost across `N=1,4,8,16,32,64,96,120,128`.
- `eagle1_latency_breakdown.tex`: official EAGLE-1 `N=26` versus normal decode.
- `eagle3_latency_breakdown.tex`: official EAGLE-3 `N=60` versus normal decode.
- `accepted_tokens_interpretation.tex`: acceptance, throughput, and break-even context.
- `medusa1_accepted_tokens_vs_n.tex`: measured Medusa-1 acceptance across `N=4,8,16,32,64`.
- `overall_acceptance_runtime_comparison.tex`: five-method acceptance, step runtime, and effective decoded-token runtime.

Regenerate with:

```bash
python tools/generate_latency_breakdown_plots.py
```

Compile, when a TeX installation with PGFPlots is available, with:

```bash
latexmk -pdf docs/plots/latency_breakdowns/medusa_latency_breakdown.tex
```

## Scope

- Latencies are Voyager scheduled-cycle projections at modeled context/KV length 512, not measured Sphinx runtime.
- Bars are latency per generation step. Divide by output tokens/step to obtain latency per decoded token.
- Target costs use the existing one-/two-layer affine extrapolation.
- Standard-SD acceptance sweep covers five MT-Bench questions; the official EAGLE/Medusa comparison covers 20.
- Quantized bars reuse FP16 acceptance and do not establish quantized output quality.
- The overall comparison holds Medusa-1 and Medusa-2 at `N=64`; Medusa-1's quantized throughput is slightly higher at `N=32`.
- Candidate selection, posterior checking, accepted-path KV compaction, and controller costs are excluded.
