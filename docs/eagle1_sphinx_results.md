# Official EAGLE/Medusa follow-up results

This document is the canonical record for follow-up steps 1–3 completed on
2026-08-16. It supersedes the earlier local EAGLE-1 acceptance result.

## Result

| Method | Target / drafter | Verify N | Output tokens/step | BF16 tok/s | BF16 speedup | Sphinx-quantized tok/s | Quantized speedup |
|---|---|---:|---:|---:|---:|---:|---:|
| Official EAGLE-1 | Vicuna-7B-v1.3 / EAGLE-Vicuna-7B-v1.3 | 26 | 3.6092 | **11.97** | **2.63x** | **21.13** | **1.56x** |
| Official Medusa-2 | jointly trained Vicuna-7B-v1.5 + 5 heads | 64 | 2.8887 | **10.76** | **2.36x** | **18.84** | **1.39x** |
| Official EAGLE-3 | Llama-3.1-8B-Instruct / EAGLE3-Llama-3.1-8B | 60 | 5.1289 | **15.02** | **3.74x** | **28.21** | **1.94x** |

EAGLE-3 is the current projected throughput leader in both precision modes.
Medusa-2 improves acceptance relative to the earlier Medusa-1 run, but remains
below the roughly 3.5–3.6 tokens/step level that would make its N=64 tree
competitive with the best standard-SD and EAGLE projections.

## Step costs

| Method | Precision | Normal baseline | Target verification | Draft / heads | Amortized carry | Total step |
|---|---|---:|---:|---:|---:|---:|
| EAGLE-1 | BF16 | 219.623 ms | 229.232 ms | 60.332 ms | 11.855 ms | 301.419 ms |
| EAGLE-1 | Sphinx quantized | 74.003 ms | 133.628 ms | 31.117 ms | 6.093 ms | 170.838 ms |
| Medusa-2 | BF16 | 219.623 ms | 244.709 ms | 23.788 ms | — | 268.497 ms |
| Medusa-2 | Sphinx quantized | 74.003 ms | 147.071 ms | 6.281 ms | — | 153.352 ms |
| EAGLE-3 | BF16 | 248.785 ms | 266.093 ms | 61.699 ms | 13.635 ms | 341.427 ms |
| EAGLE-3 | Sphinx quantized | 68.930 ms | 144.488 ms | 31.492 ms | 5.839 ms | 181.819 ms |

## EAGLE-1 differential result

The official pre-EAGLE-2 implementation produced 3.609177 output tokens/step
on the common 20-question, 512-token workload. It produced 3.619495 on the
separate 1024-token differential run. The previous local implementation produced
3.119253, and only 4/40 turns (0/20 complete questions) matched the official
output exactly. The local acceptance result is therefore invalid for the
leaderboard and has been replaced by the official trace.

The official implementations were pinned for reproducibility:

- EAGLE-1: commit `996026ef8645b1205f51109c654c5d4a4b7922ab`
- EAGLE-3: commit `cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b`
- Medusa-2: commit `e2a5d20c048a9b0a4092e6933c34313687422518`

## Output agreement

The official speculative outputs were compared with sequential greedy output
from the same target checkpoint:

| Check | Exact turns | Exact questions |
|---|---:|---:|
| EAGLE-1 | 33/40 | 15/20 |
| Medusa-2 | 24/40 | 9/20 |
| EAGLE-3 | 27/40 | 12/20 |

These runs must not yet be described as bitwise lossless. The next validation
task is to locate the first divergent token and distinguish expected FP16
batched/tree numerical differences from an algorithm or cache error.

## Important caveats

- Throughput is derived from Voyager scheduled cycles, not Sphinx RTL or
  silicon wall-clock measurements.
- The target models use one-/two-layer affine extrapolation to the full layer
  count. Medusa-2 reuses a schedule with the same Vicuna architecture and head
  shapes; EAGLE-3 costs use architecture-matched shapes.
- Costs are evaluated at a fixed modeled KV/context length of 512 rather than
  being recompiled or weighted at every observed context length.
- Candidate construction, top-k, posterior evaluation, accepted-path KV
  compaction, and controller overhead are not priced.
- Voyager reports zero DRAM KV bytes for several quantized and EAGLE-3 graphs,
  so KV traffic is missing or misclassified.
- Quantized rows apply FP16-measured acceptance to fake-quantized/compiler cost
  graphs. They do not measure actual quantized text quality or acceptance.
- EAGLE-3 drafter compilation uses random tensors with the official checkpoint
  dimensions. This preserves tensor shapes for scheduling, though calibration
  values can change fake-quantization scales.

## Reproducible artifacts

- Combined report: `voyager_out/followups_steps1_3_ctx512_20260816/summary.md`
- Machine-readable results: `voyager_out/followups_steps1_3_ctx512_20260816/comparison.json`
- Per-component costs: `voyager_out/followups_steps1_3_ctx512_20260816/component_breakdown.csv`
- Official GPU runner: `scripts/run_followups_on_modal.py`
- Report assembler: `tools/summarize_followup_experiments.py`

## Next work

1. Debug the first output divergence for all three official implementations.
2. Run quality evaluation and actual quantized inference before using the
   quantized rows as quality-preserving speedups.
3. Fix the quantized `N=1 -> N>1` mapping penalty, account for KV/controller
   costs, and rerun the leaders with context-length weighting.
4. Validate the final schedules op-by-op in RTL and then on Sphinx silicon.
