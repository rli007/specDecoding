# Compiler campaign 2026-08-31

Purpose: close the highest-impact compiler uncertainties before expanding the
standard-SD and EAGLE-3 design sweeps.

All runs use the presentation-aligned Sphinx mapping unless a stage explicitly
says otherwise:

- 64x64 Matrix Unit
- 128-wide MVU
- 1.0 GHz
- 2 MiB general scratchpad
- 24/54/64 KiB matrix input/weight/accumulation buffers mapped to
  512/1152/512 elements
- double-buffered L2 and accumulation buffer
- assumed 64 GB/s DRAM, 100 ns latency, 16 banks, 128-byte bank width

## Ordered stages

1. `01_smalln_layout/`: quantized Llama-3.1-8B N={1,2,4,6}, one layer,
   comparing layout policies and GEMV weight layouts.
2. `02_kv_context/`: context-length scaling for SD N={1,6}, followed by
   EAGLE-3 N=60 at selected contexts.
3. `03_layer_scaling/`: direct L={1,2,4,8} probes to test affine full-model
   extrapolation at the important widths.
4. `04_eagle3_real_weights/`: replace random shape-only tensors with the
   official EAGLE-3 checkpoint and rerun carry/frontier components.
5. `05_eagle3_design_grid/`: selected target/frontier design grid after the
   preceding validity checks.
6. `06_dynamic_paths/`: KIVI KV representation and dynamic controller/cache
   microbenchmarks.

Each leaf run must contain its generated CSV/report artifacts and a `run.log`.
Stage summaries are added without overwriting failed or superseded attempts.

## Host-memory policy

The local Mac has 24 GB of memory. After the first two baseline jobs, the
campaign switched to a conservative execution policy:

- one compiler process at a time;
- one `(N, context, layer-count, precision)` point per subprocess;
- process exit between points so model/compiler memory is returned;
- cooldown between heavy points;
- no local full-32-layer compile unless smaller scaling probes establish a
  safe memory envelope.

The interrupted `01_smalln_layout/pytorch_kc` multi-point attempt completed and
preserved N=1 before it was stopped. N={2,4,6} are stored in separate
subdirectories.

## Status

- Stage 1: complete — exposed layout flags do not change the N=1→N>1 penalty
- Stage 2: running
- Stages 3-6: pending

