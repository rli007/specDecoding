# Figure 2 / Figure 1 of SpecMQuant, on Sphinx, on the RTL-calibrated Voyager

Written 2026-11-03. Reproduces the shape of SpecMQuant's Figure 2 (accepted
length, verification/decoding ratio, speedup versus tree size) and Figure 1
(quantization-only versus quantization-plus-EAGLE stacked bars) using the
Voyager cost model for Sphinx instead of A100/3090 measurements. Every latency
is a compiler estimate. Acceptance comes from the saved October 13 tables.

This is also experiment E0 of `deliverables/dse_framing_20261027/diagnosis_2026-10-28.md`:
the September 29 matrix was compiled on snapshot `67a0e907` (2026-09-08), which
predates the author's RTL-calibration fixes `da69927` (GEMV priced at its unit
width, scratchpad bus per request) and `34ceff2` (tile fill = 64 cycles, no +2).
Rerunning on upstream `main` is what makes the N=1 -> N=2 verdict trustworthy.

## What changed versus the September 29 scripts

| | September 29 (`research/specmquant_20260929/run_profile.py`) | here |
|---|---|---|
| compiler | hard-coded snapshot path, no `.git` | `--compiler-root <worktree>`; commit + dirty state recorded in every manifest |
| layer flag | `--compile_single_layer` | `--num_hidden_layers N` (upstream rename) |
| MVU width | priced at `vector_unit_width` (128) | NEW upstream field `--matrix_vector_unit_width 128`, passed explicitly (defaults to 64 otherwise) |
| qconfig names | `mxnf4_attn_head_int6`, `mxnf4_int6`, `mxint8` | `mxlut4_int6_e5m3_attn_head_int6`, `mxlut4_int6_e5m3_a_int6`, `mxint8_pot` (same specs, renamed upstream) |
| extra lines | BF16, NF4 | plus optional `w4a16` (NF4 weights, BF16 activations), `int8`, `nvfp4` (new upstream config) |
| perfetto traces | always written (446 MB in git) | off by default (`--perfetto` to enable) |
| HF cache | required for the Llama config | bundled `model_configs/*.json` fallback |

Hardware basis is unchanged: 64x64 array, 128 vector lanes, 128 MVU lanes,
2 MiB scratchpad, 16 x 128 B banks, 64 GB/s, 100 ns, 1 GHz, double-buffered
L2 and accumulators, 512/1152/512 local buffers, context 1024, 2048 cache slots.

## Run it (laptop)

Create a worktree of upstream main next to the project, so the September
snapshot stays untouched and both can be compared:

```bash
cd ~/Desktop/voyager/voyager-compiler && git fetch origin && git log -1 --format='%h %ad %s' --date=short origin/main
```

```bash
git -C ~/Desktop/voyager/voyager-compiler worktree add ~/Desktop/specDecoding/scratch/voyager-compiler-main origin/main
```

Smoke test first (two compiles, ~2-3 minutes). It proves the API port and
prints the N=1 and N=2 NF4 latencies, which is already the headline check:

```bash
cd ~/Desktop/specDecoding && python -B research/fig2_sphinx_calibrated_20261103/campaign.py --compiler-root scratch/voyager-compiler-main --stage smoke
```

Then the paper lines (20 compiles), the drafter pieces (8), the optional
SpecMQuant analogs (30, expect some tiler failures), the bandwidth sweep (30)
and the two-layer cross-check (2). Each stage is resumable; rerun the same
command after a crash and completed jobs are skipped.

```bash
python -B research/fig2_sphinx_calibrated_20261103/campaign.py --compiler-root scratch/voyager-compiler-main --stage core
```

```bash
python -B research/fig2_sphinx_calibrated_20261103/campaign.py --compiler-root scratch/voyager-compiler-main --stage drafter
```

```bash
python -B research/fig2_sphinx_calibrated_20261103/campaign.py --compiler-root scratch/voyager-compiler-main --stage optional
```

```bash
python -B research/fig2_sphinx_calibrated_20261103/campaign.py --compiler-root scratch/voyager-compiler-main --stage bandwidth
```

```bash
python -B research/fig2_sphinx_calibrated_20261103/campaign.py --compiler-root scratch/voyager-compiler-main --stage layers2
```

Analysis (no compiler needed; matplotlib optional for the PNGs):

```bash
python -B research/fig2_sphinx_calibrated_20261103/analyze.py
```

Outputs land beside this file: `fig2_panel_{a,b,c}.csv`, `fig1_bars.csv`,
`bandwidth.csv`, `sept_vs_now.csv` (if the September runs are on disk),
`summary.md`, and `fig2.png` / `fig1.png` / `bandwidth.png`.

Hardware overrides go after `--extra` and reach every profiler, e.g. a 128-wide
array at the same bandwidth:

```bash
python -B research/fig2_sphinx_calibrated_20261103/campaign.py --compiler-root scratch/voyager-compiler-main --stage core --only 'target_nf4_n*' --extra --array 128,128
```

(That overwrites `runs/` names; copy the folder first if you want both.)

## Reading the result

* `summary.md` prints the N=1 and N=2 NF4 latencies first. Kill condition from
  the diagnosis: if N=1 rises toward ~130 ms and N=2 stays near the old N=7
  (~137 ms), the 1.99 verify/decode ratio was a pricing artifact.
* `gemm_dispatch_counts` in each summary says how many GEMMs were priced on the
  array versus the matrix-vector / vector unit. Expect N=1 all off-array and
  N>=2 all on-array for the projections.
* Panel (b) uses `extrapolated_full_model_ms(N) / extrapolated_full_model_ms(1)`.
* Panel (c) and Figure 1 use `methods.json`: EAGLE-3 round = target(N) + depth x
  frontier(K) + carry(4) [+ controller]. Quantized targets use the oracle-replay
  acceptance rows and say so.
* Open any `runs/<name>/N<k>.xlsx` and read the `Calibration` sheet: it lists
  the kernel build keys the RTL can be asked to measure. The question for
  Jeffrey is the filled-in rows for an NF4 linear at N=1 (MVU) and N>=2 (array).

## Decision 2026-11-03: MVU weight feed is priced as the compiler prices it

The HLS generator declares one 256-bit weight channel for the MVU and needs two
beats per 128-lane NF4 pack (`~/Desktop/voyager/src/Accelerator.h:66`,
`Utils.h:30`), which reads as 64 weights/cycle, the same as the array's row
rate. The compiler instead lets the MVU consume at the DRAM rate (the N=1 smoke
probe sustains 57 B/cycle with DRAM 97% busy). No CLI field exposes this, and
the chip's sustained beats per cycle on that channel is unconfirmed. The runs
below keep the compiler's pricing. Every N=1-relative quantity (panel (b)'s NF4
line, the Figure 1 solid/hatched split, relative speedups) inherits that
assumption; totals versus BF16 sequential do not, because every EAGLE round
term runs on the RTL-verified array path. For the DSE the feed rate becomes an
explicit axis rather than a patch here.

## Caveats that travel with every number

Seeded random weights; one decoder layer extrapolated x32 (the `layers2` stage
checks the last-layer effect); dense attention over the allocated 2048-slot
cache; no KIVI; no prefill, sampling, tree construction, commit/gather or host
overhead; the EAGLE drafter excludes embedding gather and per-step cache
rebuild; quantized-target acceptance is oracle replay, not live verification.
