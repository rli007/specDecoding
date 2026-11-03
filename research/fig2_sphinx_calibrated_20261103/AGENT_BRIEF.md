# Brief for the agent running this campaign

**Goal in one sentence.** Reproduce SpecMQuant's Figure 2 (accepted length,
verification/decoding time ratio, and speedup versus tree size) and Figure 1
(quantization-only versus quantization-plus-speculation bars) for the Sphinx
edge accelerator, using the Voyager compiler's cost model instead of GPU
measurements, on the compiler revision that carries the author's RTL
calibration fixes.

**Why it matters.** The project's central claim is that on a weight-stationary
systolic accelerator, quantization and speculative decoding do not compose:
NF4 cuts one-row decode about 3.4x (it runs on the byte-priced matrix-vector
unit) but cuts multi-row verification only about 1.8x (any N>=2 goes to the
64x64 array, whose tile fill is priced in decoded rows per cycle, not bytes).
That gives a verify/decode ratio near 2.0 for NF4 versus 1.1 for BF16, a step
at N=2 rather than the smooth GPU roll-off. All of that evidence came from a
compiler snapshot (67a0e907, 2026-09-08) that predates two cost-model fixes
by the compiler author (da69927, 34ceff2: GEMV priced at its unit width,
64-cycle tile fill). This campaign reruns the same matrix on upstream main.
If N=1 rises toward ~130 ms while N=2 stays near ~137 ms, the step was a
pricing artifact and the paper's claim changes.

**What is here.** `profile_target.py` compiles one N-row target (or 1B draft)
step; `profile_eagle3_drafter.py` compiles one EAGLE-3 drafter call;
`campaign.py` runs the job matrix as resumable subprocesses; `analyze.py`
joins the compiled costs to the saved acceptance tables (`acceptance.csv`,
rules in `methods.json`) and writes the panels, Figure 1 bars, and
`summary.md`. `README.md` has the exact commands and the caveats.
`test_analyze.py` is a synthetic self-test and passes.

**Run order.** Create a worktree of upstream main (README), then
`--stage smoke` (2 compiles), `core` (20), `drafter` (8), then `analyze.py`.
`optional`, `bandwidth`, `layers2` afterwards. Every job logs to
`runs/<name>/log.txt`; a failed job does not stop the campaign.

**Known risks and how to fix them.**
1. The profilers were ported against the upstream source by reading it, not
   by running it. The smoke stage is the real API test. Likely breakpoints:
   `hw.parse_compiler_args` (captures `test_codegen`'s parser), the
   `TreeWrapper` cache copy (buffer names `key_cache_{i}` /
   `key_cache_{i}_residual`), and `common.build_quantizer(qconfig, False, False)`.
   Fix in place; keep the hardware argv in `hw.hardware_argv` unchanged.
2. Model config comes from the local HF cache; if absent, the bundled
   `model_configs/*.json` are used. Do not download weights; weights are
   random by design.
3. `int8`, `w4a16`, `nvfp4` are optional lines and may fail in the tiler
   (MXINT8 crashed the old snapshot). Record the failure, do not patch the
   compiler to force them through.
4. Cache slots must come out as 2048 (the script asserts this). If upstream
   changed `max_cache_len`, match it via `llama.DECODE_MAX_GEN` as the script
   already does, and note it in the manifest.
5. Keep every number a cost-model estimate in prose. Nothing here is silicon
   or GPU timing. Quantized-target acceptance is oracle replay and is flagged.

**Done means.** `summary.md` exists with the N=1/N=2 headline for BF16 and
NF4, panel (b) across N, panel (c) and Figure 1 for the configurations in
`methods.json`, and `sept_vs_now.csv` comparing to
`research/specmquant_20260929/runs` where the same (precision, N) exists.
Commit `runs/*/summary.json`, `runs/*/manifest.json`, `runs/*/log.txt`,
`campaign.json` and the CSV/MD outputs; the folder `.gitignore` drops the
workbooks and traces.
