# Standard SD and EAGLE3 recompile on Voyager 4c6579f

## Reproducibility

- New compiler: `voyager-compiler 0.2.0`, commit `4c6579f57b460d8e0a957482861ce87aaf2ab861`, branch `main`, clean checkout.
- Imported compiler module: `/Users/rli7/Desktop/voyager/voyager-compiler/src/voyager_compiler/__init__.py`, resolved to the same commit.
- Old compiler: `voyager-compiler 0.2.0`, commit `2fc1428b0348da5397243cc458338642b5c49501`. This is inferred from the compiler checkout reflog covering the old artifacts' August 16 generation time because those legacy CSVs did not record provenance.
- Runtime: Python 3.13.9, PyTorch 2.12.1, Transformers 5.13.0, TorchAO 0.17.0, NumPy 2.3.5.
- Workload: context length 512, 1 GHz frequency, 64 GB DRAM, 64 GB/s bandwidth, 100-cycle DRAM latency, 64x64 PE array, mixed-precision quantized path, quantized attention mask, and Voyager's default runtime tolerance.
- Every new CSV embeds the full compiler commit and dirty flag. Every run directory has a `run_config.json` manifest with arguments, environment, repository states, package versions, timestamps, completion status, and output identity.

## End-to-end projection

| Method | Old step (ms) | New step (ms) | Step change | Old tok/s | New tok/s | Throughput change | Old speedup | New speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Standard SD | 190.094353 | 190.174149 | +0.0420% | 25.248646 | 25.238052 | -0.0420% | 1.740386x | 1.756474x |
| EAGLE3 | 181.818917 | 180.761845 | -0.5814% | 28.208744 | 28.373705 | +0.5848% | 1.944425x | 1.974704x |

EAGLE3 remains the stronger result: it is 12.43% faster than Standard SD in projected tokens/s on the new compiler and is now just under 2x the single-token target baseline.

## Component changes

| Component | Old (ms) | New (ms) | Change |
|---|---:|---:|---:|
| Shared target N=1, projected 32 layers | 68.929874 | 69.596274 | +0.9668% |
| Standard SD weighted target | 127.795640 | 128.595945 | +0.6262% |
| Standard SD draft call, projected 16 layers | 12.540860 | 12.395820 | -1.1565% |
| Standard SD weighted draft | 62.298713 | 61.578204 | -1.1565% |
| EAGLE3 target N=60, projected 32 layers | 144.488374 | 143.388203 | -0.7614% |
| EAGLE3 frontier, five P=10 calls | 31.491865 | 31.527015 | +0.1116% |
| EAGLE3 weighted carry | 5.838678 | 5.846627 | +0.1362% |

Standard SD is effectively unchanged end to end: its target became slower while its draft became faster, and the effects nearly cancel. Its reported speedup rises only because the new N=1 baseline is 0.97% slower; actual throughput falls by 0.04%.

EAGLE3 sees a small real improvement: the N=60 target is 0.76% faster, overcoming tiny frontier and carry regressions. The composite result improves by 0.58% in throughput. Most individual deltas are within or very near Voyager's default approximately 1% mapping tolerance, so they should not be treated as a decisive compiler-performance shift without fixed-schedule or repeated-tolerance checks.

## Projection inputs

- Standard SD acceptance: 4,267 steps, 20,480 appended tokens, 4.799625 tokens/step, and 4.967659 draft calls/step. Target verification histogram: `{1: 8, 2: 14, 3: 7, 4: 6, 5: 9, 6: 4223}`.
- EAGLE3 acceptance: 2,382 steps, 12,217 appended tokens, 5.128883 tokens/step. Carry histogram: `{1: 131, 2: 175, 3: 270, 4: 293, 5: 242, 6: 227, 7: 1004}`. The projection uses five P=10 frontier calls and one N=60 target verification per step.
- Full target and Standard SD drafter costs remain affine projections from measured one-layer and two-layer compiles: `L1 + (layers - 1) * (L2 - L1)`.
- Standard SD reuses the prior measured acceptance distribution; EAGLE3 reuses the prior measured acceptance and carry distributions. No new model-quality or acceptance evaluation was run.

## Important caveats

1. These reruns deliberately use the existing custom model wrappers for an apples-to-apples compiler comparison. They do **not** yet use Voyager's new native Hugging Face cache export.
2. Every selected cached-attention CSV still reports `dram_kv_bytes=0`. Therefore these numbers do not validate KV-cache traffic, and the proposed invariant to fail cached-attention runs when KV remains zero is still needed.
3. EAGLE3 drafter compiles preserve the exact shapes but use randomly initialized drafter weights; this is suitable for static scheduling/traffic estimates, not numerical validation.
4. The quantized end-to-end projections reuse FP16 acceptance traces.
5. A combined target L2 sweep completed N=2,3,4 and was then killed with exit 137 while building N=5 because of retained per-process graph memory. N=5 succeeded in a fresh process. The interrupted manifest is explicitly marked `failed_or_interrupted`, and the successful retry has its own complete manifest.

## Run artifacts

- `target_quant_L1/` and `target_quant_L2/`: shared N=1, N=6, and N=60 target measurements.
- `target_quant_standard_extra_L1/`: Standard SD target N=2 through N=5, L1.
- `target_quant_standard_extra_L2/`: completed Standard SD target N=2 through N=4 rows from the interrupted combined L2 process.
- `target_quant_standard_N5_L2_retry/`: successful isolated Standard SD target N=5 L2 retry.
- `standard_draft_quant_L1/` and `standard_draft_quant_L2/`: Standard SD drafter measurements.
- `eagle3_drafter_quant/`: EAGLE3 carry P=1 through P=7 and frontier P=10.
- `comparison.csv`: machine-readable old/new comparison.
