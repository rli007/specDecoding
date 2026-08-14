# Voyager Medusa head and combined-cost results — 2026-08-12

## Result in one sentence

Including all five Medusa heads changes the compiler-based greedy speedup
estimate from the old target-only ~2.1x headline to a **1.87x peak at N=32**
for the current decoder, or **1.88x** if the heads are evaluated only at the
selected position. These are modeled/extrapolated results, not silicon timing.

## Provenance and repair made during this run

- Voyager checkout before update: `900be4fc...`.
- Voyager checkout used for every result below:
  `2fc1428b0348da5397243cc458338642b5c49501` (2026-08-12,
  `feat: double-buffer the reduction scratch`).
- An upstream change renamed `cache_size` to `scratchpad_size` and made the
  configured 2.5 MiB the total physical L2, with double buffering dividing it
  into slots. `tools/voyager_common.py` was updated to match. Without that
  repair, current Voyager fails before search because `scratchpad_size` is
  `None`.
- Hardware configuration: 64x64 matrix array, 64 vector lanes, 1 GHz,
  64 GB/s assumed DRAM bandwidth, 100 ns DRAM access latency, 2.5 MiB total L2,
  double-buffered L2, NF4+FP8-scale weights and INT6+FP8-scale head inputs.

## What was compiled

The head graph is the actual `MedusaHeadStack`: five parallel heads, each with
one `4096 -> 4096` residual linear and one `4096 -> 32000` vocabulary linear.
The module definition is in
[`medusa_speculative_decoder.py`](../decoders/medusa_speculative_decoder.py),
and the export/quantize/transform/compile/report flow is in
[`voyager_milestone3_medusa_heads.py`](../tools/voyager_milestone3_medusa_heads.py).

The current decoder evaluates those heads over all target tree hidden states,
then retains only the chosen path position. The relevant data flow is:

1. target tree forward produces `tree_logits` and `hidden_states`;
2. `medusa_heads(hidden_states)` evaluates P=N positions;
3. posterior selection chooses a path;
4. only the Medusa logits at its last accepted position are carried forward.

Thus P=N models the current code; P=1 models a semantics-preserving reordering
that runs the heads after selection.

## Compiled head results

| P positions | cycles | ms | weight traffic | activation traffic |
|---:|---:|---:|---:|---:|
| 1 | 11,685,804 | 11.686 | 381.2 MB | 1.1 MB |
| 4 | 12,054,710 | 12.055 | 381.2 MB | 4.6 MB |
| 8 | 12,097,796 | 12.098 | 381.2 MB | 9.1 MB |
| 16 | 12,197,948 | 12.198 | 381.2 MB | 18.3 MB |
| 32 | 12,399,220 | 12.399 | 381.2 MB | 36.5 MB |
| 64 | 12,798,376 | 12.798 | 381.2 MB | 73.0 MB |

The P=1 analytical major-MAC floor is 11.550720 ms, so the scheduled result is
only 1.17% above it. P=64 performs 64 times as many MACs but fills the 64x64
matrix array instead of using 64 vector lanes. Its ideal major-MAC floor is
therefore also 11.550720 ms. This is why selecting one position saves only
1.113 ms at N=64, not the previously claimed ~11 ms.

Raw reports are under `voyager_out/milestone3_64gbs_current/`.

## Target verification and combined estimate

Current Voyager was also rerun at N={1,4,8,16,32,64}. The compiled target
artifact remains **one decoder layer plus the target LM head**, not Vicuna-7B's
complete 32-layer target:

| N | compiled fragment ms |
|---:|---:|
| 1 | 5.800 |
| 4 | 5.979 |
| 8 | 6.025 |
| 16 | 6.117 |
| 32 | 6.301 |
| 64 | 6.661 |

To avoid adding a full five-head stack to only one target layer, the combination
script splits each Perfetto trace at the decoder-layer/LM-head boundary and uses

`target_full_estimate(N) = 32 * traced_layer_interval(N) + traced_lm_head_interval(N)`.

It then adds the standalone head schedule. With GPU-measured greedy
tokens/step {4:1.74, 8:1.91, 16:2.07, 32:2.28, 64:2.40}:

| N | target full estimate ms | current P=N heads ms | current total ms | current speedup | selected-P1 speedup |
|---:|---:|---:|---:|---:|---:|
| 4 | 125.489 | 12.055 | 137.543 | 1.538x | 1.542x |
| 8 | 126.966 | 12.098 | 139.064 | 1.670x | 1.675x |
| 16 | 129.900 | 12.198 | 142.098 | 1.771x | 1.778x |
| 32 | 135.734 | 12.399 | 148.134 | **1.872x** | **1.881x** |
| 64 | 147.193 | 12.798 | 159.992 | 1.824x | 1.837x |

The extrapolated ordinary N=1 baseline is 121.600 ms. The reproducible
calculation is in [`summarize_voyager_medusa.py`](../tools/summarize_voyager_medusa.py),
and its output is `voyager_out/medusa_combined_current.csv`.

## 2-bit-head experiment

The affine-uint2 experiment is a negative but useful result:

| P | NF4 ms | affine uint2 ms | affine uint2 weight traffic |
|---:|---:|---:|---:|
| 1 | 11.686 | 21.925 | 205.3 MB |
| 64 | 12.798 | 12.743 | 205.3 MB |

Affine uint2 stores a 2-bit code plus an FP8 scale and FP8 zero point per
64-weight group. Voyager lowers this path through an explicit dequantization to
FP16 rather than a native uint2 matrix operation. It therefore saves bytes but
does not increase matrix throughput; at P=1 its tiling/dequantization makes the
schedule much worse. The paper-relevant lesson is that storage precision,
native arithmetic support, and compiler mapping must be reported separately.
Acceptance with quantized real head weights was not measured, so this is only a
latency/mapping result.

## Remaining caveats

- The 32-layer target values are trace-based extrapolations because multi-layer
  export remains blocked. They omit the final model norm and may miss
  layer-to-layer scheduling effects.
- Voyager still reports `dram_kv_bytes = 0`; KV traffic may be absent or
  misclassified. The attention shape is present, but the category cannot be
  trusted.
- Tree construction, top-k, posterior comparison, dynamic selected-path gather,
  KV compaction, and controller synchronization remain unpriced.
- Target and standalone head schedules are added serially. An integrated graph
  might interleave some DMA, although both compete for the same matrix/vector
  and DRAM resources and the heads depend on target hidden states.
- The 64 GB/s bandwidth is an assumption, and Voyager is an analytical schedule
  model rather than a silicon measurement.
- Head runs used random weights because cycles depend on tensor shapes; real
  weights are still needed for any accuracy/acceptance quantization study.
