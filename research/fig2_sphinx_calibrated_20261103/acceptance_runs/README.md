# EAGLE-3 acceptance checkpoints by precision (2026-11-03)

Measured accepted length for Llama-3.1-8B-Instruct + the official EAGLE-3
drafter at six target/drafter precisions and six tree sizes, on one shared
question set. Results: [`../acceptance_checkpoints.csv`](../acceptance_checkpoints.csv)
(one row per precision x N) and
[`../acceptance_checkpoints_by_category.csv`](../acceptance_checkpoints_by_category.csv).
Figures joined to the compiled costs: [`../out_checkpoints/`](../out_checkpoints/)
(costs: the `runs/target_<p>_n<N>_r256` family, see "Compiled costs" below).

## Workload

- 16 MT-Bench first-turn questions, the first two of each of the eight
  categories: 81,82 writing; 91,92 roleplay; 101,102 reasoning; 111,112 math;
  121,122 coding; 131,132 extraction; 141,142 stem; 151,152 humanities.
- 256-token cap per answer, greedy, system prompt "You are a helpful assistant."
- Tree sizes N in {16, 32, 64, 96, 128, 160} verification rows including the
  free root; depth 5 recurrent expansions, top-K 10 (the official EAGLE-3
  defaults) for every N, so only N varies. `configs_checkpoints.json`.

## Precisions (target and drafter quantized alike; BF16 is unquantized)

| `--precision` | label in CSV | weights = activations = attention operands | compiler config it mirrors |
|---|---|---|---|
| `bf16` | `bf16` | BF16 | `bf16` |
| `sphinx_mixed` | `nf4_oracle` | NF4 codebook in INT6 weights, INT6 activations/attention, block 64, E5M3 scales | `mxlut4_int6_e5m3_*` |
| `mxint8_pot` | `int8_oracle` | INT8, block 64, power-of-two scale | `mxint8_pot` |
| `mxfp8_pot` | `fp8_oracle` | FP8 E4M3, block 64, power-of-two scale | none yet (`uniform_config("fp8_e4m3", pot)`) |
| `mxfp4_pot` | `fp4_oracle` | FP4 E2M1, block 64, power-of-two scale | `mxfp4_pot` |
| `nvfp4` | `nvfp4_oracle` | FP4 E2M1, block 16, E4M3 block scale + per-tensor global scale | `nvfp4` |

The fake-quantizer is `tools/eagle3_quantization.py`: lookup tables exported
from Voyager `db08440` (`voyager_out/eagle3_search_20261103/quantization_maps.json`)
and a portable kernel that reproduces `quantize_mx` (block amax scales, BF16
intermediates, scales snapped to an FP8 table or rounded down to a power of
two, NVFP4's global scale). Every kind was checked bit-exact against
`MXFakeQuantize` on CPU (42 comparisons, `quantization_maps.validation.json`)
and compiled-vs-eager on the A100 (18 comparisons in each run log). One
caveat: the power-of-two path takes `floor(log2(amax))` in BF16 exactly as
Voyager does; a block whose amax sits within BF16 rounding of a power of two
could pick the other exponent on a different device.

## Method: oracle replay

`tools/eagle3_search.py --oracle` (launched by
`scripts/run_eagle3_search_on_modal.py`, A100-80GB, workspace `ryan10035869`).
Per precision: the quantized target runs sequentially once per question and
saves its greedy token stream and multi-layer features; the quantized drafter
then builds the real EAGLE-3 tree at each N from those features, and a round
accepts the longest tree path that matches the saved stream. This isolates
proposal quality; it is **not** live packed-tree verification of a quantized
target (that path is not yet lossless, see the campaign README). `greedy_equal`
is 16/16 by construction. `tokens_per_round` counts the root; `drafts_per_round`
does not.

## Cost (Modal A100-80GB, Nov 3)

| precision | wall s | est. USD |
|---|---:|---:|
| bf16 | 215 | 0.18 |
| nf4 | 564 | 0.46 |
| int8 | 792 | 0.65 |
| fp8 | 417 | 0.34 |
| fp4 | 700 | 0.57 |
| nvfp4 | 661 | 0.54 |

Raw outputs: `run_logs/eagle3_search_20261103/ckpt16_<precision>/` (gitignored;
also on the `specdecoding-results` volume under `eagle3_search_20260907/`).
Re-download and rebuild with `collect.sh`.

## Headline (output tokens per round, root included)

| N | bf16 | fp8 | int8 | nf4 (Sphinx) | nvfp4 | fp4 pot |
|---:|---|---|---|---|---|---|
| 16 | 4.369 | 4.493 | 4.386 | 4.114 | 3.963 | 3.023 |
| 32 | 4.826 | 4.931 | 4.877 | 4.491 | 4.364 | 3.319 |
| 64 | 5.145 | 5.206 | 5.166 | 4.804 | 4.696 | 3.553 |
| 96 | 5.282 | 5.332 | 5.271 | 4.995 | 4.870 | 3.602 |
| 128 | 5.335 | 5.341 | 5.315 | 5.074 | 4.925 | 3.679 |
| 160 | 5.362 | 5.388 | 5.361 | 5.091 | 4.974 | 3.801 |

FP8 and INT8 are indistinguishable from BF16 (differences are within the
spread between the six reference streams, which differ per precision). Sphinx
NF4/INT6 loses about 0.3 tokens per round, NVFP4 about 0.4. Block-64
power-of-two FP4 (W4A4, no codebook, no fine block scale) loses 1.4 to 1.6
and has 22.7% zero-accept rounds versus 3.7% for BF16: the drafter, quantized
the same way, is what collapses. Zero-accept rounds: bf16 3.7%, fp8 4.7%,
int8 5.8%, nf4 6.0%, nvfp4 7.6%, fp4 22.7%.

## Compiled costs at the checkpoints (Voyager `db08440`, Sphinx config, 64 GB/s)

`campaign.py --stage checkpoints_r256` compiles every cost-line precision at
N in {1, 16, 32, 64, 96, 128, 160}; `analyze.py --residual-length 256` selects
that family (default 128 keeps the committed Figure 2 untouched).  N=160 needs
`--residual_length 256`: upstream `build_decode` refuses a step that crosses a
KIVI residual chunk (`context % 256 + 160 <= 256` holds, `% 128` does not).
The priced graph is the tree wrapper over a flat 2048-slot static cache with
no cache split (September setting), so the residual length never enters the
schedule: all 30 overlapping (precision, N) pairs are identical to the cycle,
`out_checkpoints/residual_128_vs_256.csv` (`residual_check.py`).  FP8 and FP4
have acceptance but no cost line (no `fp8` config; `mxfp4_pot` is not in
`hw.py`).  Extrapolated 32-layer step, ms:

| N | bf16 | int8 | w4a16 | nf4 (Sphinx) | nvfp4 |
|---:|---:|---:|---:|---:|---:|
| 1 | 261.70 | 140.40 | 83.39 | 77.61 | 191.66 |
| 16 | 261.11 | 146.05 | 135.92 | 136.98 | 254.04 |
| 32 | 269.39 | 152.59 | 141.57 | 142.63 | 267.94 |
| 64 | 285.66 | 167.15 | 153.84 | 153.48 | 295.90 |
| 96 | 323.26 | 227.16 | 232.69 | 225.03 | 384.88 |
| 128 | 360.06 | 308.29 | 308.88 | 297.55 | 472.87 |
| 160 | 409.89 | 383.29 | 383.67 | 380.29 | 571.21 |

Joined with the acceptance above (`out_checkpoints/fig2_panel_c.csv`;
w4a16 borrows the nf4 acceptance; w4a16 and nvfp4 borrow the nf4 drafter
cost; int8 has its own since 2026-11-04, `campaign.py --stage
drafter_optional`: frontier(10) 6.874 ms and carry(4) 7.642 ms against
nf4's 6.474 / 6.224, which lowers int8 by ~1.7%), speedup vs BF16 sequential:

| N | bf16 | int8 | w4a16 | nf4 (Sphinx) | nvfp4 |
|---:|---:|---:|---:|---:|---:|
| 16 | 3.38 | 6.10 | 6.17 | 6.13 | 3.54 |
| 32 | 3.64 | **6.56** | 6.52 | 6.48 | **3.73** |
| 64 | **3.71** | 6.46 | **6.53** | **6.55** | 3.67 |
| 96 | 3.45 | 5.12 | 4.82 | 4.96 | 3.01 |
| 128 | 3.19 | 3.97 | 3.82 | 3.95 | 2.52 |
| 160 | 2.88 | 3.30 | 3.16 | 3.18 | 2.13 |

The optimum is N=32-64 for every precision.  Past 64 the quantized targets
leave the fill-bound shelf (nf4 verify ratio 1.98 at N=64, 3.83 at 128, 4.90
at 160) and acceptance grows far too slowly to pay for it.  At N=160 the
speculative factor on the NF4 target is **0.94x** (Figure 1 right panel):
EAGLE-3 at that tree size is slower than plain NF4 decoding, while the same
tree still gives 1.78x on INT8 and 2.88x on BF16, whose steps have more slack.

## Iso-area: compute scales with precision (2026-11-03)

Everything above is *iso-array*: every precision runs on Sphinx's physical
64x64 INT6 array, so quantization buys bytes but never MACs.  The iso-area
framing fixes the silicon budget instead and gives a narrower multiplier more
multipliers, 2x per halving of the *wider* multiplier operand (the GPU
tensor-core rule): BF16 and W4A16 (NF4 decoded to BF16 before the MAC) stay
64x64; INT8 gets 64x128; NVFP4 gets 64x256; NF4/INT6 (INT6 x INT6, 16/6 =
2.67x) is bracketed by 64x128 and 64x256.  Columns are grown, not rows: the
calibrated tiler fills one weight row per cycle (`sa_weight_loading_time =
rows`), so extra rows lengthen every fill while extra columns halve the tile
count; a wider row at a narrower precision carries the same bytes per cycle,
so the feed path is iso-byte too.  Buffers are sized in elements per column
and so stay iso-byte as well.  The matrix-vector unit scales with the same
factor (256 / 512 lanes); the BF16 vector unit stays at 128.

**Ground truth is the array-only stage** (`campaign.py --stage isoarea`,
decided 2026-11-04): growing columns packs two INT8 (four 4-bit) numbers
into the bytes one BF16 number used, and the compiler fills that wider row
in the same one cycle through the same 128 B bank port, so a 64x128 INT8
tile costs the same 64 fill cycles as a 64x64 BF16 tile and does 2x the
MACs.  `--stage isoarea_feed` additionally doubles the physical port
(`--bank-width`) and the fill rate (env `VOYAGER_SA_FILL_ROWS_PER_CYCLE`, a
two-line patch to the scratch compiler kept at `isoarea_fill_knob.diff`,
default behaviour unchanged); that is more than packing implies and is kept
only as an upper bound.  `analyze.py --variants variants_isoarea_*.json`
selects a scenario; `isoarea_compare.py` writes `../out_isoarea/` (table,
summary, figure; `--clean` draws the ground-truth lines only).

Speedup vs BF16 sequential (64 GB/s, checkpoint acceptance):

| N | nf4 64x64 | nf4 64x128 | nf4 64x256 | int8 64x64 | int8 64x128 | nvfp4 64x64 | nvfp4 64x256 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 6.13 | 9.05 | 8.69 | 6.10 | 6.24 | 3.54 | 3.70 |
| 32 | 6.48 | **9.37** | 8.98 | 6.56 | **6.70** | 3.73 | **3.86** |
| 64 | 6.55 | 8.98 | 8.59 | 6.46 | 6.55 | 3.67 | 3.72 |
| 96 | 4.96 | 7.54 | 8.09 | 5.12 | 6.18 | 3.01 | 3.46 |
| 128 | 3.95 | 6.17 | 7.46 | 3.97 | 5.58 | 2.52 | 3.14 |
| 160 | 3.18 | 4.97 | 6.31 | 3.30 | 4.72 | 2.13 | 2.57 |

Findings:

- **NF4 verification becomes nearly free again.** On 64x128 the N=16 step is
  80.4 ms against 77.6 ms for N=1 (ratio 1.05 instead of 1.76); the N=1 to
  N>1 jump that pinned every quantized line at ~1.7-2.0x disappears.  Peak
  speedup rises from 6.55x to 9.37x (x2) or 8.98x (x4), at N=32.
- **The bracket crosses.** 64x128 beats 64x256 up to N=64 (the wider array
  is padded and under-filled at small N) and loses past it (N=160: 4.97 vs
  6.31).  The INT6 truth sits between; either way the optimum stays at
  N=32-64 and the tail flattens, so the knee moves right rather than away.
- **INT8 separates from NF4 at last.** Iso-array they tie within 2%;
  iso-area NF4 leads by 1.4x at the optimum and INT8 gains mostly in the
  tail (N=128: 3.97 -> 5.58), because its N=1 step is DRAM-bound on 2x the
  bytes.
- **The feed upper bound adds nothing** (every +feed cell within +-4% of
  the array-only one, some lower from different tiler choices), so the
  ground-truth choice changes no conclusion.  With columns
  grown the feed is already byte-matched, and the N>1 step on the wider
  array sits on the DRAM weight stream (80 vs 77 ms); what remains above
  N=64 is compute, N input rows per 64-cycle fill.
- **NVFP4 barely moves** (3.73 -> 3.86): its step is dominated by the KV
  cache rescaling traffic, not by MACs.

Caveats: the compute factor is a modeling assumption (2x per halving, the
conventional slightly conservative rule; multiplier area shrinks faster than
accumulators and routing); the EAGLE-3 drafter cost is still the 64x64 one
(nf4's for w4a16 / nvfp4); BF16 and W4A16 share the 64x64 runs by construction.
