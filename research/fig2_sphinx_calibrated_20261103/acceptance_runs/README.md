# EAGLE-3 acceptance checkpoints by precision (2026-11-03)

Measured accepted length for Llama-3.1-8B-Instruct + the official EAGLE-3
drafter at six target/drafter precisions and six tree sizes, on one shared
question set. Results: [`../acceptance_checkpoints.csv`](../acceptance_checkpoints.csv)
(one row per precision x N) and
[`../acceptance_checkpoints_by_category.csv`](../acceptance_checkpoints_by_category.csv).
Figures joined to the compiled costs: [`../out_checkpoints/`](../out_checkpoints/).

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
