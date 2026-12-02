# What does one more verified row cost, and why? (2026-11-30)

**Question.** A tree fits in the 64-row array, yet verifying it costs more than one row. Which kernels
make each extra row cost something, and how much speedup is that cost worth?

**Answer.** On the balanced reference system (NF4, 32 GB/s) each extra row adds 0.85 ms, which is 0.57% of a
plain decode step. The attention softmax is 48% of that. Removing the softmax's per-row cost would lift the
baseline decoder from 3.36x to 3.53x (+5%); removing every per-row cost would give 3.74x at 24 rows and
4.01x at 64 rows. So the row price is a lever of 5% to 19%, and it sits in the compiler's schedule, not in the decoder.

**Basis.** Llama-3.1-8B-Instruct, Voyager compiler `db08440`, 64x64 array, 128-lane MVU, 2 MiB scratchpad,
1 GHz, 1,024-token prefix, one decoder layer compiled and extrapolated x32, random weights. Tier: projection.
Slopes are straight-line fits over every compiled tree size from 8 to 64 rows (6 sizes at 32 GB/s, 9 at
64 GB/s). The 32 GB/s sizes share one dispatch pattern; the 64 GB/s sizes do not (the `one_dispatch_pattern`
column says which), so the 64 GB/s slopes are less certain. The lever rows re-price DFlash + DDTree (block 13) through
[lab/price.py](../../lab/price.py) with tokens per round from 16 MT-Bench first turns (oracle replay, NF4 target).
No compile and no model was run: the script reads saved compile reports.

## Per extra row, per decoder layer (`row_price.csv`)

| Kernel group | NF4, 32 GB/s | NF4, 64 GB/s | BF16, 64 GB/s |
|---|---:|---:|---:|
| Attention softmax | 12,511 cycles (47.7%) | 6,306 (59.3%) | 6,333 (39.9%) |
| Attention matmuls (scores, values) | 3,675 (14.0%) | 915 (8.6%) | 1,344 (8.5%) |
| MLP projections (gate, up, down) | 3,453 (13.2%) | 395 (3.7%) | 4,079 (25.7%) |
| Rotary, cache update, other small kernels | 3,278 (12.5%) | 1,648 (15.5%) | 1,745 (11.0%) |
| Two layer norms | 2,172 (8.3%) | 1,113 (10.5%) | 1,136 (7.2%) |
| q, k, v, o projections | 1,142 (4.4%) | 256 (2.4%) | 1,217 (7.7%) |
| Whole layer | 26,231 | 10,632 | 15,854 |
| Full model | 0.849 ms/row | 0.341 ms/row | 0.512 ms/row |
| Full model, share of a plain step | 0.57% | 0.44% | 0.20% |

<!-- checks
12,511 = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=attention softmax -> value
47.7%  = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=attention softmax -> share_of_layer_pct
6,306  = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity=attention softmax -> value
59.3%  = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity=attention softmax -> share_of_layer_pct
6,333  = research/row_price_20261130/row_price.csv :: where basis="BF16, 64 GB/s", quantity=attention softmax -> value
3,453  = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity="MLP projections (gate, up, down)" -> value
26,231 = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=whole decoder layer -> value
10,632 = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity=whole decoder layer -> value
0.849  = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=full model -> value
0.341  = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity=full model -> value
0.512  = research/row_price_20261130/row_price.csv :: where basis="BF16, 64 GB/s", quantity=full model -> value
0.57%  = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity="full model, share of one plain step" -> value
-->

1 cycle is 1 ns. "Share" is the group's share of the whole-layer slope.

Reading it:

- **The softmax is the largest single item on every basis**, but it is under half on the reference system.
- **Its time follows memory bandwidth, not precision.** It is 6,306 cycles at NF4 and 6,333 at BF16 on
  64 GB/s, and 1.98 times that at 32 GB/s. Yet the compiler labels the kernel compute-bound at these sizes.
  Each row reads 131,072 bytes and writes 50,176 bytes per layer (NF4). Why a kernel labelled compute-bound
  scales with bandwidth is not explained by the saved reports: a question for the compiler's author.
- **At 4-bit and 32 GB/s the weight layers are not free per row.** MLP and q/k/v/o projections together are
  17.5% of the row price there, against 6.1% at 64 GB/s.

<!-- checks
131,072 = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=attention softmax read bytes -> value
50,176 = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=attention softmax write bytes -> value
s32: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=attention softmax -> value
s64: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity=attention softmax -> value
1.98 = calc :: s32 / s64
m32: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity="MLP projections (gate, up, down)" -> value
p32: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity="q, k, v, o projections" -> value
l32: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=whole decoder layer -> value
17.5% = calc :: 100 * (m32 + p32) / l32
m64: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity="MLP projections (gate, up, down)" -> value
p64: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity="q, k, v, o projections" -> value
l64: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity=whole decoder layer -> value
6.1% = calc :: 100 * (m64 + p64) / l64
-->

## What the row price is worth (`levers.csv`)

Baseline decoder on NF4, 32 GB/s, priced by `lab/price.py`:

| Tree | Tokens/round | Today | Softmax per-row cost removed | Every per-row cost removed |
|---|---:|---:|---:|---:|
| 24 rows | 4.425 | 3.362x | 3.529x | 3.737x |
| 64 rows | 4.769 | 3.077x | 3.457x | 4.012x |

<!-- checks
3.362x = research/row_price_20261130/levers.csv :: where rows=24, case=as priced today -> speedup
3.529x = research/row_price_20261130/levers.csv :: where rows=24, case=softmax per-row cost removed -> speedup
3.737x = research/row_price_20261130/levers.csv :: where rows=24, case=every per-row cost removed -> speedup
3.077x = research/row_price_20261130/levers.csv :: where rows=64, case=as priced today -> speedup
3.457x = research/row_price_20261130/levers.csv :: where rows=64, case=softmax per-row cost removed -> speedup
4.012x = research/row_price_20261130/levers.csv :: where rows=64, case=every per-row cost removed -> speedup
4.425  = research/row_price_20261130/levers.csv :: where rows=24, case=as priced today -> tokens_per_round
4.769  = research/row_price_20261130/levers.csv :: where rows=64, case=as priced today -> tokens_per_round
-->

"Removed" subtracts the fitted slope times (rows - 1) from the round. These are ceilings from arithmetic, not designs.

## Limits

- Projection from a cost model with random weights; nothing here was measured on hardware.
- Tree attention is priced with the compiler's chain layout. Row price scales with context length; all
  compiles use a 1,024-token prefix.
- A line fit hides curvature: local slopes at NF4, 32 GB/s run from 0.77 to 0.88 ms/row between adjacent
  compiled sizes.
- The lever table holds acceptance fixed. A tree with free rows would be reshaped, so the true ceiling is
  somewhat higher.
- The fit window is 8 to 64 rows. Of the figures here, the 6.1% share at 64 GB/s is the least certain.

## Reproduce

Reads JSON only; about a second. Needs the compile reports (`operations.json`), which exist on this machine
but are not in git; `row_price.csv` and `levers.csv` are the durable record.

```bash
python research/row_price_20261130/row_price.py
```
