# CLAIMS.md — what this repo currently believes, and where the evidence is

Written 2026-11-30 from saved result files. No experiment was run to write it.
Read this before quoting, extending or re-deriving any number. If a claim here
is wrong or out of date, fix the row and its date; do not add a parallel document.

## How to read a row

Every number is only meaningful with its **basis**. A row without one is not quotable.

**Evidence tiers** (weakest link decides the tier of a combined number):

| Tier | Meaning |
|---|---|
| measured | A real model ran (GPU). Token counts or GPU wall-clock. |
| oracle replay | A drafter was replayed against the target's own saved greedy answer. Gives acceptance, not a working decoder. |
| projection | Acceptance joined with a Voyager compiler cost estimate. Not a chip measurement. |
| borrowed | Acceptance taken from another precision or prompt set. |
| hypothetical | Hardware that does not exist (for example the 2x weight feed). |

**November basis** (default for section A unless a row says otherwise):

- Model: `Llama-3.1-8B-Instruct`. NF4/INT6 = Sphinx mixed precision: 4-bit codebook weights; the target's linear-layer inputs through the same 16-level table, its attention operands and head input 6-bit; the drafter's activations 6-bit; FP8 scales (A17).
- Cost: Voyager compiler commit `db08440` (RTL-calibrated), 64x64 array, 128-lane matrix-vector unit (MVU), 2 MiB scratchpad, 1 GHz, 1024-token prefix, one layer extrapolated x32, random weights.
- DRAM: 64 GB/s unless the row says 32. That is only how the older rows were written. The reference system is
  NF4 at 32 GB/s (lab/PROTOCOL.md section 3): lead with it.
- Acceptance: 16 MT-Bench first turns (question ids ending in 2 or 3), first 160 tokens, user-only prompt, oracle replay.
- "Plain" = ordinary one-token-at-a-time decoding at the same precision and bandwidth. Speedups are against plain at the **same** precision.

## A. Current claims

### A1. Cost of one target pass (projection)

Source: [research/fig2_sphinx_calibrated_20261103/summary.md](research/fig2_sphinx_calibrated_20261103/summary.md)

| Precision, 64 GB/s | N=1 (plain) | N=2 | N=40 | N=60 | N=2 / N=1 |
|---|---:|---:|---:|---:|---:|
| BF16 | 261.70 ms | 253.74 | 273.50 | 283.29 | 0.97 |
| INT8 | 140.40 ms | 140.26 | 155.89 | 165.30 | 1.00 |
| NF4/INT6 (Sphinx) | 77.61 ms | 132.12 | 145.27 | 151.89 | **1.70** |

N = rows verified in one pass. N=1 runs on the MVU; N>=2 runs on the 64x64 array.

<!-- checks
b1: 261.70 = research/fig2_sphinx_calibrated_20261103/runs/target_bf16_n1/summary.json :: extrapolated_full_model_ms
b2: 253.74 = research/fig2_sphinx_calibrated_20261103/runs/target_bf16_n2/summary.json :: extrapolated_full_model_ms
273.50 = research/fig2_sphinx_calibrated_20261103/runs/target_bf16_n40/summary.json :: extrapolated_full_model_ms
283.29 = research/fig2_sphinx_calibrated_20261103/runs/target_bf16_n60/summary.json :: extrapolated_full_model_ms
0.97 = calc :: b2 / b1
i1: 140.40 = research/fig2_sphinx_calibrated_20261103/runs/target_int8_n1/summary.json :: extrapolated_full_model_ms
i2: 140.26 = research/fig2_sphinx_calibrated_20261103/runs/target_int8_n2/summary.json :: extrapolated_full_model_ms
155.89 = research/fig2_sphinx_calibrated_20261103/runs/target_int8_n40/summary.json :: extrapolated_full_model_ms
165.30 = research/fig2_sphinx_calibrated_20261103/runs/target_int8_n60/summary.json :: extrapolated_full_model_ms
1.00 = calc :: i2 / i1
n1: 77.61 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n1/summary.json :: extrapolated_full_model_ms
n2: 132.12 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n2/summary.json :: extrapolated_full_model_ms
145.27 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n40/summary.json :: extrapolated_full_model_ms
151.89 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n60/summary.json :: extrapolated_full_model_ms
1.70 = calc :: n2 / n1
-->

### A2. The 64-weights-per-cycle rule (projection, 11 compiled points)

Source: [research/outline_20261116/figure_numbers.csv](research/outline_20261116/figure_numbers.csv), figure B.

The array is filled one 64-weight row per cycle. The step from N=1 to N=2 appears only
when DRAM can deliver **more than 64 weights per cycle** (GB/s divided by bytes per weight, at 1 GHz).

| DRAM weights/cycle | Points | N=2 / N=1 |
|---|---|---|
| 64 or fewer | BF16 at 32/64/128 GB/s, INT8 at 64, NF4 at 32 | 0.95 to 1.00 (no step) |
| more than 64 | BF16 at 256, NF4 at 64/128/256, W4A16 at 64 | 1.57 to 1.94 (step) |

NVFP4 left this table on 2026-12-09: its compiles also rescaled the whole KV cache on every pass (section E).

**Balance.** A system is balanced when memory delivers exactly what the array can load
(64 weights per cycle): NF4 at 32 GB/s, INT8 at 64 GB/s, BF16 at 128 GB/s. At or below
balance, verifying several rows costs about the same as plain decoding, and quantization
and speculation stack (A4). Above balance, the extra bandwidth speeds plain decoding only,
so the speculation multiplier reads lower even though absolute speed does not fall.
The owner treats **NF4 at 32 GB/s as the well-balanced reference system** (2026-11-30).
Status: holds in the compiler model; **not** chip-measured; see B1.

**Other arrays, precisions and models** (53 compiles, 2026-12-09, card H31; hypothetical hardware except 64x64;
[research/family_sweep_20261209](research/family_sweep_20261209/README.md)). On 32x32 and 128x128 arrays (NF4, INT8,
and BF16 on 32x32) and on Qwen3-8B and 4B, a 24-row pass over a plain step is within 8.62% of the 64x64 Llama value
at the same balance, with a matrix-vector unit twice as wide as the array. Qwen3-4B is the weak case: 1.20 at 32 GB/s
against 1.10. At one bandwidth a bigger array helps only speculation: at NF4 and 64 GB/s, 64x64 to 128x128 takes
plain decoding from 12.88 to 12.38 tokens/s and DFlash + DDTree (24 rows, Llama acceptance) from 26.36 to 40.54.

<!-- checks
8.62% = research/family_sweep_20261209/summary.json :: largest_departure_pct
1.20 = research/family_sweep_20261209/models.csv :: where model=Qwen3-4B, gbps=32.0 -> verify24_over_plain
1.10 = research/family_sweep_20261209/models.csv :: where model=Llama-3.1-8B-Instruct, gbps=32.0 -> verify24_over_plain
12.88 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=64, array=64x64 -> plain_tok_s
12.38 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=64, array=128x128 -> plain_tok_s
26.36 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=64, array=64x64 -> dflash_tok_s
40.54 = research/family_sweep_20261209/fixed_bandwidth.csv :: where gbps=64, array=128x128 -> dflash_tok_s
-->

### A3. Best configuration per method (projection; NF4 acceptance is oracle replay)

Source: [research/sphinx_vllm_methods_20261113/sphinx_numbers.csv](research/sphinx_vllm_methods_20261113/sphinx_numbers.csv), rows with `chosen=True`.
Shapes were picked on the same 16 prompts (in-sample).

| Basis | Plain tok/s | DFlash chain | EAGLE-3 tree | DFlash + DDTree | EAGLE-3 typical (lossy) |
|---|---:|---:|---:|---:|---:|
| BF16, 64 GB/s (below balance) | 3.82 | 2.98x | 3.68x (60 rows) | **3.85x**, 14.7 tok/s (56 rows) | 4.59x |
| INT8, 64 GB/s (balanced; acceptance borrowed from BF16) | 7.12 | 2.87x | 3.44x (40) | **3.59x**, 25.5 tok/s (56) | 4.29x |
| **NF4, 32 GB/s (balanced, reference)** | 6.76 | 2.67x | 3.07x, 20.7 tok/s (30) | **3.36x**, 22.7 tok/s (24) | 3.73x |
| NF4, 64 GB/s (memory outruns the array) | 12.88 | 1.59x | 1.93x, 24.8 tok/s (40) | **2.06x**, 26.6 tok/s (40) | 2.42x (acceptance estimated) |
| NF4, 64 GB/s, 2x feed (hypothetical) | 12.88 | 2.38x | 2.74x (30) | **3.00x**, 38.7 tok/s (24) | 3.29x |

Cross-validated on 80 prompts (different protocol, slightly lower): NF4/64 2.04x, NF4/32 3.31x,
2x feed 2.95x. Source: [research/dflash_ddtree_opt_20261112/README.md](research/dflash_ddtree_opt_20261112/README.md).

Chain SD with a 1B-Instruct draft model: best 2.02x BF16 (k=4), 1.35x NF4 (k=5). Its acceptance
comes from different questions (5 questions x 2 turns x 512 tokens, FP16 models), so it is not
matched to the table. Source: `best_standard_sd()` in [research/outline_20261116/make_figures.py](research/outline_20261116/make_figures.py).

<!-- checks
a3b: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="BF16, 64 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
3.82 = calc :: 1000 / a3b
2.98x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="BF16, 64 GB/s", method=DFlash chain, chosen=True -> speedup
3.68x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="BF16, 64 GB/s", method=EAGLE-3 greedy, chosen=True -> speedup
3.85x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="BF16, 64 GB/s", method=DFlash + DDTree, chosen=True -> speedup
14.7 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="BF16, 64 GB/s", method=DFlash + DDTree, chosen=True -> tok_s
4.59x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="BF16, 64 GB/s", method="EAGLE-3 typical (lossy)", chosen=True -> speedup
a3i: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="INT8, 64 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
7.12 = calc :: 1000 / a3i
2.87x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="INT8, 64 GB/s", method=DFlash chain, chosen=True -> speedup
3.44x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="INT8, 64 GB/s", method=EAGLE-3 greedy, chosen=True -> speedup
3.59x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="INT8, 64 GB/s", method=DFlash + DDTree, chosen=True -> speedup
25.5 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="INT8, 64 GB/s", method=DFlash + DDTree, chosen=True -> tok_s
4.29x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="INT8, 64 GB/s", method="EAGLE-3 typical (lossy)", chosen=True -> speedup
a3n: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
6.76 = calc :: 1000 / a3n
2.67x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash chain, chosen=True -> speedup
3.07x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=EAGLE-3 greedy, chosen=True -> speedup
3.36x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> speedup
22.7 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> tok_s
3.73x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method="EAGLE-3 typical (lossy)", chosen=True -> speedup
20.7 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=EAGLE-3 greedy, chosen=True -> tok_s
a3m: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
12.88 = calc :: 1000 / a3m
1.59x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash chain, chosen=True -> speedup
1.93x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=EAGLE-3 greedy, chosen=True -> speedup
2.06x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> speedup
26.6 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> tok_s
2.42x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method="EAGLE-3 typical (lossy)", chosen=True -> speedup
24.8 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=EAGLE-3 greedy, chosen=True -> tok_s
a3f: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s, 2x feed*", method=DFlash + DDTree, chosen=True -> plain_ms
12.88 = calc :: 1000 / a3f
2.38x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s, 2x feed*", method=DFlash chain, chosen=True -> speedup
2.74x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s, 2x feed*", method=EAGLE-3 greedy, chosen=True -> speedup
3.00x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s, 2x feed*", method=DFlash + DDTree, chosen=True -> speedup
38.7 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s, 2x feed*", method=DFlash + DDTree, chosen=True -> tok_s
3.29x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s, 2x feed*", method="EAGLE-3 typical (lossy)", chosen=True -> speedup
-->

### A4. The two speedups stack on a balanced system, and not above balance (projection)

Source: figures C and D in [figure_numbers.csv](research/outline_20261116/figure_numbers.csv).
"Total" is against BF16 plain decoding at the same bandwidth. "Kept" is the speculation
multiplier as a share of BF16's at that bandwidth.

| Basis | Quantization alone | Speculation on top | Total vs BF16 plain | If BF16's multiplier carried over | Kept |
|---|---:|---:|---:|---:|---:|
| **NF4, 32 GB/s (balanced)** | 3.51x | 3.36x | **11.80x** | 13.68x | 86% |
| INT8, 64 GB/s (balanced) | 1.86x | 3.59x | 6.69x | 7.18x | 93% |
| NF4, 64 GB/s (above balance) | 3.37x | 2.06x | 6.96x | 12.98x | 54% |
| NF4, 64 GB/s, 2x feed (hypothetical) | 3.37x | 3.00x | 10.12x | 12.98x | 78% |

Doubling memory from 32 to 64 GB/s at NF4 raises plain decoding 91% (6.76 to 12.88 tok/s)
but speculative decoding only 17% (22.7 to 26.6 tok/s): the extra bandwidth is mostly unused.
At 64 GB/s, INT8 + speculation (25.5 tok/s) nearly ties NF4 + speculation (26.6 tok/s).

<!-- checks
p32b: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="BF16, 32 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
p32n: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
s32b: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="BF16, 32 GB/s", method=DFlash + DDTree, chosen=True -> speedup
s32n: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> speedup
p64b: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="BF16, 64 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
p64n: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
p64i: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="INT8, 64 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
s64b: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="BF16, 64 GB/s", method=DFlash + DDTree, chosen=True -> speedup
s64n: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> speedup
s64i: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="INT8, 64 GB/s", method=DFlash + DDTree, chosen=True -> speedup
s64f: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s, 2x feed*", method=DFlash + DDTree, chosen=True -> speedup
3.51x = calc :: p32b / p32n
11.80x = calc :: p32b / p32n * s32n
13.68x = calc :: p32b / p32n * s32b
86% = calc :: 100 * s32n / s32b
1.86x = calc :: p64b / p64i
6.69x = calc :: p64b / p64i * s64i
7.18x = calc :: p64b / p64i * s64b
93% = calc :: 100 * s64i / s64b
3.37x = calc :: p64b / p64n
6.96x = calc :: p64b / p64n * s64n
12.98x = calc :: p64b / p64n * s64b
54% = calc :: 100 * s64n / s64b
10.12x = calc :: p64b / p64n * s64f ~ 0.01
78% = calc :: 100 * s64f / s64b
-->

### A5. Anatomy of one round (projection)

Source: `chosen` rows of [sphinx_numbers.csv](research/sphinx_vllm_methods_20261113/sphinx_numbers.csv).
"Break-even" = tokens a round must commit to beat plain decoding (round ms / plain ms).

| Basis | Method | Rows | Verify | Draft | Round | Tokens/round | Verify / plain | Break-even | Speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **NF4, 32 GB/s (balanced)** | DFlash + DDTree | 24 | 163.32 ms | 31.48 ms | 194.80 ms | 4.425 | 1.10 | 1.32 | 3.36x |
| NF4, 32 GB/s (balanced) | EAGLE-3, depth 5 | 30 | 168.12 ms | 43.87 ms | 211.99 ms | 4.397 | 1.14 | 1.43 | 3.07x |
| BF16, 64 GB/s | DFlash + DDTree | 56 | 281.64 ms | 53.60 ms | 335.24 ms | 4.932 | 1.08 | 1.28 | 3.85x |
| NF4, 64 GB/s (above balance) | DFlash + DDTree | 40 | 145.27 ms | 27.87 ms | 173.14 ms | 4.605 | 1.87 | 2.23 | 2.06x |
| NF4, 64 GB/s (above balance) | EAGLE-3, depth 5 | 40 | 145.27 ms | 38.59 ms | 183.87 ms | 4.566 | 1.87 | 2.37 | 1.93x |

On a balanced system a round is one pass over the weights at close to the plain-decode
price (5-16% more), plus drafting (16% of the round for DFlash, 21% for EAGLE-3).
Rows are not free at 4-bit: about 0.85 ms each at NF4/32 (0.6% of a plain step) against
0.5 ms at BF16/64 (0.2%), so the best tree shrinks from 56 rows to 24.

<!-- checks
a5v: 163.32 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> verify_ms
a5s: 194.80 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> step_ms
a5t: 4.425 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> tokens_per_step
a5p: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
31.48 = calc :: a5s - a5v
1.10 = calc :: a5v / a5p
1.32 = calc :: a5s / a5p
3.36x = calc :: a5t * a5p / a5s
a5w: 145.27 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> verify_ms
a5r: 173.14 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> step_ms
a5u: 4.605 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> tokens_per_step
a5q: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
27.87 = calc :: a5r - a5w
1.87 = calc :: a5w / a5q
2.23 = calc :: a5r / a5q
2.06x = calc :: a5u * a5q / a5r
-->

### A6. Which knobs matter (projection, re-scored from saved replays)

Source: [research/sd_sensitivity_20261128/README.md](research/sd_sensitivity_20261128/README.md)

- EAGLE-3 depth and chain draft length: real optimum at 5; each extra unit is a sequential pass.
- Tree size: flat from 32 to 64 rows (0.33 ms/row), then a cliff (2.2 ms/row; 96 rows loses 25%).
- Width and DFlash block length: nearly free; only too-low hurts.
- Inside the sane region no knob moves speedup by more than about 6%. Method and hardware basis move it far more.

### A7. Quantization costs acceptance (oracle replay, matched 16 prompts)

NF4/INT6 lowers tokens per round by 5.5% to 8% for EAGLE-3 and 3% to 5% for DFlash trees.
Source: [research/dflash_ddtree_opt_20261112/README.md](research/dflash_ddtree_opt_20261112/README.md) (lines 81-93, table at 141).

### A8. GPU cross-check (measured, vLLM 0.33, chains only, 5 questions x 256 tokens)

EAGLE-3 2.59x at BF16 to 1.97x at NVFP4; DFlash 2.59x to 2.08x; chain SD 1.41x to 0.58x.
Greedy speculative output was not bit-identical to the greedy baseline.
Source: `run_logs/vllm/sweep_20261113-101823/summary.csv` (gitignored, this machine only) and
figure D in [figure_numbers.csv](research/outline_20261116/figure_numbers.csv).

### A9. Text quality (measured, GPT-4o judge, paired by question)

Source: [research/typical_quality_20261117/README.md](research/typical_quality_20261117/README.md)

- NF4/INT6 plain vs BF16 plain: -0.31 on a 1-10 scale, 95% interval -0.94 to +0.19, 16 questions.
- Typical acceptance vs plain greedy (BF16, 64 questions): -0.17 (64 rows), +0.11 (32 rows), intervals about +/-0.5.
- Coding questions under typical acceptance: -1.9 at 64 rows (interval -3.4 to -0.5), 8 questions.

Nothing here is tight enough to claim "no quality loss".

### A10. What an extra tree row costs, and why (projection; recomputed 2026-11-30)

Source: [research/row_price_20261130/README.md](research/row_price_20261130/README.md) (`row_price.csv`, `levers.csv`).
Straight-line fits over every compiled tree size from 8 to 64 rows, one decoder layer, 1,024-token prefix.
This replaces an earlier two-point version of this table whose 64 GB/s row price (0.33 ms) and softmax share were off.

| Per extra row, per decoder layer | NF4, 32 GB/s (balanced) | NF4, 64 GB/s | BF16, 64 GB/s |
|---|---:|---:|---:|
| Attention softmax | 12,511 cycles (47.7%) | 6,306 (59.3%) | 6,333 (39.9%) |
| Attention matmuls | 3,675 | 915 | 1,344 |
| MLP projections (gate, up, down) | 3,453 | 395 | 4,079 |
| Two layer norms | 2,172 | 1,113 | 1,136 |
| Whole layer | 26,231 | 10,632 | 15,854 |
| Full model | 0.849 ms/row | 0.341 ms/row | 0.512 ms/row |

<!-- checks
12,511 = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=attention softmax -> value
47.7%  = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=attention softmax -> share_of_layer_pct
6,306  = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity=attention softmax -> value
59.3%  = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity=attention softmax -> share_of_layer_pct
6,333  = research/row_price_20261130/row_price.csv :: where basis="BF16, 64 GB/s", quantity=attention softmax -> value
3,675  = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity="attention matmuls (scores, values)" -> value
3,453  = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity="MLP projections (gate, up, down)" -> value
2,172  = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity="layer norms (two)" -> value
26,231 = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=whole decoder layer -> value
10,632 = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity=whole decoder layer -> value
15,854 = research/row_price_20261130/row_price.csv :: where basis="BF16, 64 GB/s", quantity=whole decoder layer -> value
0.849  = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=full model -> value
0.341  = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity=full model -> value
0.512  = research/row_price_20261130/row_price.csv :: where basis="BF16, 64 GB/s", quantity=full model -> value
-->

- **The attention softmax is the largest single item on every basis**, but under half on the balanced system.
- **Its time follows memory bandwidth, not precision**: the same at NF4 and BF16 on 64 GB/s, and 1.98 times
  that at 32 GB/s. The compiler nevertheless labels the kernel compute-bound. Why is not explained by the
  saved reports; it is the first question for the compiler's author on thread 1.
- **At 4-bit and 32 GB/s the weight layers are not free per row**: MLP and q/k/v/o projections are 17.5% of
  the row price there (6.1% at 64 GB/s).
- Row price scales with context length (these compiles use a 1,024-token prefix).
- **Size of the lever** at NF4, 32 GB/s, baseline decoder, acceptance held fixed: removing the softmax's
  per-row cost gives 3.529x at 24 rows (from 3.362x); removing every per-row cost gives 3.737x at 24 rows
  and 4.012x at 64 rows.

<!-- checks
s32: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=attention softmax -> value
s64: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 64 GB/s", quantity=attention softmax -> value
1.98 = calc :: s32 / s64
m32: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity="MLP projections (gate, up, down)" -> value
p32: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity="q, k, v, o projections" -> value
l32: _ = research/row_price_20261130/row_price.csv :: where basis="NF4, 32 GB/s", quantity=whole decoder layer -> value
17.5% = calc :: 100 * (m32 + p32) / l32
3.529x = research/row_price_20261130/levers.csv :: where rows=24, case=softmax per-row cost removed -> speedup
3.362x = research/row_price_20261130/levers.csv :: where rows=24, case=as priced today -> speedup
3.737x = research/row_price_20261130/levers.csv :: where rows=24, case=every per-row cost removed -> speedup
4.012x = research/row_price_20261130/levers.csv :: where rows=64, case=every per-row cost removed -> speedup
-->

### A11. Why accepted paths stop (oracle replay, EAGLE-3, NF4 target, 12 questions)

Source: [eagle_branch_analysis report](deliverables/eagle_branch_analysis_20261014/report.md), table at line 74.

| Why the accepted path stopped | 60 rows, depth 5, width 10 | 24 rows, depth 5, width 6 |
|---|---:|---:|
| Matched all the way to maximum depth | 33% | 25% |
| Right token was drafted but cut by the row budget | 29% | 38% |
| Right token not in the drafter's top-K | 25% | 31% |
| Leaf never expanded (outside the beam) | 10% | 4% |
| Answer ended | 2% | 3% |

Only about a quarter of stops at 60 rows are the drafter not knowing the token. The rest
are depth, selection and beam limits. Yet tokens per round taper: DFlash + DDTree at NF4
goes 4.42 (24 rows), 4.50 (32), 4.77 (64), 4.94 (96). Typical acceptance lifts the
64-row EAGLE-3 yield from 5.72 to 6.80 at BF16 (+19%), with quality unproven (A9).

### A12. What a perfect row selector would commit; what typical acceptance buys (re-scored 2026-11-30)

Source: [research/make_rows_pay_20261130/README.md](research/make_rows_pay_20261130/README.md).
"Perfect selection" is an oracle: the ceiling for any exact rule on the same drafter output.

- **DFlash + DDTree has a large exact gap.** NF4, 80 prompts, oracle replay: 4.71
  tokens/round at 64 rows today; perfect selection within the saved top-10 lists gives
  6.28 (+34%), within top-32 gives 8.04 (+71%). Priced at NF4/32 GB/s and 64 rows that is
  4.05x and 5.19x, against 3.3x today. In 79% of rounds the right token was in the
  drafter's list but not on a kept path. Cause: DFlash scores block positions independently.
- **A small previous-token scorer recovers little of that gap** (measured offline, 5-fold
  cross-validation, 80 prompts, all settings chosen on validation folds): +2.7% tokens/round
  at 24 rows and +3.8% at 64 rows on the NF4 basis (95% interval at 64 rows: 2.7 to 4.8),
  +2.5% to +3.0% on BF16. That is about 11% of the gap to the top-10 oracle. Speedup at
  NF4/32 GB/s moves from 3.30x to 3.39x before charging the scorer. Caveat: it was trained
  on about 7,000 tokens of text, so a properly trained head may do better (next bullet).
- **EAGLE-3 is near its ceiling.** Perfect selection on the saved pools adds +6.5% tokens
  at 64 rows and depth 5, +10.6% at depth 7, +12.9% at depth 9 (NF4 basis, 12 questions).
  At NF4/32 GB/s that is at most 3.21x. With selection fixed, paths stop on the drafter:
  maximum depth, nodes it never expanded, tokens outside its top 10.
- **Typical acceptance** (measured, live runs, 48 questions, same trees) adds +12% to +26%
  at every tree size including chains, with 7 to 10% of output tokens differing from the
  target's argmax. It does not change the taper from 32 to 64 rows (+9% under both rules),
  and 16 rows with typical acceptance match 64 rows with greedy.
- No saved run recorded the target's probability per verified node, so new acceptance
  rules cannot yet be scored offline.

- **Published trees that condition on the path report much more than our small scorer** (papers read beyond
  the abstract on 2026-12-01, each recorded number confirmed by a second reader; BF16 targets on GPUs, Qwen
  models, none quantized). DForkTree: +15.1% throughput over DDTree on a 4B target and +11.0% on a 9B target,
  with a training-free path prior built from 100K target responses; its own ablation at 64 nodes credits the
  path prior with 7.6% of throughput. DominoTree: +15.77% (4B, tree budget 32) and +20.44% (8B, budget 128),
  with a different drafter. These are whole-system comparisons, so the part due to path conditioning alone
  is smaller than the headline. Still, "+3 to +4%" describes a scorer trained on a few thousand tokens, not
  the technique, and plain DDTree is no longer the strongest published tree. Card H06.

<!-- checks
4.71 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=ddtree_64 -> tokens_per_round
6.28 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=perfect_top10 -> tokens_per_round
+34% = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=perfect_top10 -> vs_ddtree_64_pct
8.04 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=perfect_top32 -> tokens_per_round
+71% = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=perfect_top32 -> vs_ddtree_64_pct
79% = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=ddtree_64 -> cut_by_rows_pct
+2.7% = research/make_rows_pay_20261130/rerank_results.csv :: where basis=nf4, variant=prev1, rows=24 -> gain_pct
+3.8% = research/make_rows_pay_20261130/rerank_results.csv :: where basis=nf4, variant=prev1, rows=64 -> gain_pct
3.30x = research/make_rows_pay_20261130/rerank_results.csv :: where basis=nf4, variant=baseline, rows=24 -> speedup NF4, 32 GB/s
3.39x = research/make_rows_pay_20261130/rerank_results.csv :: where basis=nf4, variant=prev1, rows=24 -> speedup NF4, 32 GB/s
+6.5% = research/make_rows_pay_20261130/selector_bound.csv :: where basis=nf4, depth=5 -> gain_pct
+10.6% = research/make_rows_pay_20261130/selector_bound.csv :: where basis=nf4, depth=7 -> gain_pct
+12.9% = research/make_rows_pay_20261130/selector_bound.csv :: where basis=nf4, depth=9 -> gain_pct
3.21x = research/make_rows_pay_20261130/selector_bound.csv :: where basis=nf4, depth=7 -> speedup_perfect_32
15.1% = lab/papers/dforktree.md :: "+15.1% over DDTree (Qwen3.5-4B)"
11.0% = lab/papers/dforktree.md :: "+11.0% over DDTree"
7.6% = lab/papers/dforktree.md :: "adds 7.6% in throughput"
15.77% = lab/papers/dominotree.md :: "+15.77% vs DDTree"
20.44% = lab/papers/dominotree.md :: "+20.44% vs DDTree"
-->

### A13. Spare verifier rows and shared FFNs on five prompts (2026-11-30)

Five MT-Bench first turns (86, 96, 106, 116, 126), up to 160 tokens, Llama-3.1-8B-Instruct, Sphinx mixed quantization and the November 32 GB/s cost basis. The original 24-row DFlash decoder projects to 22.92 tokens/s on this subset.

- **Staged forks, oracle replay and projection.** Four branch expansions after eight target layers raise 4.46 to 4.75 tokens/round. The split passes project to 18.60 tokens/s before pricing the selector or extra drafting. Selecting the best re-anchored DFlash extension in hindsight with full features reaches 6.86 tokens/round. A fixed 64-row staged pass needs 7.23 for the requested 20% gain.
- **FFN repair, measured quality and projected throughput.** Reusing half-width weights on two views of each token (48 FFN rows, 24 attention rows) reduces projected round time. A folded repair in 26 layers gives 29.77 tokens/s (+29.9%) against its own generated output, with 59.5% teacher-forced top-1 agreement. A matched single-view repair gives 32.06 tokens/s and 60.9% agreement. Both lose answer quality, including circular language-model explanations and no median implementation. The paired FFN alone takes 0.175 vs 0.282 ms for full width in a dense BF16 A100 microbenchmark. End-to-end GPU speed is unmeasured.

<!-- checks
22.92 = research/row_pilots_20261130/summary.json :: baseline.tokens_s
4.75 = research/row_pilots_20261130/summary.json :: fork.tokens_round
18.60 = research/row_pilots_20261130/summary.json :: fork.dynamic_staged_tokens_s_excluding_proposal
7.23 = research/row_pilots_20261130/summary.json :: fork.fixed64_tokens_needed
6.86 = research/row_pilots_20261130/fork_oracle.json :: summary.oracle_anchor_full_features.tokens_per_round
29.77 = research/row_pilots_20261130/summary.json :: ffn.paired_26.tokens_s
59.5% = research/row_pilots_20261130/summary.json :: ffn.paired_26.agreement * 100
32.06 = research/row_pilots_20261130/summary.json :: ffn.half_26.tokens_s
60.9% = research/row_pilots_20261130/summary.json :: ffn.half_26.agreement * 100
0.175 = research/row_pilots_20261130/summary.json :: bf16_gpu_median_mlp_ms.paired
0.282 = research/row_pilots_20261130/summary.json :: bf16_gpu_median_mlp_ms.original
-->

[Methods, controls, outputs, cost and limitations](research/row_pilots_20261130/README.md)

### A14. Layer removal, accuracy repair and live DFlash trees (2026-11-30)

Five new MT-Bench first turns (89, 97, 107, 119, 127), balanced November NF4/32 GB/s basis. The A100 supplied live 24-row tree commit counts, KV updates and text. Voyager supplied Sphinx latency. Rates compare equal token counts per question, up to 160; quality uses answers up to 384 tokens. The full live target passed 4/5 task checks, and matched sequential greedy text on 1/5.

- **Pre-verification tree selection (oracle replay).** Adding retrieved joint rank patterns to DFlash saved zero rounds at both 24 and 64 rows.
- **Depth recovery (measured quality + projection).** Replacing eight consecutive layers with a rank-64 repair raised teacher-forced agreement from 57.0% to 66.8%. The live protected-opening variant gave +0.7% throughput and passed 1/5. Protecting the opening with eight dispersed repairs gave −12.3% and 1/5.
- **All attention retained (measured quality + projection).** Omitting thirteen FFNs gave +22.0% matched-prefix throughput and 0/5 rubric passes. Folding a fitted FFN correction into the existing attention output weights raised teacher-forced agreement from 40.9% to 47.2%, gave +4.0% throughput and again passed 0/5. Neither speed qualifies at comparable quality.

<!-- checks
57.0% = research/sphinx_quality_20261130/summary.json :: modes.block_skip.agreement * 100
66.8% = research/sphinx_quality_20261130/summary.json :: modes.block_repair.agreement * 100
40.9% = research/sphinx_quality_20261130/summary.json :: modes.attention_skip.agreement * 100
47.2% = research/sphinx_quality_20261130/summary.json :: modes.attention_fold.agreement * 100
a14s: _ = research/sphinx_quality_20261130/summary.json :: modes.attention_skip.matched_speedup
+22.0% = calc :: 100 * (a14s - 1)
a14f: _ = research/sphinx_quality_20261130/summary.json :: modes.attention_fold.matched_speedup
+4.0% = calc :: 100 * (a14f - 1)
a14o: _ = research/sphinx_quality_20261130/summary.json :: modes.live_block_opening.matched_speedup
+0.7% = calc :: 100 * (a14o - 1)
-->

[Full methods, outputs, matching and spend](research/sphinx_quality_20261130/README.md)

### A15. Layer contributions and shallow target-assisted drafting (2026-11-30)

Five A14 prompts, 633 reproduced sequential NF4 decisions. On the ordinary 24-row tree the median depth after which the target readout kept the final winner was 27/32 on accepted edges and 31/32 on corrections. At 113 positions with intact prefix KV, halving the last FFN produced the largest mean final-distribution KL (0.090 nats). Halving layer 28 attention produced the smallest (0.013) and still flipped six decisions. These interventions measure local sensitivity.

- **Target prefix for branching.** Scoring a first wave of 24 candidate parents with two or four target blocks and filling to 64 rows took 135 replay rounds in both cases, equal to the embedding-only head. Ordinary 64 rows took 132. The validation-selected assisted policy used two layers and 32 total rows, projecting to 22.03 tokens/s versus the tuned baseline's 23.55. Scaling the five already-computed DFlash feature taps individually also gave no validation-selected gain on test.
- **Privileged-score diagnostic.** The full-depth teacher ranked branch continuations well enough for 110 rounds at 32 rows. If those scores were available before verification at zero extra cost, that would yield 28.60 tokens/s (+21.5%). Only 2.45 ms/round of added work fits the +20% target at that yield. Actually running the dependent teacher wave projects to 17.08 tokens/s.
- **Idealized pruning.** Knowing the committed path in advance and narrowing the ordinary 64-row tree immediately gives 26.67 tokens/s, +13.3% over tuned 24. A perfect selector of a common exit depth with the ordinary output head on the 24-row tree gives +4.7% with free KV recovery.

<!-- checks
633 = research/layer_contribution_20261130/summary.json :: causal.sequential_archive_matches
27 = research/layer_contribution_20261130/summary.json :: causal.edges.accepted.median_stable_depth
31 = research/layer_contribution_20261130/summary.json :: causal.edges.boundary.median_stable_depth
113 = research/layer_contribution_20261130/summary.json :: causal.interventions.all.cases
0.090 = research/layer_contribution_20261130/summary.json :: causal.interventions.all.mean_kl.ffn_31
0.013 = research/layer_contribution_20261130/summary.json :: causal.interventions.all.mean_kl.attn_27
135 = research/layer_contribution_20261130/summary.json :: branch.test.policies["2_0.5_64"].rounds
135 = research/layer_contribution_20261130/summary.json :: branch.test.policies["4_0.5_64"].rounds
132 = research/layer_contribution_20261130/summary.json :: branch.test.plain.64.rounds
22.03 = research/layer_contribution_20261130/summary.json :: branch.test.policies["2_0.5_32"].tok_s
23.55 = research/layer_contribution_20261130/summary.json :: branch.test.plain.24.tok_s
110 = research/layer_contribution_20261130/summary.json :: branch.test.policies["32_1.0_32"].rounds
28.60 = research/layer_contribution_20261130/summary.json :: branch.teacher_at_draft_time.test.32.tok_s_if_teacher_free_before_verification
2.45 = research/layer_contribution_20261130/summary.json :: branch.teacher_at_draft_time.test.32.extra_ms_available_at_target_rate
17.08 = research/layer_contribution_20261130/summary.json :: branch.test.policies["32_1.0_32"].tok_s
26.67 = research/layer_contribution_20261130/summary.json :: compaction.64.perfect_compaction_tok_s_by_full_width_layers.0
-->

[Methods, trajectories, branch controls and hardware projections](research/layer_contribution_20261130/README.md)

### A16. What a round's work is made of, per token and per pass (2026-12-01)

Measured on an A100 (teacher-forced on the target's saved answers; 8 validation and 24 test prompts; test
numbers below unless marked) and priced as projections on the balanced basis. Cards H13, H15, H01.

- **Where the round goes.** FFN weight streams are 96.96 ms of the 194.80 ms round (49.8%), the attention
  side 57.48 ms, the output head and the rest 8.88 ms, the drafter 31.48 ms. The weights of target and
  drafter would stream in 147.96 ms, so a round runs 24.05% above an ideal weight stream: 17.25% of it in
  kernels that read no weights, the rest in weight-reading kernels running past their stream; the attention
  kernels that walk the key axis are 32.07 ms (B8).
- **Under a per-token oracle one token needs about half of each FFN; twelve tokens' halves cover nearly all
  of it.** Keeping each token's most useful half of every layer's neurons (an oracle that needs the whole FFN
  to choose; teacher-forced, no quality score) moves the output 1.15 times as far as re-evaluating the
  unchanged model does. The
  halves differ by token: two rows of a pass need 71.04% of the neurons between them and twelve need 99.36%
  (validation). Activation quantization makes 16.9% of layer weights skippable with no error for one row
  and 0.26% for twelve. For this target, per-token neuron sparsity and speculation therefore compete for the
  same weight stream.
- **No training-free rule that chooses before the fetch is safe.** At half the neurons the best rule that
  does not need the whole FFN is 3.68 times the re-evaluation divergence; a set chosen from earlier tokens is
  8.43 times. Trained neuron predictors were not tried.
- **The quantized target is bit-reproducible or not reproducible.** One decode step repeated alone was
  identical 828 times of 828. As 32 identical rows it changed 6.16% of choices (bfloat16 intermediates; none
  of 160 with float32 intermediates). Twelve tokens in one pass changed 7.03%, at a divergence of 0.0481
  nats, against 0.1120 nats between the quantized and the unquantized target. Removing a tenth of the
  neurons, one FFN, or the attention output of four late layers lands on the same level. Choices with a
  top-two margin above 2 logits did not change (1 of 4,255).

<!-- checks
96.96 = research/weight_sparse_verify_20261201/anatomy.json :: ffn_ms_per_round
194.80 = research/weight_sparse_verify_20261201/anatomy.json :: baseline_round_ms
49.8% = research/weight_sparse_verify_20261201/anatomy.json :: ffn_share_of_round_pct
57.48 = research/weight_sparse_verify_20261201/anatomy.json :: attention_side_ms_per_round
8.88 = research/weight_sparse_verify_20261201/anatomy.json :: head_and_rest_ms ~ 0.005
31.48 = research/weight_sparse_verify_20261201/anatomy.json :: draft_ms ~ 0.005
147.96 = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.weight_stream_ms ~ 0.005
24.05% = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.above_weight_stream_pct
17.25% = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.time_in_other_kernels_pct
32.07 = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.key_axis_kernels_ms ~ 0.005
1.15 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=oracle@0.5 -> kl_over_packing_kl ~ 0.005
71.04% = research/weight_sparse_verify_20261201/union.csv :: where variant=oracle@0.5 -> neurons_needed_by_2_rows_pct
99.36% = research/weight_sparse_verify_20261201/union.csv :: where variant=oracle@0.5 -> neurons_needed_by_12_rows_pct
16.9% = research/weight_sparse_verify_20261201/summary.json :: skippable_weight_share.test["1"] * 100 ~ 0.05
0.26% = research/weight_sparse_verify_20261201/summary.json :: skippable_weight_share.test["12"] * 100 ~ 0.005
3.68 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=lr_u@0.5 -> kl_over_packing_kl ~ 0.005
8.43 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=prefix_all@0.5 -> kl_over_packing_kl ~ 0.005
828 = research/weight_sparse_verify_20261201/noise.json :: test.same_step_again.alone.steps
a16s: _ = research/weight_sparse_verify_20261201/noise.json :: test.same_step_again.batched.same_choice_as_sequential
6.16% = calc :: 100 * (1 - a16s) ~ 0.005
160 = research/exact_tree_verify_20261201/summary.json :: repeated_steps.fp32_batched.steps
7.03% = research/weight_sparse_verify_20261201/noise.json :: test.packing_flips_pct
0.0481 = research/weight_sparse_verify_20261201/noise.json :: test.packing_mean_kl_nats ~ 0.00005
0.1120 = research/weight_sparse_verify_20261201/noise.json :: test.bf16_mean_kl_nats ~ 0.00005
m4: _ = research/weight_sparse_verify_20261201/noise.json :: test.packing_flips_by_sequential_margin[4].positions
m5: _ = research/weight_sparse_verify_20261201/noise.json :: test.packing_flips_by_sequential_margin[5].positions
4,255 = calc :: m4 + m5
-->

[Methods, tables and limits](research/weight_sparse_verify_20261201/README.md) ·
[exactness study](research/exact_tree_verify_20261201/README.md)

### A17. The target's linear inputs: 16 levels against 6 bits (2026-12-01)

Same NF4 weights under three rules for activations; Llama-3.1-8B-Instruct with the frozen DFlash drafter;
40 test prompts unless stated, paired; the follow-up on drafter misses is a second look at them (validation
tier). Tokens are an oracle replay against each target's own answer, times are projections (NF4, 32 GB/s,
Voyager `db08440`; 64 GB/s not compiled), the probes run in the bfloat16 GPU simulation.

- **What the reference target is.** Its linear layers read their inputs through the 16-level table
  (`mxlut4_int6_e5m3_attn_head_int6`); only attention operands and the head input are 6-bit. The drafter's
  linear layers read 6-bit inputs.
- **At balance six-bit linear inputs are nearly free.** +0.42 ms on the 163.32 ms 24-row pass, +0.017 ms on the plain step.
- **They do not buy a resolvable speedup.** Tokens per round at 24 rows +1.10% (-1.83 to +4.28); tokens/s
  +0.88% (-2.05 to +4.05); today's live decoder reads -1.91% (-4.28 to +0.64). On the same prompts the BF16
  pair is +3.84% (+0.64 to +7.24) above the quantized pair, so on point estimates 6-bit inputs recover about
  29% of that gap; the intervals cannot exclude more.
- **They make the target quieter (in the bfloat16 simulation) and closer to the original.** A decode step repeated as 32 identical rows
  changes its choice 6.24% of the time under 16-level inputs and 2.37% under 6-bit inputs (0.64% with no
  activation quantization, 16 prompts). Mean divergence from the unquantized target falls from 0.0967 to
  0.0565 nats (0.0432 with no activation quantization, 16 prompts: an upper bound on the weights' share).
- **The drafter's own quantization costs little.** Unquantizing its layers: +0.31% tokens per
  round at 24 rows (-0.51 to +1.19).
- **The drafter misses where the quantized target departs from the original model.** The quantized target
  chooses differently from the unquantized one at 10.37% of decisions, mostly close calls (79.07% have a
  top-two margin under 1 logit). There the drafter's first-slot top-1 is right 39.45% of the time, against
  86.41% elsewhere. Promoting the true token at those decisions only is worth +6.75% tokens per round at
  24 rows (+5.63 to +7.87, a ceiling for a drafter adapted to the quantized target; card H19); promoting at
  as many other decisions where the drafter was wrong gives +5.69%, so the departures concentrate misses
  rather than carry more valuable ones.

<!-- checks
+0.42 = research/target_input_bits_20261201/cost.json :: by_rows["24"].added_ms ~ 0.005
163.32 = research/target_input_bits_20261201/cost.json :: by_rows["24"].pass_ms_reference ~ 0.005
+0.017 = research/target_input_bits_20261201/cost.json :: by_rows["1"].added_ms ~ 0.0005
+1.10% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_round_gain_pct
-1.83 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.gain_lo95
+4.28 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.gain_hi95
+0.88% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_s_gain_pct
-2.05 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_s_gain_lo95
+4.05 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_s_gain_hi95
6.24% = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.batched_flip_pct
2.37% = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.batched_flip_pct
0.64% = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.noise.T2.batched_flip_pct
0.0967 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.mean_kl_to_bf16 ~ 0.00005
0.0565 = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.mean_kl_to_bf16 ~ 0.00005
0.0432 = research/target_input_bits_20261201/summary.json :: by_set.ids_ending_0_or_5.noise.T2.mean_kl_to_bf16 ~ 0.00005
+0.31% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.tokens_per_round_gain_pct
-0.51 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.gain_lo95
+1.19 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.gain_hi95
-1.91% = research/target_input_bits_20261201/summary.json :: by_set.test40.live_decoder.T1.gain_over_T0_pct
-4.28 = research/target_input_bits_20261201/summary.json :: by_set.test40.live_decoder.T1.lo95
+0.64 = research/target_input_bits_20261201/summary.json :: by_set.test40.live_decoder.T1.hi95
+3.84% = research/target_input_bits_20261201/gap_same_prompts.json :: by_set.test40["24"].bf16_over_nf4_pct
+7.24 = research/target_input_bits_20261201/gap_same_prompts.json :: by_set.test40["24"].hi95
gb: _ = research/target_input_bits_20261201/gap_same_prompts.json :: by_set.test40["24"].bf16_over_nf4_pct
t1: _ = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T1_D0_24.tokens_per_round_gain_pct
29% = calc :: 100 * t1 / gb ~ 0.6
+5.69% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> control_miss_gain_pct_24
10.37% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> targets_differ_pct
79.07% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> margin_under_one_where_differ_pct
39.45% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> first_slot_hit_where_targets_differ_pct
86.41% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> first_slot_hit_where_targets_agree_pct
+6.75% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_pct_24
+5.63 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_lo95_24
+7.87 = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_hi95_24
-->

[Methods, tables and limits](research/target_input_bits_20261201/README.md)

### A18. Two more targets: Qwen3-8B and Qwen3-4B (2026-12-09)

NF4/INT6 target and drafters, 32 GB/s, 64x64; 16 MT-Bench first turns, 160 tokens, thinking off; oracle replay joined to
projections. DFlash + DDTree at 24 rows; EAGLE-3 at the best of six shapes tuned on Llama. 95% intervals over prompts.

| Target | DFlash + DDTree | Tokens/s | EAGLE-3 | DFlash ahead by |
|---|---:|---:|---:|---:|
| Llama-3.1-8B | 3.36x [3.02, 3.79] | 22.71 | 3.07x | 9.5% |
| Qwen3-8B | 2.97x [2.54, 3.58] | 19.53 | 1.98x | 50.0% [33.7, 73.4] |
| Qwen3-4B | 2.79x [2.40, 3.40] | 29.89 | 2.01x | 39.0% [29.4, 53.6] |

DFlash + DDTree stays the best method on both. Its speedup against Llama's, paired by prompt, is -11.7% on 8B [-21.8, +0.8]
and -17.1% on 4B [-25.9, -4.3]. EAGLE-3's gap is about the AngelSlim checkpoints: other published EAGLE-3 drafters for
Qwen3-8B do far better. Source: [research/family_sweep_20261209](research/family_sweep_20261209/README.md), card H31.

<!-- checks
3.36x = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> dflash_speedup
3.02 = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> dflash_lo95
3.79 = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> dflash_hi95
22.71 = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> dflash_tok_s
3.07x = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> eagle_speedup
9.5% = research/family_sweep_20261209/headline.csv :: where model=Llama-3.1-8B -> dflash_lead_pct
2.97x = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> dflash_speedup
2.54 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> dflash_lo95
3.58 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> dflash_hi95
19.53 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> dflash_tok_s
1.98x = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> eagle_speedup
50.0% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> dflash_lead_pct
33.7 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> lead_lo95
73.4 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> lead_hi95
2.79x = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> dflash_speedup
2.40 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> dflash_lo95
3.40 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> dflash_hi95
29.89 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> dflash_tok_s
2.01x = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> eagle_speedup
39.0% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> dflash_lead_pct
29.4 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> lead_lo95
53.6 = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> lead_hi95
-11.7% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-8B -> speedup_vs_llama_pct
-17.1% = research/family_sweep_20261209/headline.csv :: where model=Qwen3-4B -> speedup_vs_llama_pct
-->

## B. Open questions that can change section A

| # | Question | Why it matters | Where |
|---|---|---|---|
| B1 | What is the real MVU weight feed rate at N=1? The compiler prices it at the DRAM rate (128 NF4 weights/cycle); the HLS source shows one 32-byte channel (64/cycle). | If N=1 is really slower, the NF4 plain baseline rises and the step in A1 shrinks. Every NF4 speedup depends on it. Sized on 2026-12-09: with a 64-lane unit the plain NF4 step at 64 GB/s compiles to 133.18 ms, not 77.61, and the 24-row decoder reads 3.51x, not 2.05x, at the same tokens/s ([family sweep](research/family_sweep_20261209/README.md)). | [diagnosis_2026-10-28.md](deliverables/dse_framing_20261027/diagnosis_2026-10-28.md) |
| B2 | Live quantized tree verification is not exact in the GPU simulation. Two causes were separated on 2026-12-01, each by its own control: attention values are likely scaled across the rows of a pass in blocks of 64 keys (twelve consecutive tokens in one float32 pass change 11.51% of choices on 4 prompts; the rate for a packed tree pass was not measured), and bfloat16 results depend on the call's shape, which changes 6.10% of choices even for 32 identical rows; a float32 residual is unexplained. A row-local decoder that makes one target call per tree row matched sequential text on 5 of 5 prompts and committed the oracle replay's 633 tokens in 138 rounds. Most of the batch-shape effect is the target's 16-level linear inputs: with 6-bit inputs the share of repeated steps that change falls from 6.24% to 2.37% (A17). Open: does the chip scale a row's tail of keys per row, is each row's arithmetic independent of the pass, and does an array row equal the one-row MVU step (card H17)? | The DFlash + DDTree NF4 numbers in A3 are oracle projections. Their acceptance is reached by a working decoder, but at one target call per row; no decoder that verifies a round in one pass, the cost they charge, has been shown exact (the packed decoder matched 1 of 5). | [exactness study](research/exact_tree_verify_20261201/README.md) |
| B3 | Costs leave out the controller, tree building, KV-cache gather and other state work. | About 12.3 ms/round charged to DFlash alone would tie EAGLE-3. | [OUTLINE.md](research/outline_20261116/OUTLINE.md) section 6 |
| B4 | Small samples: 16 prompts, 160 tokens, first turns, shapes chosen in-sample. | Differences of a few percent between methods are not established. | A3 sources |
| B5 | INT8 acceptance is borrowed from BF16; NF4 typical acceptance is estimated. | The INT8 near-tie in A4 is unconfirmed. | A3 sources |
| B6 | Peak memory and energy are not covered. | The latency ranking may not be the deployment ranking. | [OUTLINE.md](research/outline_20261116/OUTLINE.md) section 7 |
| B7 | Other targets: answered for two on 2026-12-09 (A18). Open: a target that is not Llama or Qwen3, more than 16 prompts, and whether quantization and speculation stack on Qwen3 (no BF16 tree pass compiled). EAGLE-3 there rests on one third-party checkpoint per model; DeepSeek's `eagle3_*_ttt7` drafters are untried. | Says how general the speedups and the DFlash lead are. | [family sweep](research/family_sweep_20261209/README.md) |
| B8 | On NF4 at 32 GB/s (DFlash + DDTree; projection; the smaller cache is hypothetical), attention is compiled over 2,048 cache slots at the 1,024-token prefix. At 1,152 slots the baseline round is 181.97 ms instead of 194.80, the plain step 139.28 ms instead of 148.02, and the row price 0.6179 ms instead of 0.8465 (straight-line fit over 8, 24, 32 and 64 rows). Does the chip walk the capacity or the filled length (card H16)? The per-pass re-encoding of the whole value cache comes from the repo's flat tree graph; the compiler's own split-cache graph removes it but prices the 24-row pass 15.70 ms higher, so the flat graph is the cheaper export for trees. | On that basis the round, the plain step and the 24-row pass would fall 6% to 7%, the 64-row pass 11% and the row price about 27%; the speedup over plain barely moves (3.387x against 3.362x). Other precisions, 64 GB/s and other methods were not compiled. | [attention_slots](research/attention_slots_20261201/README.md) |
| B9 | Should the reference target read 6-bit linear inputs, as the drafter does? On NF4 at 32 GB/s the compiled cost is +0.42 ms per 24-row pass; in the bfloat16 simulation flips under re-evaluation fall by 62.0%, and the distance to the unquantized target falls by 41.6%; the tokens/s change is unresolved and the live decoder reads -1.91% (card H18, A17). | Every NF4 acceptance number in section A is for the 16-level target. A re-based target needs new references for the 80 prompts and a quality score. | [target_input_bits](research/target_input_bits_20261201/README.md) |

<!-- checks
181.97 = research/attention_slots_20261201/summary.json :: by_cache["1152"].baseline_16_prompts.round_ms ~ 0.005
194.80 = research/attention_slots_20261201/summary.json :: by_cache["2048"].baseline_16_prompts.round_ms ~ 0.005
139.28 = research/attention_slots_20261201/summary.json :: by_cache["1152"].plain_ms ~ 0.006
148.02 = research/attention_slots_20261201/summary.json :: by_cache["2048"].plain_ms ~ 0.005
0.6179 = research/attention_slots_20261201/summary.json :: by_cache["1152"].ms_per_extra_row_fit_8_24_32_64
0.8465 = research/attention_slots_20261201/summary.json :: by_cache["2048"].ms_per_extra_row_fit_8_24_32_64
11% = research/attention_slots_20261201/summary.json :: by_cache["1152"].reduction_pct.verify_64_rows ~ 0.5
27% = research/attention_slots_20261201/summary.json :: by_cache["1152"].reduction_pct.row_price_fit ~ 0.5
3.387x = research/attention_slots_20261201/summary.json :: by_cache["1152"].baseline_16_prompts.speedup_over_plain
3.362x = research/attention_slots_20261201/summary.json :: by_cache["2048"].baseline_16_prompts.speedup_over_plain
15.70 = research/attention_slots_20261201/split.csv :: where rows=24 -> split_minus_flat_ms ~ 0.005
6.10% = research/exact_tree_verify_20261201/summary.json :: repeated_steps.bf16_batched.changed_choice_pct ~ 0.005
5 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_row_local_one_at_a_time.same_as_sequential
11.51% = research/exact_tree_verify_20261201/summary.json :: repeated_steps.fp32_windows.changed_choice_pct ~ 0.005
633 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_row_local_one_at_a_time.emitted_tokens
138 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_row_local_one_at_a_time.rounds
6.24% = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T0.batched_flip_pct
2.37% = research/target_input_bits_20261201/summary.json :: by_set.test40.noise.T1.batched_flip_pct
+0.42 = research/target_input_bits_20261201/cost.json :: by_rows["24"].added_ms ~ 0.005
62.0% = research/target_input_bits_20261201/summary.json :: by_set.test40.flip_share_reduction_pct
41.6% = research/target_input_bits_20261201/summary.json :: by_set.test40.kl_to_bf16_reduction_pct
-->

## C. Negative results (do not retry without a new idea)

| Tried | Result | Source |
|---|---|---|
| Trees past 64 rows | Cliff: 96 rows loses 25% at NF4/64 | A6 |
| Deeper EAGLE trees | Depth 9: +2.2% tokens, -9.6% throughput | [OUTLINE.md](research/outline_20261116/OUTLINE.md) section 5 |
| Copied / lookup spans in spare rows | 424 to 422 rounds, throughput falls | [spare_rows](research2/specmquant_20260929/experiments/spare_rows/README.md) |
| Forecasting future tokens (endpoint grid, shared-target bank) | 2.20 and about 1.3 useful tokens/round vs 3.567 for frozen DFlash | [future_features](research2/specmquant_20260929/experiments/future_features/README.md) |
| Precision-diverse branches, commit-time KV refinement | No gain over the selected baseline | [OUTLINE.md](research/outline_20261116/OUTLINE.md) section 5 |
| Smarter DDTree rules (calibrated, per-round size) | Within +/-0.5% of plain DDTree; a static tree is worse | [dflash_ddtree_opt](research/dflash_ddtree_opt_20261112/README.md) |
| 32k draft vocabulary | Acceptance falls 11-14%, saves at most about 4% of round time | same, line 174 |
| Preparing the next draft before the correction token is known, as built: forecast rows, and reusing a block's leftover positions until they run out | 3 preselected outcomes cover 5.6% of rounds; a reused round commits 1.693 tokens (the free token included) against 3.641 needed. Llama-3.1-8B-Instruct with DFlash, NF4/INT6, 32 GB/s, all 80 first turns; oracle replay priced by projection. Overlapped drafting not tested | [draft_economy](research/draft_economy_20261201/README.md) |
| Frequency shortlist for the drafter's output head (16,000 tokens plus tokens already committed; table counted on 64 prompts' draft lists) | -9.42% tokens per round, more than the head time saved. Same basis; the corpus-ranked vocabulary of FR-Spec not tested | same |
| Thin drafter FFN (gate-chosen half) plus a previewed output head | +4.43% tokens/s (+3.09 to +5.95) on the 16 test prompts with ids ending 2 or 6, a second look after a change (validation tier): point estimate under the 5% line, interval across it; selection and fetch work not charged; needs two fetch features the chip lacks. Same basis, oracle replay, projection, hypothetical hardware; stays on card H10 | same |
| Conditioned draft blocks in idle drafter rows, hypotheses from the previous block's list | Its top 3 holds the true first token 38.1% of the time: at most +3.90% tokens per round, +1.03% priced. With the true token always known the ceiling is +15.18%. Other pre-pass sources untested | [conditional_blocks](research/conditional_blocks_20261201/README.md) |
| Streaming part of each FFN during verification (provisional rounds confirmed later, or a thinned target) | Every schedule loses (best -17.24% on test; hypothetical per-neuron fetch, training-free rules, NF4 at 32 GB/s, 24 test prompts, development result); twelve rows' best halves need 99.36% of the neurons between them (8 validation prompts) | [weight_sparse_verify](research/weight_sparse_verify_20261201/README.md), A16 |
| Unquantizing the drafter's own layers (the ceiling for regrouping its scale blocks or giving it more bits) | +0.31% tokens per round at 24 rows (-0.51 to +1.19), 40 test prompts | [target_input_bits](research/target_input_bits_20261201/README.md), A17 |

<!-- checks
5.6% = research/draft_economy_20261201/forecast.csv :: where pairs=3, rows_per_forecast=4 -> coverage_of_rounds * 100
1.693 = research/draft_economy_20261201/reuse.csv :: where gate_expected_drafts=0.0 -> tokens_per_reused_round
3.641 = research/draft_economy_20261201/replays.json :: reuse.break_even_tokens_in_a_reused_round
-9.42% = research/draft_economy_20261201/shortlist.csv :: where frequent_tokens=16000 -> tokens_per_round_change_pct
+4.43% = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> gain_pct
+3.09 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> gain_lo95
+5.95 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> gain_hi95
38.1% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> hypothesis_hit_rate * 100
+3.90% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> tokens_per_round_gain_pct
+1.03% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> gain_pct_priced
+15.18% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-1 -> tokens_per_round_gain_pct
-17.24% = research/weight_sparse_verify_20261201/summary.json :: h13_best_schedule_scored_on_test.gain_pct
99.36% = research/weight_sparse_verify_20261201/union.csv :: where variant=oracle@0.5 -> neurons_needed_by_12_rows_pct
+0.31% = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.tokens_per_round_gain_pct
-0.51 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.gain_lo95
+1.19 = research/target_input_bits_20261201/summary.json :: by_set.test40.tokens.T0_D1_24.gain_hi95
-->

## D. Prior art that limits what can be claimed

The paper ledger is [lab/LITERATURE.md](lab/LITERATURE.md): one record per paper in `lab/papers/`, with how
far each was read. On 2026-12-01 every arXiv id the repo cites was confirmed against arXiv, the closest
papers were read beyond the abstract with a second reader confirming each recorded number, and dozens of
statements the repo had made about papers turned out not to be in them (each record lists its own). Quote
a paper's number only from its record, and only at depth `read`. The [November 30 survey](deliverables/dse_framing_20261027/related_work_index_2026-10-29.md#november-30-2026-update)
is older than these readings.

What the papers establish, as far as they were read. Long papers were read up to a cut (each record's
Source log says where), so "none" below means "none in the part read".

- **Almost every method keeps one full pass of the target per round.** Published gains come from more
  accepted tokens per pass, or from relaxed acceptance. One exception is ECHO: it runs only the early layers
  each round and the late layers once per buffer of tokens, and argues that the output is unchanged. It is
  measured on GPUs, on checkpoints trained for early exit, without quantization, and its own ablation
  credits the deferral with 12% less run time. LayerSkip makes the same split once per round, also on a
  model trained for it.
- **Trees that condition on the path beat plain DDTree by double digits** on BF16 GPU targets (A12): DForkTree
  and DominoTree. DDTree itself reports BF16 only, with its best budgets far above 64 rows.
- **Several cheaper verifiers are approximations**: sparse attention and FFN channels during verification
  (FLOP counts, no latency), task-dependent skipping of whole blocks (fp16; for example 9.4% of the layers on
  translation), partial KV with periodic full checks, a W8A8 verifier.
- **Tree verification under 4-bit targets has been measured on GPUs.** SpecMQuant reports that tree
  verification eats the gain from 4-bit weights and attributes it to the compute cost of verification.
- **Output equality is not what the field meets even at BF16.** DForkTree reports that about a third of
  outputs match autoregressive decoding token by token for every speculative method it ran; DominoTree
  claims "lossless up to floating-point tie-breaking".
- **Relaxed acceptance has strong baselines and a known cost.** AdaptiveSpec, a probability-ratio rule
  combined with per-step tree shaping, reaches 2.43x against 1.93x for EAGLE-3 on Llama-3.1-8B (GSM8K) at 94%
  of the accuracy. An error-budget rule gains up to 15.26% over strict verification. A study of 12 model
  pairs finds that relaxed rules accept 1.34x as many tokens per round but produce 1.54x longer completions.
- **Trees on edge hardware are a published topic.** Pando treats tree verification as weight-bound up to
  about 64 nodes on edge devices and reports a 16-node tree at 5.27x against a 4.22x chain (Qwen3-8B).
- **Sequoia** is a hardware-aware tree optimizer, so tree sizing that depends on the hardware is not new.
  Its experiments were read only as a summary.

<!-- checks
12% = lab/papers/echo.md :: "12% lower execution time"
9.4% = lab/papers/tss.md :: "9.4% of 32 layers"
2.43x = lab/papers/adaptivespec.md :: "2.43x (tau 4.32, 94% recovery) vs EAGLE-3 1.93x"
1.93x = lab/papers/adaptivespec.md :: "vs EAGLE-3 1.93x"
94% = lab/papers/adaptivespec.md :: "94% recovery"
15.26% = lab/papers/approximate-sd.md :: "+15.26%"
1.34x = lab/papers/length-inflation-study.md :: "1.34x as many tokens per round"
1.54x = lab/papers/length-inflation-study.md :: "1.54x longer completions"
5.27x = lab/papers/pando.md :: "5.27x speedup"
4.22x = lab/papers/pando.md :: "4.22x speedup"
-->

The repo's demonstrated contribution here is the calibrated Sphinx relationship between array fill,
weight precision and memory bandwidth (A2). A new method claim needs a distinct operation or scheduling
decision and a comparison with the closest published baseline on this hardware. Pricing an existing method
can establish when it transfers.

### What a second row role buys on Sphinx (2026-12-01)

The relevant comparison is single-request decoding on the frozen Llama-3.1-8B-Instruct target, NF4/INT6,
32 GB/s, 2 MiB scratchpad and a 1K compiled prefix. A logical token row is an activation vector. For a
projection, verification and auxiliary vectors can be stacked in one matrix multiply when both inputs are
ready and use the same weight tile. Voyager maps physical PE dimensions to channels; a “32 + 32” proposal
does not partition the array into independent model engines. Each row still needs its own positions,
legal attention context, vector operations and state. A result produced later in this pass requires another
wave if a row depends on it. [Voyager §3](https://arxiv.org/html/2509.15205v1#S3.SS1) · [Sphinx configuration](docs/sphinx_hardware_parameters.md)

| Prior work | What carries over | What a Sphinx experiment would have to establish |
|---|---|---|
| [Sequoia](https://arxiv.org/abs/2402.12374), [DFlash](https://arxiv.org/abs/2602.06036), [DDTree](https://arxiv.org/abs/2604.12989) | Hardware-dependent tree sizing, parallel block drafting and a tree from per-position probabilities are established baselines. | Beat tuned DFlash + DDTree on the same prompts. Price the smaller baseline even when a method fills the array. |
| [DForkTree](https://arxiv.org/abs/2611.12356), [DominoTree](https://arxiv.org/abs/2607.08642), [Pando](https://arxiv.org/html/2611.32269v1) | Counts or conditional predictions can concentrate branches. Pando couples pruning to the target's sampling noise and models the edge cost with a roofline. | Compare a published path-aware baseline at matched logical width. Separate greedy decoding from sampling, and a modeled edge gain from quantized live output. |
| [TiDAR](https://arxiv.org/abs/2511.08923), [Woo and Kim](https://arxiv.org/html/2611.35587v1#S4) | TiDAR trains a hybrid backbone for concurrent drafting and checking. Woo and Kim deployed mixed repair/tree rows on a commercial ATOM+ NPU to repair cache placement in the next target call. | On a frozen target, show that a forecast supplies the *actual next root*, or that a repair displaces real Sphinx cache work. In-call repair is already published. |
| [Glimpse](https://arxiv.org/html/2611.39994v1#S5.SS4), [ECHO](https://arxiv.org/abs/2609.17241) | Glimpse spends fewer prefix-KV bytes provisionally and later verifies the tentative chain and a smaller new tree together. ECHO defers late target layers and amortizes their weights across a buffer. | Distinguish KV bytes saved from weight passes saved. Glimpse itself uses a 64×64 edge design. Its modeled speedup versus EAGLE-3 was 1.33× at 2K and 1.74× at 64K. Its default W4A16 linears, BF16 attention and GPU acceptance differ from Sphinx. Charge rollback and show the accepted text. |
| [DeFT](https://proceedings.iclr.cc/paper_files/paper/2025/file/a6df53f082619d02b9fad64a022e5de3-Paper-Conference.pdf), [KIVI](https://arxiv.org/abs/2402.02750) | Reusing shared-prefix KV tiles across queries and quantizing KV along appropriate axes both reduce memory pressure. DeFT reports 1.50× decoding throughput on a fixed 64-query A100 speculative trace versus Radix Attention. | The target must preserve branch visibility and quantization-group membership. Measure cycles for actual score, KV and reduction traffic separately; the compiled Sphinx reference uses floating KV storage. |
| [SpecMQuant](https://arxiv.org/abs/2505.22179) | A low-bit GPU target can favor a hierarchical tree-to-chain verifier. | Price both MVU and matrix paths at two bandwidths. A GPU ranking can reverse when the Sphinx array can ingest weights as fast as DRAM supplies them. |

<!-- checks
1.33 = lab/papers/glimpse.md :: "1.33× at 2K and 1.74× at 64K"
1.74 = lab/papers/glimpse.md :: "1.33× at 2K and 1.74× at 64K"
1.50 = lab/papers/deft.md :: "1.50×"
-->

**Research question.** Which work for a *later* round can be performed during the current frozen target
weight stream, often enough to beat the tuned baseline after pricing extra rows and missed guesses?
A competing explanation is that shared-prefix KV traffic sets the benefit at long contexts while weight
traffic dominates at the reference prefix. Compare the same tree and output across prefix lengths and
weight-feed settings to distinguish them. [Forecast-row break-even calculation](lab/cards/H10_cheaper_drafting.md) ·
[Branch-local quantization control](lab/cards/H01_exact_tree_verification.md) · [Row-cost decomposition](research/row_price_20261130/README.md)

## E. Superseded numbers (do not quote)

| Number | Why it is out |
|---|---|
| Medusa 1.87x at N=32; "knee" N* about 65 or 30; the 0.9x sketch | August basis: Vicuna-7B, pre-calibration compiler, 64-lane MVU fallback, 2.5 MiB scratchpad |
| EAGLE-1 2.63x / 1.56x | Charged 5 drafter passes instead of 4; corrected 2.74x / 1.63x, still August basis |
| EAGLE-3 3.74x / 1.94x (15.0 / 28.2 tok/s) | August basis; use A3 |
| Verify/decode 1.99, N=1 77.4 ms, N=7 137.2 ms | September compiler snapshot `67a0e907`, before RTL calibration |
| Chain SD 1.72x / 1.20x ("llama1b") | Base Llama-3.1-8B, not Instruct; use 2.02x / 1.35x |
| October 13 report headline rows | They are quantized-oracle replay, not BF16 live verification |
| "Mapping accelerator parameters to tree size is unpublished" | Sequoia does it |
| NVFP4 costs on Sphinx (plain 191.66 ms and 24 rows 261.06 ms at 64 GB/s, and every NVFP4 speedup built on them) | The compiler's config also put attention through NVFP4, so each pass rescaled the whole KV cache. With NVFP4 on linear layers only: 85.18 and 143.28 ms ([family sweep](research/family_sweep_20261209/README.md)) |
| Local EAGLE-1 3.119 tokens/step | Local implementation matched official output on 4 of 40 turns |

History with full context: [docs/history/CLAUDE_2026-08-16.md](docs/history/CLAUDE_2026-08-16.md) and the
[49-family experiment ledger](deliverables/research_map_20261027/experiment_ledger.md) (through October).

## F. Where the headroom is (arithmetic on A5, derived 2026-11-30, not an experiment)

`speedup = tokens per round x plain ms / (verify ms + draft ms)`, DFlash + DDTree rows of A5.

| Change one term | NF4, 32 GB/s (balanced) | NF4, 64 GB/s (above balance) |
|---|---:|---:|
| As measured | 3.36x | 2.06x |
| Acceptance +10% | 3.70x | 2.27x |
| Drafting free | 4.01x | 2.46x |
| Verification at the plain-decode price | 3.65x | 3.39x |

On the balanced system the three levers are of similar size, and drafting is the largest.
Above balance, verification dominates; that gap is the imbalance itself, and it closes by
restoring balance (a faster array feed, or a precision that matches the bandwidth), not by
tuning the decoder. Ideas that only pay above balance (skipping low-yield rounds, trading
weight count for bits) give little on the balanced system.

<!-- checks
ft: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> tokens_per_step
fp: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
fv: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> verify_ms
fs: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> step_ms
3.36x = calc :: ft * fp / fs
3.70x = calc :: 1.1 * ft * fp / fs
4.01x = calc :: ft * fp / fv
3.65x = calc :: ft * fp / (fp + fs - fv)
gt: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> tokens_per_step
gp: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
gv: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> verify_ms
gs: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 64 GB/s", method=DFlash + DDTree, chosen=True -> step_ms
2.06x = calc :: gt * gp / gs
2.27x = calc :: 1.1 * gt * gp / gs
2.46x = calc :: gt * gp / gv
3.39x = calc :: gt * gp / (gp + gs - gv)
-->
