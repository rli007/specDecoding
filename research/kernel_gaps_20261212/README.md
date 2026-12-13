# Idle memory time between and inside kernels (2026-12-12)

Card: [H40](../../lab/cards/H40_prefetch_weights_during_attention.md). Reads saved compiles only; nothing was compiled or run.

## Question

The compiler runs a decode step as a chain of separate kernels, one after another, each with its own
prologue. A megakernel-style schedule would let the next kernel's weights start streaming before the current
kernel ends. How much time could that save? Put another way: in the saved schedules, how long does the DRAM
interface sit idle, and where?

## Answer

On the balanced reference (NF4, 32 GB/s, 64x64 array), there is no gap at kernel boundaries. DRAM idle time at
the edges of kernels totals 0.00 ms at 24 rows, because every kernel opens with a load and closes with a store,
and the next kernel's first load follows the previous store directly. The idle time is **inside** kernels:
DRAM sits idle for 8.29% of a 24-row pass, and 9.10 ms of that falls inside attention kernels (QKᵀ, softmax,
P·V). In those kernels the vector unit is busy and DRAM waits. In plain decoding (1 row) DRAM is idle 8.18%
of the step, 9.93 ms of it in attention.

So the lever is not a generic megakernel. It is narrower: **stream the next linear layer's weights while
attention runs.** Its ceiling is the step falling to its DRAM-busy time: 148.02 to 135.90 ms in plain decoding,
and 163.32 to 149.78 ms for a 24-row pass. Both passes shrink by a similar amount, so this is a level shift in
absolute speed, not a larger speculation multiplier.

Above balance (NF4, 64 GB/s, 16 rows), DRAM is idle 42.75% of the pass, and 53.37 ms of that sits inside the
weight-streaming linear layers. There the array's 64-weights-per-cycle load is the bottleneck (CLAIMS.md A2),
and no schedule can fill that idle time.

A separate, smaller term: the model charges a 100 ns access latency on every DRAM transfer, one transfer
after another. That is 4.42 ms of the DRAM-busy time in a 24-row pass, a lever for larger tiles or
overlapping requests, and itself an assumption.

<!-- checks
0.00 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32 -> idle_at_kernel_edges_ms
8.29% = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32 -> dram_idle_pct
9.10 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32 -> idle_in_attention_ms
8.18% = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs_bw32/target_nf4_n1_r256 -> dram_idle_pct
9.93 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs_bw32/target_nf4_n1_r256 -> idle_in_attention_ms
148.02 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs_bw32/target_nf4_n1_r256 -> step_ms
135.90 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs_bw32/target_nf4_n1_r256 -> dram_busy_ms
163.32 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32 -> step_ms
149.78 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32 -> dram_busy_ms
42.75% = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n16_r256 -> dram_idle_pct
53.37 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n16_r256 -> idle_in_weight_linears_ms
4.42 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32 -> latency_in_dram_busy_ms
-->

## Basis

- Llama-3.1-8B-Instruct target, Voyager compiler `db08440` (November, RTL-calibrated compute), 64x64 array,
  2 MB scratchpad, 100 ns DRAM latency. These are the same compiles `lab/price.py` prices (plain 148.02 ms,
  16 rows 156.97 ms, 24 rows 163.32 ms on the reference). Compiler-modeled projection, not chip-measured.
- `gaps.py` reads each compile's `operations.json`. For each kernel it sums busy cycles per unit (DRAM, matrix
  array, vector unit) from the walked event records, plus the loop periods the scheduler folded
  (`skips`: repeats x one period's events). It extends to 32 layers the way the compile summary does:
  rest + 32 x layer 0. The script asserts that its kernel spans equal the summary's `total_cycles`, its DRAM busy
  equals `busy_dram`, and its extrapolation equals `extrapolated_full_model_ms`.
- DRAM idle = step time minus DRAM-busy time. On a step bound by memory traffic, that is the most any
  reordering of the same transfers can save.
- Kernel classes: weight linears are `*_proj_fused` and `model_lm_head`. Attention is the `matmul_mx_default*`
  (QKᵀ, P·V), `softmax*` and `quantize_mx_default*` kernels. Everything else is "other".

## Limits

- **A ceiling, not a schedule.** Prefetching the next layer's weights during attention needs scratchpad space
  for those weights while attention holds its cache tiles (2 MB in total). It also needs the hardware to issue
  that DMA during another kernel. Neither was checked. Nothing was compiled.
- **The attention idle depends on an open cost-model question.** The compiler streams each vector-unit pass at
  the DRAM port's width even for on-chip operands (card H07). If the real vector unit reads the scratchpad
  faster, attention shrinks on its own and the idle time it leaves for prefetch shrinks with it.
- Every DRAM transfer is charged 100 ns of latency, one after another, and that time counts as busy. A DMA
  engine with several requests in flight would hide part of it. Then the step's DRAM floor would be lower, and
  the idle share higher than measured here.
- One context length (1,024 tokens, 256 residual). Attention, and the idle time inside it, grows with context.
- BF16 at 32 GB/s leaves 31.87 ms idle in plain decoding inside "other" kernels; this was not examined.
- Controller and KV commit work are not in the compiles (CLAIMS.md B3).

## Reproduce

```bash
python research/kernel_gaps_20261212/gaps.py
```

Standard library only; reads the saved compiles in `research/fig2_sphinx_calibrated_20261103/` and writes
`gaps.csv` in under a minute.
