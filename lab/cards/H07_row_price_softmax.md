---
id: H07
title: Take the attention softmax out of the per-row price
idea: Stop paying for the attention softmax on every tree row
proposed_by: both
so_far: Up to 3.53x from 3.36x; needs an answer from Jeffrey
cost: Free (a question)
thread: 1 row price
serves: lossless-gain
status: parked
rank: 7
updated: 2026-12-01
owner:
ceiling: 3.362x to 3.529x at 24 rows if the softmax's per-row cost were removed; 4.012x at 64 rows if every per-row cost were removed (research/row_price_20261130/levers.csv).
prediction: The softmax's per-row time is traffic of attention scores that a different schedule keeps on chip, worth about +5% at 24 rows. My estimate.
kill_if: The compiler's author says the kernel is limited by the vector unit, not by memory. Then the lever needs hardware, not a schedule: fold it into H03.
next: Ask the question in blocked_on. Nothing to run.
prior_art: flashattention, deft
blocked_on: The compiler's author (Jeffrey). Narrowed on 2026-12-01 from the source (see Log): the cost model streams every vector-unit pass, the softmax's three included, at `bytes_per_cycle = dram_bandwidth / frequency`, whether the operand is in DRAM or on chip. Does the real vector unit read on-chip operands at the DRAM port's width, or wider? Can the attention scores of tree rows stay in the scratchpad?
---

## Mechanism

Each extra row adds 0.85 ms on the reference system, and the attention softmax is 48% of that (CLAIMS.md A10).
Its time follows bandwidth, not precision, although the kernel is labelled compute-bound. If the scores make
a round trip through DRAM, a schedule that keeps them on chip lowers the verify term.

## Ceiling

`research/row_price_20261130/levers.csv`, acceptance held fixed. A modest lever: 5% from the softmax alone,
up to 19% if rows were free and the tree grew to 64 rows.

## Prior art

FlashAttention motivates tiling the score reduction. DeFT groups queries around shared prefix KV and
merges partial attention results. Its Table 5 is a GPU control on fixed speculative traces. For Sphinx
the open issue is which score or KV bytes actually cross DRAM after scheduling. Keep KV reuse and
softmax savings separate when attributing cycles. [DeFT reading](../papers/deft.md)

## Plan

1. Ask the question. 2. If it is a schedule, estimate the change with the author; a compile needs approval.

## Log

- 2026-11-30: parked on a question for the compiler's author.
- 2026-12-01: a reading of the saved reports that bears on the blocked question (no run; found by an
  idea-panel agent and checked by hand). The softmax is charged 12,576 cycles per row at 32 GB/s for the
  131,072 bytes of scores it reads per row, which is 3.07 times the time to move those bytes once at the
  memory rate. So in the cost model its time follows bandwidth because it is priced as about three
  memory-rate passes over its operand, although the kernel is labeled compute-bound. The question for the
  compiler's author narrows to: do a row's scores (4,096 bytes per head) really leave the chip three times?
  Card H16 measures the other half: the scores cover 2,048 slots at a 1,024-token prefix.

<!-- checks
12,576 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/operations.json :: kernels[kernel=softmax_fused].analytic_per_iteration
-->
- 2026-12-01 (later): correction to the line above, from the compiler's source; no run. The softmax is
  not priced as DRAM traffic. `vector_op_utilization`
  (`scratch/voyager-compiler-main/src/voyager_compiler/codegen/transform/tiling/cost.py`) streams each of
  a softmax's three passes at `config.bytes_per_cycle`, which `voyager_compiler/hardware_config.py`
  defines as `dram_bandwidth / frequency`, plus 96 cycles per pass measured on the Sphinx RTL. At 32 GB/s
  that is 3 x 4,096 + 3 x 96 = 12,576 cycles per row, and the scores' own loads and stores hide under it.
  The saved 24-row compiles charge 9,504 cycles per row at 64 GB/s, 7,200 at 128 and 7,776 at 256 (the
  write side of the last pass sets the floor there). So the charge follows the DRAM setting because the
  model assumes the vector unit streams every operand, on chip or not, at the DRAM port's width. The
  question for the compiler's author becomes: is that the hardware, or a modeling shortcut? If the vector
  unit's operand path is wider than the DRAM port, the softmax part of the row price shrinks by that ratio.

<!-- checks
12,576 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/operations.json :: kernels[kernel=softmax_fused].analytic_per_iteration
9,504 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24/operations.json :: kernels[kernel=softmax_fused].analytic_per_iteration
7,200 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw128/operations.json :: kernels[kernel=softmax_fused].analytic_per_iteration
7,776 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw256/operations.json :: kernels[kernel=softmax_fused].analytic_per_iteration
-->

