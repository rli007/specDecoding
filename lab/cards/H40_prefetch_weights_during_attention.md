---
id: H40
title: Stream the next layer's weights while attention runs
idea: Fill the memory idle time inside attention with the next layer's weights
proposed_by: both
so_far: In the compiled schedules, memory is idle 8% of a pass, mostly inside attention; ceiling about 8% faster, plain and tree alike
cost: Free (a question to Jeffrey) before any compile
kind: hypothesis
thread: hardware
serves: cost-model
status: idea
rank: 15
updated: 2026-12-12
evidence: research/kernel_gaps_20261212
---

From the owner's question of 2026-12-12 about megakernels. The compiler runs kernels one after another, and
each kernel's first load waits for the previous kernel to finish. The saved compiles show no idle memory time
at kernel edges: each kernel opens with a load and closes with a store. The idle time is inside attention,
where the vector unit is busy. On the reference (NF4, 32 GB/s), DRAM is idle 8.29% of a 24-row pass, 9.10 ms
of it inside attention (`research/kernel_gaps_20261212`). Ceiling: 163.32 to 149.78 ms for a 24-row pass and
148.02 to 135.90 ms for plain decoding. That is a level shift in absolute speed, not a larger speculation
multiplier. Above balance (64 GB/s) the idle time sits in the weight-streaming linears, where the array's
weight port binds, and no schedule fills it.

Before framing: ask Jeffrey whether a DMA for the next kernel can be issued during attention, and whether the
scratchpad can hold the next layer's first weight tiles beside attention's cache tiles. The answer to card
H07 (does the vector unit read on-chip operands at the DRAM port's width?) changes this ceiling. Prior art
(megakernels and cross-operator prefetch on GPUs and accelerators) is not yet searched: run /survey before
framing.

<!-- checks
8.29% = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32 -> dram_idle_pct
9.10 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32 -> idle_in_attention_ms
163.32 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32 -> step_ms
149.78 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32 -> dram_busy_ms
148.02 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs_bw32/target_nf4_n1_r256 -> step_ms
135.90 = research/kernel_gaps_20261212/gaps.csv :: where run=research/fig2_sphinx_calibrated_20261103/runs_bw32/target_nf4_n1_r256 -> dram_busy_ms
-->
