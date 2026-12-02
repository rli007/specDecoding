---
id: H07
title: Take the attention softmax out of the per-row price
thread: 1 row price
serves: lossless-gain
status: parked
rank: 7
updated: 2026-11-30
owner:
ceiling: 3.362x to 3.529x at 24 rows if the softmax's per-row cost were removed; 4.012x at 64 rows if every per-row cost were removed (research/row_price_20261130/levers.csv).
prediction: The softmax's per-row time is traffic of attention scores that a different schedule keeps on chip, worth about +5% at 24 rows. My estimate.
kill_if: The compiler's author says the kernel is limited by the vector unit, not by memory. Then the lever needs hardware, not a schedule: fold it into H03.
next: Ask the question in blocked_on. Nothing to run.
prior_art: flashattention, deft
blocked_on: The compiler's author (Jeffrey). Why does softmax_fused, which the compiler labels compute-bound, take 1.98 times longer at 32 GB/s than at 64 GB/s, and the same time at NF4 and BF16? Can the attention scores of tree rows stay in the scratchpad?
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
