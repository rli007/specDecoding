---
id: H25
title: At long context, keep the tree's per-row softmax on chip so speculation keeps its speedup as the cache grows
idea: Keep the speedup when the text gets long
proposed_by: both
so_far: The fix is already in the compiler; one baseline check is left
cost: Free (one compile)
kind: hypothesis
thread: 1 row price
serves: lossless-gain
status: parked
rank: 8
updated: 2026-12-09
owner:
ceiling: On the fitted compile extrapolated to long context, a softmax at the vector unit's rate with scores kept on chip (lossless) gives +3.29% tokens/s at 1K, +12.26% at 8K and +19.47% at 32K over today's schedule at the same context, and holds the speedup over plain decoding at 3.4211x at 32K where today's falls to 2.9049x (research/longctx_verify_20261208/summary.json; hypothetical schedule, linear extrapolation, short-context yields).
prediction: Written before any compile. Rung 2, one-layer compiles of the NF4 target at 32 GB/s with a 4,096-, 8,192- and 16,384-token prefix and tight cache, 1, 24 and 64 rows: (1) the compiled price of an extra row (64 against 24 rows) is within 15% of the linear extrapolation at each size (1.3458, 2.3058 and 4.2259 ms); (2) softmax cycles per row per slot stay within 15% of 6.2; (3) on the 80-prompt short-context yields, today's best tree at 16K is 16 rows or fewer, and the on-chip ceiling at 16K is +12% or more. I give 60% that the compiler keeps scaling linearly to 16K; the likeliest break is a change of tiling once a key tile outgrows the 2 MiB scratchpad, which would raise the per-row price further.
kill_if: The compiled price of an extra row at a 16,384-token prefix is under twice its 2,048-slot value (0.87 ms), or the on-chip ceiling recomputed on the compiled points is under +8% at 16K. Then the per-row softmax is not what long context costs on this compiler, and the card closes. If compiles above 4K fail for scratchpad reasons, park on the compiler question instead.
next: One 24-row compile with `--attn_implementation sdpa` and the split cache, to learn what the compiler's own attention kernel costs (owner's yes). It decides the baseline, not a method.
prior_art: glimpse, deft, flashattention, specpv, sparse-verification, magicdec, quantspec, memory-walls
blocked_on: The baseline attention path. Our compiles use eager attention; the compiler ships a FlashAttention-style kernel and a split cache that we turned off.
outcome:
result:
learned:
evidence: research/longctx_verify_20261208
claims:
---

## Mechanism

The owner chose this direction on 2026-12-08: make target verification cheaper, losslessly, at long context.
Lossless verification cannot stream fewer weights than a plain step, and at a 1,024-token prefix the tree adds
only 15.3 ms to a 148.02 ms weight stream. At long context a second cost grows: attention over the cache. Its
parts behave differently. The attention matmuls and the re-quantization of cached values are shared by all rows
(one read of the cache serves every row), so speculation amortises them as it amortises the weights. The
softmax is per row, at about 6.2 cycles per row per slot per layer in the compile, about 25 times what a
128-lane unit needs for 32 heads with scores on chip. At long context that per-row term becomes most of a row's
price, so trees shrink and speculation's advantage falls. The term that moves is verify ms, through the row
price. The binding resource on the reference (memory traffic) is what makes the scores' round trip expensive,
if card H07's reading is right that they go through DRAM.

The method, if the ceiling holds: a tree-attention schedule for a systolic array with a 128-lane vector unit in
which each tree row's scores are tiled over the cache with a running maximum and normalised on chip
(FlashAttention's online softmax, mapped to Sphinx), the cache read once per pass for all rows, and the tree
sized to the context. Lossless if plain decoding uses the same kernel; each row's arithmetic stays independent of
the other rows (card H17). Control: the same tree at the same context on today's schedule. The advantage should
grow with context and with bandwidth scarcity, and vanish at short prefixes.

## Ceiling

research/longctx_verify_20261208/summary.json: today's row price 0.6258 ms at 1K, 8.066 ms at 32K; best tree 24
rows falling to 13; the on-chip schedule keeps 24 to 32 rows and gains +3.29% (1K), +12.26% (8K) and +19.47% (32K), holding the speedup over plain decoding at
3.4211x at 32K where today's falls to 2.9049x. Storing
cached values once (no per-pass re-quantization) adds more, +46.15% at 32K, but speeds plain decoding equally.

<!-- checks
+3.29% = research/longctx_verify_20261208/summary.json :: gain_of_onchip_over_today_pct["1024"]
+12.26% = research/longctx_verify_20261208/summary.json :: gain_of_onchip_over_today_pct["8192"]
+19.47% = research/longctx_verify_20261208/summary.json :: gain_of_onchip_over_today_pct["32768"]
3.4211 = research/longctx_verify_20261208/summary.json :: best["32768_onchip"].speedup_over_plain
2.9049 = research/longctx_verify_20261208/summary.json :: best["32768_today"].speedup_over_plain
0.6258 = research/longctx_verify_20261208/summary.json :: best["1024_today"].row_price_ms
8.066 = research/longctx_verify_20261208/summary.json :: best["32768_today"].row_price_ms
+46.15% = research/longctx_verify_20261208/summary.json :: gain_of_onchip_once_over_today_pct["32768"]
-->

## Rung 2 result

Nine one-layer compiles at 4K, 8K and 16K prefixes (research/longctx_verify_20261208/compiled.csv, rescored by
rescore.py). Kill rule not met: the 16K row price is 7.099 times its 2,048-slot value and the on-chip ceiling at
16K is +11.41%. Prediction: (1) missed, the row price is +41.75% to +48.92% above the extrapolation; (2) held,
the softmax runs at 6.036 cycles per row per slot at 16K; (3) best tree at 16K 13 rows, held, but the on-chip
ceiling of +11.41% misses the predicted +12%. The extra price is the attention matmul, which becomes per-row at
long context (4.885 cycles per row per slot at 16K). If it also stayed shared, the ceiling at 16K is +30.36%,
the best tree 56 rows, and speculation's speedup over plain decoding rises with context to 3.6575x (an upper
bound added after the compiles, outside the prediction).

<!-- checks
7.099 = research/longctx_verify_20261208/compiled_summary.json :: kill_rule.row_price_16k_over_2048
+11.41% = research/longctx_verify_20261208/compiled_summary.json :: gain_of_onchip_over_today_pct["16384"]
+41.75% = research/longctx_verify_20261208/compiled_summary.json :: row_price_vs_extrapolation_pct["8192"]
+48.92% = research/longctx_verify_20261208/compiled_summary.json :: row_price_vs_extrapolation_pct["4096"]
6.036 = research/longctx_verify_20261208/compiled_summary.json :: row_cycles_per_slot_24_to_64["16384_softmax"]
13 = research/longctx_verify_20261208/compiled_summary.json :: best["16384_today"].rows
4.885 = research/longctx_verify_20261208/compiled_summary.json :: row_cycles_per_slot_24_to_64["16384_matmul"]
+30.36% = research/longctx_verify_20261208/compiled_summary.json :: gain_of_shared_over_today_pct["16384"]
56 = research/longctx_verify_20261208/compiled_summary.json :: best["16384_shared"].rows
3.6575 = research/longctx_verify_20261208/compiled_summary.json :: best["16384_shared"].speedup_over_plain
-->

## Prior art

- `glimpse` (read): the closest. A 64x64 edge NPU (cycle model, 4 MB SRAM, 51.2 GB/s, W4A16 linears, BF16
  attention) verifying provisional chains on a sparse prefix, with a full-attention check later; 1.33x over
  EAGLE-3 at 2K and 1.74x at 64K (modelled time per output token, MATH500 acceptance). Its gains also grow with
  context. It removes cache reads; this card removes per-row data movement and keeps one exact pass per round.
  Any result here must be compared with it at matched context.
- `deft` (read): GPU tree attention that groups queries by shared KV tiles; 1.50x over Radix Attention at 64
  speculative queries. The sharing of the cache read across rows is already in Sphinx's compile; what is left
  is the per-row normalisation.
- `flashattention` (abstract only): exact attention by tiling with an online softmax on GPUs. The algorithm
  this card would map to the systolic array; needs reading before any comparison.
- `specpv`, `sparse-verification` (read): long-context verification with partial or sparse KV on GPUs, lossy
  or with periodic full checks.
- `magicdec`, `quantspec`, `memory-walls` (abstract only): long-context speculation with sparse or quantized
  draft caches (GPU), and a systolic long-context accelerator. A `/survey` of these three and FlashAttention
  comes before any comparison.

<!-- checks
1.33 = lab/papers/glimpse.md :: "1.33× at 2K and 1.74× at 64K"
1.74 = lab/papers/glimpse.md :: "1.33× at 2K and 1.74× at 64K"
1.50 = lab/papers/deft.md :: "1.50×"
-->

## Plan

1. Ceiling from saved compiles (done, free): research/longctx_verify_20261208/bound.py.
2. Compiles at 4K, 8K and 16K prefixes, tight cache, 1, 24 and 64 rows (local, nine compiles, owner's yes).
   Recompute the ceiling on compiled points.
3. Ask Jeffrey (with H07): do the softmax's scores leave the chip, and can the vector unit run a tiled online
   softmax? If yes, compile that schedule at one size (owner's yes).
4. Long-context yields: DFlash lists on a long-context prompt set (LongBench-style tasks, Modal A100, owner's yes,
   a few dollars), replacing the short-context yields held fixed in rungs 1 and 2.
5. `/survey` of flashattention, magicdec, quantspec and memory-walls before any comparison with Glimpse.

## Log

- 2026-12-08: framed at the owner's direction; ceiling computed from the H16 compiles (fit error up to 7.03%).
  Prediction and kill rule written before any compile.
- 2026-12-08: the owner ranked this above H06 and approved rung 2 ("Above, run compiles"): nine one-layer compiles
  at 4K, 8K and 16K prefixes (cache = prefix + a 256-slot window) x 1, 24 and 64 rows.
- 2026-12-08: rung 2 done, all nine compiles succeeded (105 to 938 s each). Kill rule not met; prediction parts
  (1) and (3b) missed, (2) and (3a) held (see Rung 2 result). New lever found: the attention matmul's per-row
  cost at long context, which rivals the softmax's. Card released; next is rung 3 (Jeffrey).
- 2026-12-09: correction, from the compiler and hardware source and the saved reports; no run. Three things said here
  were wrong. (1) The matmul does not stop sharing its cache read. At 16K and 64 rows it writes every score to DRAM
  (68.2 MB a layer), the softmax reads them back, and its extra reads match the dense mask being fetched again for
  every head (inferred from sizes). (2) The 0.25-cycle softmax floor behind +11.41% and +30.36% is not reachable by
  scheduling: the hardware generator gives the vector unit 32-byte fetch ports, 16 BF16 values a cycle. (3) The method
  is not new here: Voyager already ships an online-softmax kernel that reads keys once per KV head
  (`attention_v3.py`), and our harness compiles `eager` attention without the split cache. Both ceilings are
  withdrawn. The same setting lies under every verify price in the repo, so it should be checked.

<!-- checks
68.2 = research/longctx_verify_20261208/traffic.json :: 64_scores_matmul.write_mb
-->
