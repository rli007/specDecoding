---
id: H16
title: The attention side is priced over 2,048 cache slots at a 1,024-token prefix
idea: Stop attention from reading empty memory slots
proposed_by: claude
so_far: +7.1% speed in the cost model; needs an answer about the chip
cost: Free (a question)
kind: hypothesis
thread: 1 row price
serves: cost-model
status: parked
rank: 2
updated: 2026-12-01
owner:
ceiling: In the saved 24-row compile the kernels that walk the key axis (attention softmax, the two attention matmuls, and the per-pass re-quantization of cached values) take 882,438 of the layer's 4,826,179 cycles, 28.2 ms of a 163.3 ms pass, and all of them run over 2,048 static slots of which 1,048 are filled. If their time is proportional to slots, bounding them to 1,088 slots removes about 13 ms per 24-row pass and about 26 ms per 64-row pass.
prediction: Written before any compile. With `--cache-slots 1088` on NF4 at 32 GB/s the one-layer compile gives, scaled to the model: the 24-row pass 11 to 14 ms shorter (163.3 ms today), the 64-row pass 22 to 27 ms shorter (197.9 ms), the 1-row pass 8 to 11 ms shorter (148.0 ms), and the price of an extra row between 0.50 and 0.62 ms (0.849 ms today). The baseline decoder's tokens/s rises 6% to 8% with its speedup over plain decoding almost unchanged, and 24 rows stays the best tree size on the 80-prompt yields.
kill_if: The 24-row pass falls by under 5 ms. Then the key-axis kernels are not paying for slots and the card closes.
next: Ask the question in blocked_on. Nothing to run. If the chip has static shapes, the follow-up is one compile per schedule change listed in the README (queries of a key-value group stacked as rows; cached values stored as codes; scores kept in the scratchpad).
prior_art: deft, glimpse, sparse-verification, in-call-kv-repair, hybrid-systolic-array
blocked_on: The compiler's author (Jeffrey). (1) Does the chip walk the cache capacity or the filled length in the attention softmax, the two attention matmuls and the value re-quantization? (2) Answered in part from the source: the model streams the softmax's three passes at the DRAM byte rate (card H07 holds the rest). (3) Are the attention products filled once per query head (32) or once per key-value head (8)? (4) Answered in part: the compiler's own decode graph stores completed chunks quantized, but its multi-row export merges residual scores into full score rows and prices a 24-row pass 15.70 ms higher; would the chip seal 64-key blocks without that merge?
---

## Mechanism

Every cost in CLAIMS.md is compiled for "a 1,024-token prefix". The compile also has a second number, the
cache capacity: `--cache-slots 2048` (kept from the September setup). The attention kernels are built on
the capacity, not on the filled length. In the saved reports the softmax reads 131,072 bytes per row per
layer, which is 32 heads x 2,048 slots x 2 bytes; the two attention matmuls fill their tiles from
2,048-slot operands; and a kernel that re-quantizes the cached values reads all 4,194,304 bytes of a
layer's value cache on every pass. Masked slots contribute exactly zero, so walking them is work no
decision needs.

If the loop bound follows the filled length, `verify ms` and `draft ms` both fall, plain decoding falls
too, and the price of an extra tree row falls most, because the softmax is the largest part of it
(CLAIMS.md A10). The binding resource is memory traffic of attention operands, which at balance competes
with the weight stream; this relieves it without touching the weights. On a GPU none of this is a cost.

Whether this is a method or a correction depends on the chip: a controller that walks only filled slots
makes it a correction to every number in CLAIMS.md; a chip with static shapes makes it a schedule change
worth proposing. That is the question for the compiler's author.

Found by an idea-panel agent reading `operations.json` on 2026-12-01 and checked by hand in the same reports.

## Ceiling

Per layer at 24 rows (`runs/target_nf4_n24_bw32/operations.json`): softmax 307,788 cycles, attention matmuls
188,841 and 194,809, value re-quantization 191,000; together 882,438 of 4,826,179. At 64 rows the softmax
alone is 807,276. All four walk 2,048 slots. The arithmetic in the front matter assumes time proportional
to slots; the compiles replace the assumption.

<!-- checks
307,788 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/operations.json :: kernels[kernel=softmax_fused].span
188,841 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/operations.json :: kernels[kernel=matmul_mx_default_fused].span
194,809 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/operations.json :: kernels[kernel=matmul_mx_default_1_fused].span
191,000 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/operations.json :: kernels[kernel=quantize_mx_default_9].span
4,826,179 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/summary.json :: decoder_layer_ms * 1000000
807,276 = research/fig2_sphinx_calibrated_20261103/runs_bw32/target_nf4_n64_r256/operations.json :: kernels[kernel=softmax_fused].span
-->

## Prior art

Nothing in the ledger prices attention by cache capacity. The nearest records: `deft` (read) groups queries
around shared key-value tiles; `glimpse` (read) and `sparse-verification` (read) read fewer prefix keys
approximately; `in-call-kv-repair` (read) works with fixed-shape calls on an NPU, where capacity-sized
kernels are forced; `hybrid-systolic-array` (read) removes other non-weight memory traffic by fusing kernels.
The repo's own September audit noted that trimming unused cache slots cut verifier time on the old
compiler (history tier, no number to quote).

## Plan

1. Free, done: the kernel spans above.
2. The compiles listed under `next`, controls first, in `research/attention_slots_20261201`.
3. Re-price the baseline decoder and the tree sizes on both slot counts with the saved 80-prompt yields.
4. Ask the compiler's author: does the chip walk the cache capacity or the filled length, and is the value
   cache really re-quantized on every pass?

## Log

- 2026-12-01: framed. Prediction and kill rule written before the first compile.
- 2026-12-01: ran 17 compiles (one at a time, single thread). The controls at 2,048 slots reproduce the saved
  prices. The compiler refuses 1,088 slots for the target, so the sizes compiled are 1,280 and 1,152.
  Against the prediction, at 1,152 slots: the 24-row pass is 11.65 ms shorter (11 to 14 predicted, for 1,088),
  the 64-row pass 21.19 ms (22 to 27 predicted), the 1-row pass 8.74 ms (8 to 11), an extra row costs 0.627 ms
  (0.50 to 0.62 predicted; 0.615 on the straight line to the filled length), the baseline decoder gains
  +7.05% tokens/s (6% to 8%) with its speedup at 3.387x against 3.362x, and 24 rows stays the best tree.
  The kill rule (under 5 ms) is not met. Parked on the questions in `blocked_on`: the answer decides whether
  this is a schedule change or a correction to every absolute time in CLAIMS.md.
  Also read from the same reports: the softmax is charged 12,576 cycles per row, 3.07 times one memory-rate
  pass over that row's scores, which is the answer the saved reports give to card H07's question.

<!-- checks
11.65 = research/attention_slots_20261201/summary.json :: by_cache["1152"].verify_24_rows_saved_ms ~ 0.005
21.19 = research/attention_slots_20261201/summary.json :: by_cache["1152"].verify_64_rows_saved_ms ~ 0.005
8.74 = research/attention_slots_20261201/summary.json :: by_cache["1152"].plain_saved_ms ~ 0.005
0.627 = research/attention_slots_20261201/summary.json :: by_cache["1152"].ms_per_extra_row_24_to_64 ~ 0.0005
0.615 = research/attention_slots_20261201/summary.json :: by_cache.filled.ms_per_extra_row_24_to_64 ~ 0.0005
+7.05% = research/attention_slots_20261201/summary.json :: by_cache["1152"].tokens_per_s_gain_pct
3.387x = research/attention_slots_20261201/summary.json :: by_cache["1152"].baseline_16_prompts.speedup_over_plain
3.362x = research/attention_slots_20261201/summary.json :: by_cache["2048"].baseline_16_prompts.speedup_over_plain
12,576 = research/fig2_sphinx_calibrated_20261103/runs/target_nf4_n24_bw32/operations.json :: kernels[kernel=softmax_fused].analytic_per_iteration
-->
- 2026-12-01: question (4) answered in part from the compiler's source, no run. The compiler's own decode
  and verification graphs split each cache into completed chunks, stored quantized by a conditional store
  when a chunk fills, and a full-precision residual for the chunk being filled
  (`split_kv_cache` in `scratch/voyager-compiler-main/src/voyager_compiler/codegen/transform/quant_folding.py`;
  `build_decode` in `scratch/voyager-compiler-main/test/utils/models/llama.py`). The repo's priced tree graph
  re-exports a flat cache with "No cache split on this graph (September setting)"
  (`research/fig2_sphinx_calibrated_20261103/profile_target.py`), so it re-quantizes the whole value cache
  on every pass. Also from source: the cost model streams every vector-unit pass at
  `bytes_per_cycle = dram_bandwidth / frequency` (`voyager_compiler/hardware_config.py`), which is why the
  softmax charge follows the DRAM setting (card H07).
  Prediction for the compiles that follow, written before them: the same 1-layer target (NF4, 32 GB/s,
  2,048 slots, residual window 256) compiled on the compiler's split graph has no per-pass sweep of the
  whole value cache; the 1-row and 24-row passes each come out 2 to 5 ms shorter than on the flat graph,
  and the speedup over plain moves by under 1%.
- 2026-12-01: three compiles of the compiler's split-cache graph (`split_cache.py`, one at a time, single
  thread). Against the prediction just above: the sweep of the whole value cache is gone at every row count
  (right), but the passes are not 2 to 5 ms shorter. At 1 row the split graph changes the pass by -0.54 ms; at 24 rows
  15.70 ms longer and at 64 rows 49.15 ms longer, because it merges the residual chunk's scores into the full
  2,048-slot score rows with kernels that grow with rows. So the flat graph behind every price is the cheaper
  export for trees, and question (4) shrinks to: would the chip seal blocks without that merge? The most a
  sealed-block design can return is the sweep, 7.07 ms per round.

<!-- checks
-0.54 = research/attention_slots_20261201/split.csv :: where rows=1 -> split_minus_flat_ms ~ 0.005
15.70 = research/attention_slots_20261201/split.csv :: where rows=24 -> split_minus_flat_ms ~ 0.005
49.15 = research/attention_slots_20261201/split.csv :: where rows=64 -> split_minus_flat_ms ~ 0.005
7.07 = research/attention_slots_20261201/anatomy.csv :: where kernels=value re-quantization -> round_ms ~ 0.005
-->
- 2026-12-01: independent audit of `research/attention_slots_20261201` (six lenses; 31 objections upheld).
  Fixed: the anatomy now scales only kernels inside the decoder layer (norms and the rest 2.80%, not 3.64%);
  "not weights" now reads "above an ideal weight stream" (17.25% of a round is in kernels that read no
  weights); the reductions are stated per item on the compiled basis only (round 6.58%, plain step 5.91%,
  row price about 27% by a straight-line fit, 0.8465 to 0.6179 ms); 24 against 32 rows is a 0.29% tie at
  1,152 slots; the straight-line row to the filled length is illustrative, since the compiler pads lengths
  that are not multiples of 128; and the September 7 audit (family E19) found the unused slots first, on the
  old compiler. The Ceiling's "Found by an idea-panel agent" is a rediscovery. Prediction and kill rule unchanged.

<!-- checks
2.80% = research/attention_slots_20261201/anatomy.csv :: where kernels=norms and the rest -> share_of_round_pct
17.25% = research/attention_slots_20261201/summary.json :: one_round_at_2048_slots.time_in_other_kernels_pct
6.58% = research/attention_slots_20261201/summary.json :: by_cache["1152"].reduction_pct.round
5.91% = research/attention_slots_20261201/summary.json :: by_cache["1152"].reduction_pct.plain_step
0.8465 = research/attention_slots_20261201/summary.json :: by_cache["2048"].ms_per_extra_row_fit_8_24_32_64
0.6179 = research/attention_slots_20261201/summary.json :: by_cache["1152"].ms_per_extra_row_fit_8_24_32_64
0.29% = research/attention_slots_20261201/summary.json :: by_cache["1152"].rows_24_over_32_tokens_per_s_pct
-->

