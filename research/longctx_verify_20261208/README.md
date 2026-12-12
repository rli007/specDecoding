# Lossless tree verification at long context on Sphinx: the ceiling (2026-12-08, card H25)

> **Corrected 2026-12-09.** The compiled costs below stand for the attention path we compiled. The explanation and both
> improved-schedule ceilings (on-chip softmax, shared matmul) are withdrawn: the scores round-trip through DRAM, the
> 0.25-cycle floor is below what the vector unit's 32-byte ports allow, and the compiler already has a
> FlashAttention-style kernel that our harness does not use. See the last entry in card H25's Log and `traffic.py`.

**Question.** At a 1,024-token prefix a round is mostly one weight stream. As the context grows, what happens
to the cost of verifying a draft tree, to the best tree size, and to speculation's speedup over plain decoding,
and how much of that could a lossless change in how attention is scheduled recover?

**Answer, rung 2 (compiled at 4K, 8K and 16K).** Nine one-layer compiles confirm the direction and change the
mechanism. On today's schedule speculation does get worse with context: the price of an extra row (64 against
24 rows) is 2.0041 ms at 4K, 3.2685 ms at 8K and 6.1462 ms at 16K, 7.099 times its 2,048-slot value; the best
tree shrinks from 20 rows at 1K to 13 at 16K, and the speedup over plain decoding falls from 3.3174x to 2.8378x.
The softmax behaves exactly as fitted (6.036 to 6.125 cycles per row per slot, 24 to 64 rows). The surprise is
the attention matmul. Fitted at short context as shared across rows, it becomes a per-row cost too at long
context: 5.946 cycles per row per slot at 4K above 24 rows, 4.819 at 8K and 4.885 at 16K, against 1.587 at 1K.
That is why the row price came out 41.75% to 48.92% above the extrapolation. An on-chip softmax alone therefore
recovers less than the ceiling: **+11.41% tokens/s at 16K** (+4.08% at 1K, +8.32% at 4K, +10.18% at 8K). If
the matmul also stayed shared (held at its one-row cost, or at the array's floor of 2 cycles per row per slot
if higher), the gain would be **+30.36% at 16K**, the best tree would grow to 56 rows, and speculation's
speedup over plain decoding would *rise* with context (3.4676x at 1K, 3.6575x at 16K). That second schedule is an
upper bound added after the compiles; the card's prediction did not include it.

| Context | Today: rows | Today: speedup | Today: row price | On-chip softmax: rows | gain | Softmax + shared matmul: rows | speedup | gain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 20 | 3.3174x | 0.6465 ms | 40 | +4.08% | 40 | 3.4676x | +4.76% |
| 4,096 | 20 | 3.2135x | 2.0041 ms | 24 | +8.32% | 48 | 3.5281x | +10.39% |
| 8,192 | 16 | 3.0707x | 3.2685 ms | 20 | +10.18% | 56 | 3.6325x | +19.21% |
| 16,384 | 13 | 2.8378x | 6.1462 ms | 16 | +11.41% | 56 | 3.6575x | +30.36% |

Against the card's prediction (written before the compiles): (1) row price within 15% of the extrapolation,
**missed** (+41.75% to +48.92%); (2) softmax within 15% of 6.2 cycles, **held**; (3) best tree at 16K of 16
rows or fewer, **held** (13), and on-chip ceiling at 16K of +12% or more, **missed narrowly** (+11.41%). Kill
rule not met: the 16K row price is 7.099 times the 2,048-slot value (kill below 2), and the on-chip ceiling is
+11.41% (kill below +8%). No compile failed; the likeliest break named in the prediction, a tiling change at
long context, appears in the matmul rather than as a failure.

<!-- checks
2.0041 = research/longctx_verify_20261208/compiled_summary.json :: row_price_ms["4096"]
3.2685 = research/longctx_verify_20261208/compiled_summary.json :: row_price_ms["8192"]
6.1462 = research/longctx_verify_20261208/compiled_summary.json :: row_price_ms["16384"]
0.6465 = research/longctx_verify_20261208/compiled_summary.json :: row_price_ms["1024"]
7.099 = research/longctx_verify_20261208/compiled_summary.json :: kill_rule.row_price_16k_over_2048
3.3174 = research/longctx_verify_20261208/compiled_summary.json :: best["1024_today"].speedup_over_plain
3.2135 = research/longctx_verify_20261208/compiled_summary.json :: best["4096_today"].speedup_over_plain
3.0707 = research/longctx_verify_20261208/compiled_summary.json :: best["8192_today"].speedup_over_plain
2.8378 = research/longctx_verify_20261208/compiled_summary.json :: best["16384_today"].speedup_over_plain
6.036 = research/longctx_verify_20261208/compiled_summary.json :: row_cycles_per_slot_24_to_64["16384_softmax"]
6.125 = research/longctx_verify_20261208/compiled_summary.json :: row_cycles_per_slot_24_to_64["1024_softmax"]
5.946 = research/longctx_verify_20261208/compiled_summary.json :: row_cycles_per_slot_24_to_64["4096_matmul"]
4.819 = research/longctx_verify_20261208/compiled_summary.json :: row_cycles_per_slot_24_to_64["8192_matmul"]
4.885 = research/longctx_verify_20261208/compiled_summary.json :: row_cycles_per_slot_24_to_64["16384_matmul"]
1.587 = research/longctx_verify_20261208/compiled_summary.json :: row_cycles_per_slot_24_to_64["1024_matmul"]
+41.75% = research/longctx_verify_20261208/compiled_summary.json :: row_price_vs_extrapolation_pct["8192"]
+48.92% = research/longctx_verify_20261208/compiled_summary.json :: row_price_vs_extrapolation_pct["4096"]
+4.08% = research/longctx_verify_20261208/compiled_summary.json :: gain_of_onchip_over_today_pct["1024"]
+8.32% = research/longctx_verify_20261208/compiled_summary.json :: gain_of_onchip_over_today_pct["4096"]
+10.18% = research/longctx_verify_20261208/compiled_summary.json :: gain_of_onchip_over_today_pct["8192"]
+11.41% = research/longctx_verify_20261208/compiled_summary.json :: gain_of_onchip_over_today_pct["16384"]
+4.76% = research/longctx_verify_20261208/compiled_summary.json :: gain_of_shared_over_today_pct["1024"]
+10.39% = research/longctx_verify_20261208/compiled_summary.json :: gain_of_shared_over_today_pct["4096"]
+19.21% = research/longctx_verify_20261208/compiled_summary.json :: gain_of_shared_over_today_pct["8192"]
+30.36% = research/longctx_verify_20261208/compiled_summary.json :: gain_of_shared_over_today_pct["16384"]
3.4676 = research/longctx_verify_20261208/compiled_summary.json :: best["1024_shared"].speedup_over_plain
3.5281 = research/longctx_verify_20261208/compiled_summary.json :: best["4096_shared"].speedup_over_plain
3.6325 = research/longctx_verify_20261208/compiled_summary.json :: best["8192_shared"].speedup_over_plain
3.6575 = research/longctx_verify_20261208/compiled_summary.json :: best["16384_shared"].speedup_over_plain
56 = research/longctx_verify_20261208/compiled_summary.json :: best["16384_shared"].rows
13 = research/longctx_verify_20261208/compiled_summary.json :: best["16384_today"].rows
20 = research/longctx_verify_20261208/compiled_summary.json :: best["1024_today"].rows
-->

Basis of rung 2: Llama-3.1-8B-Instruct NF4 target, one-layer compiles on Voyager `db08440` (64x64 array, 1 GHz,
2 MiB scratchpad, 32 GB/s) scaled to 32 layers, cache = prefix + a 256-slot window; 1K from the 1,280-slot
compiles of research/attention_slots_20261201; widths between 1, 24 and 64 rows interpolated linearly; the
DFlash pass grows on the line through its short-cache compiles (no drafter compiled at long context); the
short-context NF4 DDTree yields on 80 MT-Bench first turns held fixed (oracle replay). Both improved schedules
are hypothetical. Files: `compiled.csv` (the nine compiles), `compiled_summary.json`, `compiled_bound.csv`.

**Answer, rung 1 (extrapolated from 2,048-slot compiles, superseded by rung 2 where they overlap).** On today's compiled schedule, extrapolated linearly, speculation gets *worse* with context on
Sphinx. Each row normalises its own scores at about 6.2 cycles per row per cache slot per layer, so the price
of an extra row grows from 0.6258 ms at 1K to 8.066 ms at 32K, the best tree shrinks from 24 to 13 rows, and
the speedup over plain decoding falls from 3.3749x to 2.9049x. If the softmax ran at the vector unit's rate
with its scores kept on chip (the same arithmetic, so lossless), the best tree stays at 24 to 32 rows and the
speedup holds at 3.4211x even at 32K: a ceiling of **+3.29% tokens/s at 1K, +12.26% at 8K and +19.47% at 32K**
over today's schedule at the same context. Storing cached values once in their pass format instead of
re-quantizing them every pass adds more (+46.15% at 32K), but that also speeds plain decoding, so it is not a
speculation result. These are projections of a hypothetical schedule from compiles that stop at 2,048 slots.

| Context | Today: best rows | Today: speedup over plain | Today: price of a row | On-chip softmax: best rows | On-chip softmax: speedup | Gain over today |
|---:|---:|---:|---:|---:|---:|---:|
| 1,024 | 24 | 3.3749x | 0.6258 ms | 32 | 3.4809x | +3.29% |
| 8,192 | 16 | 3.0941x | 2.3058 ms | 32 | 3.4472x | +12.26% |
| 16,384 | 13 | 2.9864x | 4.2259 ms | 24 | 3.4313x | +16.18% |
| 32,768 | 13 | 2.9049x | 8.066 ms | 24 | 3.4211x | +19.47% |

<!-- checks
6.2 = research/longctx_verify_20261208/summary.json :: fit_cycles_per_layer.softmax_per_row_slot ~ 0.05
0.6258 = research/longctx_verify_20261208/summary.json :: best["1024_today"].row_price_ms
8.066 = research/longctx_verify_20261208/summary.json :: best["32768_today"].row_price_ms
2.3058 = research/longctx_verify_20261208/summary.json :: best["8192_today"].row_price_ms
4.2259 = research/longctx_verify_20261208/summary.json :: best["16384_today"].row_price_ms
24 = research/longctx_verify_20261208/summary.json :: best["1024_today"].rows
13 = research/longctx_verify_20261208/summary.json :: best["32768_today"].rows
16 = research/longctx_verify_20261208/summary.json :: best["8192_today"].rows
3.3749 = research/longctx_verify_20261208/summary.json :: best["1024_today"].speedup_over_plain
3.0941 = research/longctx_verify_20261208/summary.json :: best["8192_today"].speedup_over_plain
2.9864 = research/longctx_verify_20261208/summary.json :: best["16384_today"].speedup_over_plain
2.9049 = research/longctx_verify_20261208/summary.json :: best["32768_today"].speedup_over_plain
3.4809 = research/longctx_verify_20261208/summary.json :: best["1024_onchip"].speedup_over_plain
3.4472 = research/longctx_verify_20261208/summary.json :: best["8192_onchip"].speedup_over_plain
3.4313 = research/longctx_verify_20261208/summary.json :: best["16384_onchip"].speedup_over_plain
3.4211 = research/longctx_verify_20261208/summary.json :: best["32768_onchip"].speedup_over_plain
+3.29% = research/longctx_verify_20261208/summary.json :: gain_of_onchip_over_today_pct["1024"]
+12.26% = research/longctx_verify_20261208/summary.json :: gain_of_onchip_over_today_pct["8192"]
+16.18% = research/longctx_verify_20261208/summary.json :: gain_of_onchip_over_today_pct["16384"]
+19.47% = research/longctx_verify_20261208/summary.json :: gain_of_onchip_over_today_pct["32768"]
+46.15% = research/longctx_verify_20261208/summary.json :: gain_of_onchip_once_over_today_pct["32768"]
-->

**Where the long-context cost goes.** Fitted on 14 compiled passes (1 to 64 rows, 1,152 to 2,048 slots), per
decoder layer: the attention matmuls cost 191.316 cycles per slot shared by all rows plus 1.1196 per row and
slot; re-quantizing cached values costs 94.052 cycles per slot, shared; the softmax costs 6.2049 cycles per row
and slot. A vector unit of 128 lanes finishing 32 heads' exponentials with the scores on chip needs 0.25. The
shared terms are what speculation amortises: every row reuses the one read of the cache. The softmax is the
term that taxes every extra row, and at long context it becomes most of a row's price. Whether the softmax
really sends its scores through DRAM is the open question of card H07.

<!-- checks
191.316 = research/longctx_verify_20261208/summary.json :: fit_cycles_per_layer.matmul_shared_per_slot
1.1196 = research/longctx_verify_20261208/summary.json :: fit_cycles_per_layer.matmul_per_row_slot
94.052 = research/longctx_verify_20261208/summary.json :: fit_cycles_per_layer.value_requantize_per_slot
6.2049 = research/longctx_verify_20261208/summary.json :: fit_cycles_per_layer.softmax_per_row_slot
0.25 = research/longctx_verify_20261208/summary.json :: fit_cycles_per_layer.softmax_floor_per_row_slot
-->

**Basis.** Llama-3.1-8B-Instruct, NF4 weights with 16-level linear inputs, DFlash + DDTree. Costs: one-layer
compiles on Voyager `db08440` (64x64 array, 1 GHz, 2 MiB scratchpad, 32 GB/s) from
research/attention_slots_20261201/slots.csv, scaled to 32 layers as [lab/price.py](../../lab/price.py) does;
context C priced at C cache slots (the tight allocation of card H16); the DFlash pass grows along the line
through its 1,280- and 2,048-slot compiles (1.5647 ms per 1,024 slots). Tokens per round: NF4 DDTree yields for 4
to 64 rows on 80 MT-Bench first turns (research/sd_sensitivity_20261128/curves.csv), held fixed at every context.
Tier: hypothetical schedule on a projection, with oracle-replay yields.

<!-- checks
1.5647 = research/longctx_verify_20261208/summary.json :: draft_ms_per_1k_slots
-->

**Limits.**

- Rung 1 is a linear extrapolation from compiles at 1,152 to 2,048 slots out to 32,768; the fit misses its own
  compiled points by up to 7.03%. Rung 2 shows the extrapolation underprices a row at long context by 42% to
  49%, because the matmul's tiling changes. Nothing is compiled above 16K.
- Why the matmul turns per-row at long context, and whether a schedule that reads each key tile once for all
  rows is feasible in the 2 MiB scratchpad, is a question for Jeffrey (rung 3).
- Tokens per round are short-context MT-Bench yields. Long-context answers copy more from the prompt and may be
  easier to draft; nothing here measures that.
- The on-chip schedule is an assumption about what the hardware could do (one exponential per lane per cycle,
  scores tiled on chip with a running maximum, as FlashAttention does on GPUs). It is lossless only if plain
  decoding uses the same kernel, and it keeps each row's arithmetic independent of the other rows (card H17).
- A 1-row plain step at 32K is priced by the same fit; the cost of growing the cache itself is not charged.

<!-- checks
7.03% = research/longctx_verify_20261208/summary.json :: fit_cycles_per_layer.max_relative_fit_error_pct
-->

**Reproduce.** Rung 1: `OMP_NUM_THREADS=1 python research/longctx_verify_20261208/bound.py` (under a second;
writes `bound.csv` and `summary.json`). Rung 2: `OMP_NUM_THREADS=1 python research/longctx_verify_20261208/compile.py`
(nine serial one-layer compiles, about 70 minutes on the laptop, 105 to 938 s each; writes `runs/` and
`compiled.csv`; `--only CONTEXT ROWS` for one), then `python research/longctx_verify_20261208/rescore.py`
(seconds; writes `compiled_summary.json` and `compiled_bound.csv`).
