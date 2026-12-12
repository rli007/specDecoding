# How many bytes should a drafter be? (2026-12-09, card H27)

**Question.** On this accelerator a pass costs the bytes it streams, and arithmetic on resident data is nearly free.
Published drafters were sized for GPUs. What could a byte-light, recurrent drafter gain?

**Answer (bound only, nothing trained).** The DFlash drafter takes 31.482 ms a round, the time to stream about
1007 MB. A drafter that cost nothing would give +19.28% tokens/s at DFlash's acceptance, so drafting cost alone
cannot reach the project's +20% bar. Three byte-light designs price at 4.26 to 9.8 ms and give +16.24% to +12.52%
at equal acceptance. With the middle design, 10% more accepted tokens than DFlash gives +25.19%, equal acceptance
+13.81%, and 15% fewer -3.26%. The idea pays only if the recurrent drafter, which sees its own path, drafts at
least about as well as DFlash.

<!-- checks
31.482 = research/onchip_drafter_20261209/bound.json :: dflash_draft_ms
1007 = research/onchip_drafter_20261209/bound.json :: dflash_mb_at_32_gbps
+19.28% = research/onchip_drafter_20261209/bound.json :: free_drafter_gain_pct
4.26 = research/onchip_drafter_20261209/bound.json :: designs[0].draft_ms
9.8 = research/onchip_drafter_20261209/bound.json :: designs[2].draft_ms
+16.24% = research/onchip_drafter_20261209/bound.json :: designs[0].gain_at_dflash_acceptance_pct
+12.52% = research/onchip_drafter_20261209/bound.json :: designs[2].gain_at_dflash_acceptance_pct
+25.19% = research/onchip_drafter_20261209/bound.json :: gain_pct_by_acceptance["1.1"]
+13.81% = research/onchip_drafter_20261209/bound.json :: gain_pct_by_acceptance["1"]
-3.26% = research/onchip_drafter_20261209/bound.json :: gain_pct_by_acceptance["0.85"]
-->

**A hybrid instead (`hybrid.py`, bound).** Most of the DFlash pass is its five layers. Two layers plus a small head that
sees the previous token price at 19.13 ms: +6.77% tokens/s at DFlash's acceptance, +17.45% at 10% more accepted tokens,
-3.91% at 10% fewer. Layers are assumed to cost the same each; the head's vector-unit work is not priced.

<!-- checks
19.13 = research/onchip_drafter_20261209/hybrid.json :: layers["2"].draft_ms
+6.77% = research/onchip_drafter_20261209/hybrid.json :: layers["2"].gain_pct_by_acceptance["1"]
+17.45% = research/onchip_drafter_20261209/hybrid.json :: layers["2"].gain_pct_by_acceptance["1.1"]
-3.91% = research/onchip_drafter_20261209/hybrid.json :: layers["2"].gain_pct_by_acceptance["0.9"]
-->

**The add-on (`addon.py`, bound).** TreeFlash's published add-on would cost at least 12.65 ms here, because it re-reads the
output head, so it must raise tokens per round by 6.49% to break even. A rank-256 add-on with its own table costs 0.58 ms
and needs 0.3%. Plan: card H33.

<!-- checks
12.65 = research/onchip_drafter_20261209/addon.json :: add_ons.treeflash.ms
6.49% = research/onchip_drafter_20261209/addon.json :: add_ons.treeflash.more_tokens_to_break_even_pct
0.58 = research/onchip_drafter_20261209/addon.json :: add_ons.gated.ms
0.3% = research/onchip_drafter_20261209/addon.json :: add_ons.gated.more_tokens_to_break_even_pct
-->

**Basis.** NF4 target, 32 GB/s, 24-row DDTree, lab/price.py (db08440); tokens per round from the 80-prompt oracle
replay. Drafter price = its bytes at 32 GB/s plus multiply-adds at half the array's peak.

**Limits.** A bound. The drafter's attention state, launch overheads and vector-unit work are not priced, and no
acceptance was measured. The smallest design's reused weights plus input projection are 2.62 MB, above the 2 MiB
scratchpad, so "on chip" means streamed once per round and reused, with the projection streamed past.

<!-- checks
2.62 = research/onchip_drafter_20261209/bound.json :: designs[0].reused_weights_mb
-->

**Reproduce.** `OMP_NUM_THREADS=1 python research/onchip_drafter_20261209/bound.py`, then `hybrid.py` and `addon.py` beside it.
