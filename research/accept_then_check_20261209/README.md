# Can loose acceptance keep its speed and win its accuracy back? (2026-12-09, cards H28 and H09)

**Question.** Typical acceptance keeps a drafted word that is close to the target's choice. Can spare rows win the
accuracy back, and does loose acceptance make a 64-row tree worth its price?

**Answer.**

1. **Accept now, check later (lossless): closed at its bound.** With a fresh 24-row tree and a patched path with its
   own 24 rows, tokens per round rise +16.03% and tokens/s +9.23%, if the text after the wrong word always equals the
   text after the right one. If that holds half the time, +1.93%. Smaller trees reach +10.9% at the bound. At 11.81%
   of stops the tree already held a correct continuation after the wrong word.
2. **Loose acceptance does not make 64 rows pay.** Going from 24 to 64 rows costs 17.78% more time and buys 7.22% more
   tokens under strict acceptance and 6.78% under loose (ratio 0.3). Both catch near misses, so they substitute for
   each other.
3. **The words it changes are mostly the ones quantization had already unsettled.** 50.69% of the 144 changed words
   sit where the 4-bit target already differs from the unquantized model, against 10.66% of all words.

<!-- checks
+16.03% = research/accept_then_check_20261209/replay.csv :: where arm=patch, rows=24+24, setting=1.0 -> gain_tpr_pct
+9.23% = research/accept_then_check_20261209/replay.csv :: where arm=patch, rows=24+24, setting=1.0 -> gain_tok_s_pct
+1.93% = research/accept_then_check_20261209/replay.csv :: where arm=patch, rows=24+24, setting=0.5 -> gain_tok_s_pct
+10.9% = research/accept_then_check_20261209/replay.csv :: where arm=patch, rows=16+16, setting=1.0 -> gain_tok_s_pct
11.81% = research/accept_then_check_20261209/summary.json :: stops_with_matching_tail_pct
17.78% = research/accept_then_check_20261209/summary.json :: rows_24_to_64_cost_pct
7.22% = research/accept_then_check_20261209/rows.json :: strict_24_to_64_pct
6.78% = research/accept_then_check_20261209/rows.json :: loose_24_to_64_pct
50.69% = research/accept_then_check_20261209/rows.json :: changed_where_targets_already_differ_pct
144 = research/accept_then_check_20261209/rows.json :: changed_words
10.66% = research/accept_then_check_20261209/rows.json :: all_words_where_targets_differ_pct
-->

**Basis.** NF4 target and DFlash lists, MT-Bench first turns, oracle replay; prices lab/price.py, 32 GB/s, db08440.
Point 1 uses 80 prompts; points 2 and 3 use the 32 with saved target scores.

**Limits.** Points 2 and 3 are exploratory: no prediction was written for them. The loose arm assumes the text after a
changed word stays the same, so it understates loose acceptance: live EAGLE-3 runs gained more (CLAIMS.md A12). No
quality was measured. Point 3 says where the changes fall, not that they are harmless; both effects live at near ties.

**Reproduce.** `OMP_NUM_THREADS=1 python research/accept_then_check_20261209/replay.py`, then `rows.py` (seconds).
