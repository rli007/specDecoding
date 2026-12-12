# Can idle rows of the drafter pass buy path-conditioned drafts?

Card: [H14](../../lab/cards/H14_conditional_blocks_in_idle_drafter_rows.md). Closed at the first rung, no GPU run.
An independent audit on 2026-12-01 changed the wording of this page; its points are marked "(audit)".

## Question

DFlash scores the 12 slots of a block independently, so the draft tree cannot tell which candidate at slot 2
goes with which at slot 1. A drafter pass carries 13 rows through its layers and 12 through the head, out of
64, and an extra row costs about 0.17 ms on a 31.5 ms pass. Could extra blocks in the idle rows of the
**same** pass, with their first slot filled by a hypothesised token, return candidate lists conditioned on
that token, and raise tokens per round for almost nothing?

## Answer

No, for the one source of hypotheses tested: the previous block's list for that slot.

| 24 verifier rows, 80 prompts | Share of rounds whose hypotheses hold the true first token | Tokens per round (ceiling) | Change (at most) | After pricing |
|---|---:|---:|---:|---:|
| Ordinary DDTree (baseline) | | 4.343 | | |
| Top 3 of the previous block's list for that slot | 38.1% | 4.512 | +3.90% (+3.03 to +4.73) | +1.03% (+0.18 to +1.83) |
| Top 5 of the previous block's list | 46.9% | 4.577 | +5.38% (+4.53 to +6.22) | does not fit one pass (67 rows); as if it did, +0.61% (-0.20 to +1.41) |
| This block's own top 3 (needs a second drafter pass) | 91.4% | 4.955 | +14.10% | -4.13% (-5.12 to -3.15) |
| True first token always known (oracle) | 100% | 5.002 | +15.18% | +14.10% |

Every "tokens per round" here is a ceiling: it grants the conditioned block the quality of a fresh block
anchored one token later.

**The kill rule, as written on the card:** "The stale-hypothesis ceiling is under +5% tokens per round at 24
rows on the 80 prompts." It is met for the top 3, the number the prediction names. The top-5 arm reads
+5.38% and does not clear the rule on tokens; it needs 67 drafter rows, more than the array holds, and even
priced as if it fit it gains +0.61% with an interval that includes zero. The card closes on the priced
ceiling (lab/PROTOCOL.md section 8), not on the token rule alone. (audit)

Why the stale source is weak: the previous block's list for that slot is deep in its block and was made
without the correction token; this replay does not separate the two. This block's own list names the
token 91.4% of the time, but it exists only after the pass, and at 24 rows a second pass costs more than
its tokens return.

**Reference values worth keeping.** If every slot's list came from a drafter re-run with the target's
features for the earlier true tokens, a 24-row DDTree would commit 5.002, 5.476, 5.913 or 7.121 tokens per
round when that covers one, two, three or all earlier tokens: +15.18%, +26.09%, +36.15% and +63.98%. These
are not ceilings for a scorer that re-ranks DFlash's own lists: that ceiling stays perfect selection from
the saved lists (6.28 tokens per round from the top 10, CLAIMS.md A12). They say what conditioning the
*drafter* would be worth. (audit)

<!-- checks
4.343 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=ddtree -> tokens_per_round ~ 0.001
38.1% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> hypothesis_hit_rate * 100
4.512 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> tokens_per_round ~ 0.001
+3.90% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> tokens_per_round_gain_pct
+3.03 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> tpr_gain_lo95
+4.73 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> tpr_gain_hi95
+1.03% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> gain_pct_priced
+0.18 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> gain_lo95
+1.83 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> gain_hi95
46.9% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-5 -> hypothesis_hit_rate * 100 ~ 0.06
4.577 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-5 -> tokens_per_round ~ 0.001
+5.38% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-5 -> tokens_per_round_gain_pct
+4.53 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-5 -> tpr_gain_lo95
+6.22 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-5 -> tpr_gain_hi95
67 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-5 -> drafter_rows_in_the_pass
+0.61% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-5 -> gain_pct_priced
-0.20 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-5 -> gain_lo95
+1.41 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-5 -> gain_hi95
91.4% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=self-3 -> hypothesis_hit_rate * 100
4.955 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=self-3 -> tokens_per_round ~ 0.001
+14.10% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=self-3 -> tokens_per_round_gain_pct
-4.13% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=self-3 -> gain_pct_priced
-5.12 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=self-3 -> gain_lo95
-3.15 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=self-3 -> gain_hi95
5.002 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-1 -> tokens_per_round ~ 0.001
+15.18% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-1 -> tokens_per_round_gain_pct
5.476 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-2 -> tokens_per_round ~ 0.001
+26.09% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-2 -> tokens_per_round_gain_pct
5.913 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-3 -> tokens_per_round ~ 0.001
+36.15% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-3 -> tokens_per_round_gain_pct
7.121 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-12 -> tokens_per_round ~ 0.001
+63.98% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=oracle-12 -> tokens_per_round_gain_pct
6.28 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=perfect_top10 -> tokens_per_round ~ 0.005
-->

The oracle row's "+14.10%" after pricing is `gain_pct_priced` of the `oracle-1` arm in `ceiling.csv`; it
happens to equal the token change of the own-top-3 arm.

## Basis

Llama-3.1-8B-Instruct target and the frozen DFlash drafter (block of 13: the root plus 12 drafted slots),
both at NF4 weights and INT6 activations; the 80 saved MT-Bench first turns, 160 tokens, user-only prompt;
top-32 candidates per slot at every answer offset (`run_logs/dflash_topk_sphinx_20261113/topk.pt`). Oracle
replay against the target's own saved answer. A prompt's first round has no previous block and counts as a
miss in the hit rates (963 hits in 2,529 rounds for the top 3).

"After pricing" is tokens per second on the reference system (NF4, 32 GB/s, 64x64 array, Voyager `db08440`,
1,024-token prefix). The verify pass and the block-13 drafter pass come from `lab/price.py`. The extra rows
do not: they are charged 0.168 ms each, the slope between the compiled blocks of 13 and 17, applied
beyond every compiled block, for the 11 masked slots of each conditioned block. Charging 12 or 13 rows per
block instead brings the top-3 price to +0.77% or +0.52%. The own-top-3 arm also pays a whole second drafter
pass. Intervals are 95% bootstrap intervals over prompts, paired with the baseline, 4,000 resamples.
Evidence tier: oracle replay for tokens; projection with an extrapolated row price for tokens per second.

<!-- checks
963 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> hypothesis_hits
2,529 = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> rounds_with_a_next_token
0.168 = research/conditional_blocks_20261201/ceiling.json :: drafter_row_ms ~ 0.0005
+0.77% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> gain_pct_priced_12_rows_per_block
+0.52% = research/conditional_blocks_20261201/ceiling.csv :: where rows=24, arm=stale-3 -> gain_pct_priced_13_rows_per_block
4,000 = research/conditional_blocks_20261201/ceiling.json :: bootstrap_resamples
-->

## Limits

- Only one source of hypotheses known before the pass was replayed. The card's other source, an on-chip
  prior keyed on the correction token, was not. Any such source is capped by the oracle row.
- Every conditioned arm is a ceiling: a frozen drafter given a second clean token with no target features
  would do worse. That was never measured, because the idea already fails with the grant.
- Every node off the true path, including a wrong continuation under a right hypothesis, has its children
  scored with the ordinary lists.
- The row price is extrapolated to about 45 rows for the top 3; the top 5 would need 67.
- The 64-row replays are in `ceiling.csv` and are not quoted here. Every 64-row arm is slower than the 24-row
  baseline; "a second pass costs more than its tokens return" is a statement about 24 rows.
- The card and this folder were not committed before the run, so the files cannot show that the prediction
  came first.
- All 80 prompts have been used for tuning somewhere (lab/PROTOCOL.md section 3); nothing was fitted here.

## Reproduce

```bash
OMP_NUM_THREADS=1 python research/conditional_blocks_20261201/ceiling.py
```

One CPU thread, under a minute; writes `ceiling.csv`, `ceiling.json` and `per_prompt.csv`. The script is
deterministic: a rerun on 2026-12-01 after adding columns reproduced every earlier cell.
