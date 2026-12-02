# Deferred deep verification: what could it give? (2026-11-30, card H04, bound stage)

**Question.** On the balanced system a round costs one stream of the target's weights, and rows are cheap.
If several rounds ran only the first layers of the target and the remaining layers ran once for all of
them, as rows of one catch-up pass, how much faster could decoding get?

**Answer.** A ceiling of +43% tokens/s with 16 shallow layers and three rounds per catch-up, if the shallow
verdict were always right. It is only worth having when that verdict agrees with the full target on at
least 97.5% of tokens: at 95% the same setting gives +1.3%, and at 90% it loses 27%. Nothing here shows
such a verdict exists. This is arithmetic for deciding whether to test the idea, not a result.

**Basis.** NF4, 32 GB/s, 64x64 array, Voyager `db08440`, priced through [lab/price.py](../../lab/price.py)
(`partial_pass_ms`: one compiled layer scaled, as for the full pass). Baseline: DFlash + DDTree, block 13,
24 rows, 4.4247 tokens per round (16 MT-Bench first turns, NF4 target, oracle replay), 22.71 tokens/s.
Tier: hypothetical (the method does not exist) on a projection.

| Shallow layers | Rounds per catch-up | Agreement 100% | 99% | 97.5% | 95% | 90% |
|---:|---:|---:|---:|---:|---:|---:|
| 8 | 3 | +77.9% | +65.7% | +49.2% | +25.8% | -9.2% |
| 12 | 3 | +58.7% | +47.9% | +33.1% | +12.2% | -18.9% |
| 16 | 3 | +43.3% | +33.5% | +20.2% | +1.3% | -26.8% |
| 24 | 3 | +20.0% | +11.7% | +0.6% | -15.2% | -38.8% |

<!-- checks
22.71 = research/deferred_verify_20261130/bound.csv :: where shallow_layers=16, shallow_rounds_per_catch_up=3, agreement_per_token=1.0 -> baseline_tokens_per_s
+77.9% = research/deferred_verify_20261130/bound.csv :: where shallow_layers=8, shallow_rounds_per_catch_up=3, agreement_per_token=1.0 -> gain_over_baseline_pct
+25.8% = research/deferred_verify_20261130/bound.csv :: where shallow_layers=8, shallow_rounds_per_catch_up=3, agreement_per_token=0.95 -> gain_over_baseline_pct
+58.7% = research/deferred_verify_20261130/bound.csv :: where shallow_layers=12, shallow_rounds_per_catch_up=3, agreement_per_token=1.0 -> gain_over_baseline_pct
+33.1% = research/deferred_verify_20261130/bound.csv :: where shallow_layers=12, shallow_rounds_per_catch_up=3, agreement_per_token=0.975 -> gain_over_baseline_pct
+43.3% = research/deferred_verify_20261130/bound.csv :: where shallow_layers=16, shallow_rounds_per_catch_up=3, agreement_per_token=1.0 -> gain_over_baseline_pct
+20.2% = research/deferred_verify_20261130/bound.csv :: where shallow_layers=16, shallow_rounds_per_catch_up=3, agreement_per_token=0.975 -> gain_over_baseline_pct
+1.3% = research/deferred_verify_20261130/bound.csv :: where shallow_layers=16, shallow_rounds_per_catch_up=3, agreement_per_token=0.95 -> gain_over_baseline_pct
-26.8% = research/deferred_verify_20261130/bound.csv :: where shallow_layers=16, shallow_rounds_per_catch_up=3, agreement_per_token=0.9 -> gain_over_baseline_pct
+20.0% = research/deferred_verify_20261130/bound.csv :: where shallow_layers=24, shallow_rounds_per_catch_up=3, agreement_per_token=1.0 -> gain_over_baseline_pct
-->

## Limits

- Two unproven assumptions carry the whole table: a shallow verdict with the stated agreement, and a
  drafter that can draft the next round without the deep target features DFlash reads today.
- Saved evidence points the other way for the plain output head: at layer 24 it agrees with the final
  choice on 41.6% of accepted tokens, and decisions settle at a median depth of 27 of 32
  ([layer_contribution](../layer_contribution_20261130/README.md)). A trained verdict head was never tested.
- "Agreement" is modelled as independent per token; real errors cluster, which changes the curve.
- Abstaining on unsure tokens is not modelled. It would trade tokens per round for agreement.
- Controller, rollback and cache work are not charged.

## Reproduce

Reads compile summaries only; under a second.

```bash
python research/deferred_verify_20261130/bound.py
```
