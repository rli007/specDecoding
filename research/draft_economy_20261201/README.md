# Can the drafter pass be skipped, shared or shrunk?

Card: [H10](../../lab/cards/H10_cheaper_drafting.md). Five mechanisms, each with a prediction and a kill rule
written before its run. Three died, as built, in free offline replays. Two survived a small GPU run; together
they are worth at most about +4.4%, a point estimate under the 5% line whose interval crosses it, from a
second look at the test prompts and with the selection work not charged. An independent audit on 2026-12-01
changed the wording of this page.

## Question

Drafting is 31.48 ms of a 194.80 ms round, 16%. Free drafting would be worth +19%. The drafter pass is a
weight stream like any other: its 128k-entry output head is 8.73 ms of it and its five layers' FFN
projections are 12.88 ms ([anatomy.json](anatomy.json)). Which of these can go without costing accepted tokens?

<!-- checks
31.48 = research/draft_economy_20261201/anatomy.json :: pass_ms ~ 0.005
8.73 = research/draft_economy_20261201/anatomy.json :: head_ms ~ 0.005
12.88 = research/draft_economy_20261201/anatomy.json :: ffn_ms ~ 0.005
-->

## Answer

| Mechanism | What was measured | Result | Verdict |
|---|---|---|---|
| (a) Forecast rows: spare verifier rows prepare the next draft for preselected outcomes | How often a round ends at one of the likeliest (end node, correction token) pairs, and the price if every covered round got a free, perfect draft | 5.6% of rounds for 3 pairs, 31.3% for 24; priced between -1.37% and -34.09% at every compiled row count | Dead as built |
| (b) Reuse: build the next tree from the previous block's leftover positions, each block until its 12 slots run out | Tokens committed in a reused round, the free correction token included | 1.693, against 3.641 needed; best gate out of fold -0.00% | Dead as built |
| (c) Shortlist: score only tokens frequent in other prompts' draft lists, plus tokens already committed | Tokens per round with 16,000 frequent tokens | -9.42%; with 32,000, -4.00% (that setting keeps 31,751 tokens on average, nearly the whole table) | Dead for a table counted on 64 prompts' lists |
| (d) Thin drafter FFN: keep half of each layer's neurons, one set per block, chosen from the block's gate activations | Tokens per round and priced tokens/s, 16 test prompts, two runs | Run 1: +0.00% (-1.71 to +1.59), priced +2.25% (+0.51 to +3.88). Run 2: -1.64%, priced +0.58% (-0.58 to +2.01) | Not resolved on its own |
| (e) Head preview: score all tokens through 512 directions, then fetch exact rows for each slot's best 1,024 | Same | Run 1: -0.21% (-0.92 to +0.47), priced +3.39%. Run 2: -0.41%, priced +3.51% (+2.85 to +3.94) | Small, survives |
| (d) and (e) together, run 2 | Tokens/s | **+4.43%** (+3.09 to +5.95) on the 16 test prompts, a second look after a change (validation tier); +4.57% (+1.35 to +7.83) on the 8 validation prompts; +4.97% (+3.56 to +6.50) with 256 preview directions | Point estimate under the 5% line, interval across it; an upper bound, because choosing neurons and tokens is not charged; stays on the card |

Two things are worth carrying forward.

**A tree built from an old block's leftover slots commits far less than a fresh one.** Reusing each block
until its 12 slots run out (4,109 reused rounds after 955 fresh ones, all 80 prompts) commits 1.693 tokens per
round, including the correction token the verifier supplies for free, against 4.34 for a fresh drafter pass
and the 3.641 a reused round needs to pay for itself. Split by depth (`reuse_depth.py`, run after the audit):
the first reuse after a fresh pass, with only one correction token missing, commits 1.969 tokens per round;
the second 1.711; later ones 1.567. Reusing exactly once after every fresh pass prices at -19.04%
(-20.11 to -18.02). Overlapped drafting that drafts a new block from a guessed anchor (`pearl`, `ssd` and
`dpara` in the ledger, at abstract depth) was not tested. So one missing correction token already halves a
leftover draft's worth; that counts against preparing the next draft before the correction is known, without
ruling out the published schemes.

**The drafter's FFN tolerates a half chosen from the current block, not a fixed half.** A fixed half changes
tokens per round by -17.09%; a half chosen from the block's gate activations by +0.00% and -1.64% in two runs,
with one set for all 13 rows of the block. That rule is CATS (`cats-contextually-aware-thresholding`, read),
and the gap between fixed and input-dependent sets is what Deja Vu (`deja-vu-contextual-sparsity`, read)
reports for target models; what is new here is a block-diffusion drafter at NF4/INT6 with one set per block.
The target's FFN was judged in `research/weight_sparse_verify_20261201` by agreement with its own output, a
stricter yardstick than the acceptance used here, so the two are not like for like. Every one of the
drafter's five layers matters: removing any single FFN changes tokens per round by -10.68% to -31.21%, and
any single attention output by -9.68% to -68.03%.

<!-- checks
5.6% = research/draft_economy_20261201/forecast.csv :: where pairs=3, rows_per_forecast=4 -> coverage_of_rounds * 100
31.3% = research/draft_economy_20261201/forecast.csv :: where pairs=24, rows_per_forecast=4 -> coverage_of_rounds * 100
1.693 = research/draft_economy_20261201/reuse.csv :: where gate_expected_drafts=0.0 -> tokens_per_reused_round
3.641 = research/draft_economy_20261201/replays.json :: reuse.break_even_tokens_in_a_reused_round
-0.00% = research/draft_economy_20261201/replays.json :: reuse.out_of_fold_gain_pct
-9.42% = research/draft_economy_20261201/shortlist.csv :: where frequent_tokens=16000 -> tokens_per_round_change_pct
-4.00% = research/draft_economy_20261201/shortlist.csv :: where frequent_tokens=32000 -> tokens_per_round_change_pct
+0.00% = research/draft_economy_20261201/drafter.csv :: where split=test, variant=gate@0.5 -> tokens_per_round_change_pct
-1.71 = research/draft_economy_20261201/drafter.csv :: where split=test, variant=gate@0.5 -> tpr_lo95
+1.59 = research/draft_economy_20261201/drafter.csv :: where split=test, variant=gate@0.5 -> tpr_hi95
+2.25% = research/draft_economy_20261201/drafter.csv :: where split=test, variant=gate@0.5 -> gain_pct
-0.21% = research/draft_economy_20261201/drafter.csv :: where split=test, variant=preview inputs/512/1024 -> tokens_per_round_change_pct
-0.92 = research/draft_economy_20261201/drafter.csv :: where split=test, variant=preview inputs/512/1024 -> tpr_lo95
+0.47 = research/draft_economy_20261201/drafter.csv :: where split=test, variant=preview inputs/512/1024 -> tpr_hi95
+3.39% = research/draft_economy_20261201/drafter.csv :: where split=test, variant=preview inputs/512/1024 -> gain_pct
+4.43% = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> gain_pct
+3.09 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> gain_lo95
+5.95 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> gain_hi95
-17.09% = research/draft_economy_20261201/drafter.csv :: where split=test, variant=static@0.5 -> tokens_per_round_change_pct
-10.68% = research/draft_economy_20261201/drafter.csv :: where split=test, variant=noffn 2 -> tokens_per_round_change_pct
-31.21% = research/draft_economy_20261201/drafter.csv :: where split=test, variant=noffn 0 -> tokens_per_round_change_pct
-9.68% = research/draft_economy_20261201/drafter.csv :: where split=test, variant=noattn 4 -> tokens_per_round_change_pct
-68.03% = research/draft_economy_20261201/drafter.csv :: where split=test, variant=noattn 0 -> tokens_per_round_change_pct
-1.37% = research/draft_economy_20261201/forecast.csv :: where pairs=1, rows_per_forecast=4 -> gain_pct_if_forecasts_were_perfect
-34.09% = research/draft_economy_20261201/forecast.csv :: where pairs=6, rows_per_forecast=12 -> gain_pct_if_forecasts_were_perfect
31,751 = research/draft_economy_20261201/shortlist.csv :: where frequent_tokens=32000 -> mean_shortlist_size ~ 0.5
-1.64% = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 -> tokens_per_round_change_pct
+0.51 = research/draft_economy_20261201/drafter.csv :: where split=test, variant=gate@0.5 -> gain_lo95
+3.88 = research/draft_economy_20261201/drafter.csv :: where split=test, variant=gate@0.5 -> gain_hi95
+0.58% = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 -> gain_pct
-0.58 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 -> gain_lo95
+2.01 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 -> gain_hi95
-0.41% = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=preview inputs/512/1024 -> tokens_per_round_change_pct
+3.51% = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=preview inputs/512/1024 -> gain_pct
+2.85 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=preview inputs/512/1024 -> gain_lo95
+3.94 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=preview inputs/512/1024 -> gain_hi95
+4.57% = research/draft_economy_20261201/drafter_combo.csv :: where split=validation, variant=gate@0.5 + preview inputs/512/1024 -> gain_pct
+1.35 = research/draft_economy_20261201/drafter_combo.csv :: where split=validation, variant=gate@0.5 + preview inputs/512/1024 -> gain_lo95
+7.83 = research/draft_economy_20261201/drafter_combo.csv :: where split=validation, variant=gate@0.5 + preview inputs/512/1024 -> gain_hi95
+4.97% = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/256/1024 -> gain_pct
+3.56 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/256/1024 -> gain_lo95
+6.50 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/256/1024 -> gain_hi95
4,109 = research/draft_economy_20261201/reuse.csv :: where gate_expected_drafts=0.0 -> reused_rounds
955 = research/draft_economy_20261201/reuse.csv :: where gate_expected_drafts=0.0 -> fresh_rounds
1.969 = research/draft_economy_20261201/reuse_depth.json :: policies.reuse_once.tokens_per_reused_round_by_depth["1"].tokens_per_round
1.711 = research/draft_economy_20261201/reuse_depth.json :: policies.reuse_until_empty.tokens_per_reused_round_by_depth["2"].tokens_per_round
1.567 = research/draft_economy_20261201/reuse_depth.json :: policies.reuse_until_empty.tokens_per_reused_round_by_depth["3"].tokens_per_round
-19.04% = research/draft_economy_20261201/reuse_depth.json :: policies.reuse_once.gain_pct
-20.11 = research/draft_economy_20261201/reuse_depth.json :: policies.reuse_once.gain_lo95
-18.02 = research/draft_economy_20261201/reuse_depth.json :: policies.reuse_once.gain_hi95
4.34 = research/draft_economy_20261201/replays.json :: reuse.baseline_tokens_per_round ~ 0.005
-->

### How the two survivors are priced

The combined variant streams the drafter's gate projections in full and half of the up and down weights
(4.29 ms saved), a 512-direction preview of the head, and exact head rows for the union of the 12 slots'
best 1,024 preview tokens. That union was measured: 3,173 rows on the test prompts, 2.5% of the vocabulary,
because neighbouring slots want the same tokens. The drafter pass falls from 31.48 ms to 19.80 ms. Tokens
per round change by -1.84%, so the round is 5.99% cheaper and commits slightly less: +4.43%. Only the bytes
streamed are priced. Choosing the neurons (a ranking of each layer's gate activations), choosing each slot's
1,024 tokens from the 128,256 preview scores, and fetching pieces one by one are charged nothing, so every
priced figure for (d) and (e) is an upper bound.

<!-- checks
3,173 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> mean_exact_head_rows ~ 0.5
19.80 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> draft_ms
-1.84% = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> tokens_per_round_change_pct
cr: _ = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 + preview inputs/512/1024 -> round_ms
c0: _ = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=control -> round_ms
5.99% = calc :: 100 * (1 - cr / c0) ~ 0.01
fm: _ = research/draft_economy_20261201/anatomy.json :: ffn_ms
4.29 = calc :: fm / 3 ~ 0.005
-->

## Basis

Llama-3.1-8B-Instruct target and the frozen DFlash drafter, both at NF4 weights and INT6 activations. MT-Bench
first turns, 160 tokens, user-only prompt. Tokens are an oracle replay against the target's own saved
answer with a 24-row DDTree; the unchanged decoder is scored on the same prompts in the same script, and
intervals are 95% bootstrap intervals over prompts. Prices are projections on the reference system (NF4,
32 GB/s, 64x64 array, Voyager `db08440`, 1,024-token prefix) through `lab/price.py`, with the drafter's
kernel groups taken from its saved compile.

- (a), (b), (c): CPU replays of the saved top-32 lists for all 80 prompts
  (`run_logs/dflash_topk_sphinx_20261113/topk.pt`). (b) chose its gate on four folds and scored the fifth.
  (c) counted its frequency table on four folds and scored the fifth.
- (d), (e): one A100 on Modal re-ran the drafter at every answer offset of 8 validation prompts (ids ending
  5) and 16 test prompts (ids ending 2 and 6). The neuron ranking and the preview directions were fitted on
  8 other prompts (ids ending 1). The first job scored every variant on the validation and test prompts
  together; settings were chosen on validation. The combined variant was added afterwards and scored in a
  second job on the same 24 prompts, so its test number is a second look after a change: validation tier
  under lab/PROTOCOL.md section 3. The unchanged decoder scored 4.1876 tokens per round on the test prompts
  in the first job and 4.2225 in the second (+0.83%), the batch-shape sensitivity of the simulation.
- Spend: [spend.json](spend.json).

<!-- checks
r1: 4.1876 = research/draft_economy_20261201/drafter.csv :: where split=test, variant=control -> tokens_per_round_24
r2: 4.2225 = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=control -> tokens_per_round_24
+0.83% = calc :: 100 * (r2 / r1 - 1) ~ 0.005
-->

## Limits

- (d) and (e) need controller features Sphinx does not have: fetching a chosen subset of FFN neurons, and
  fetching chosen rows of the output head. Both are **hypothetical hardware** on top of the projection.
  The preview's 512 directions are priced as weights streamed; they were not quantized here.
- The same variant gives slightly different tokens per round in two runs (gate-chosen half: +0.00% in the
  first run, -1.64% in the second, on the same 16 prompts). The simulation is sensitive to batch shape
  (see [the exactness study](../exact_tree_verify_20261201/README.md)), so effects of one or two percent are
  at its resolution. The combined +4.43% is a paired comparison inside one run; three rounds of 481 would
  move it across the 5% line.
- (c) used a frequency table counted on 64 prompts' draft lists and did not add the prompt's own tokens. A
  corpus-sized table would lose less; the published frequency-ranked vocabulary (`fr-spec`, abstract depth)
  was not tested. The preview in (e) replaced it because it is computed from the slot's own state.
- Prices for (d) and (e) charge no selection or fetch work (see the pricing section): upper bounds.
- (b) in the Answer table counts every reuse of a block until its slots run out; most of those rounds lack two
  or more correction tokens. The depth split above separates them.
- Every prompt has been used for tuning somewhere (lab/PROTOCOL.md section 3), so this is a development result.
- Nothing here changes the output: the drafter can only cost acceptance.

<!-- checks
-1.64% = research/draft_economy_20261201/drafter_combo.csv :: where split=test, variant=gate@0.5 -> tokens_per_round_change_pct
-->

## Reproduce

```bash
python research/draft_economy_20261201/anatomy.py
OMP_NUM_THREADS=1 python research/draft_economy_20261201/replays.py
(cd research/draft_economy_20261201 && OMP_NUM_THREADS=1 python reuse_depth.py)   # the depth split, under a minute
MODAL_PROFILE=ryan10035869 modal run --env main research/draft_economy_20261201/modal_draft.py
MODAL_PROFILE=ryan10035869 modal run --env main research/draft_economy_20261201/modal_draft.py --combo
cd research/draft_economy_20261201 && python analyze_drafter.py --test
```

The two replays take about a minute on one CPU thread. The two Modal runs took 349 and about 200 seconds of one
A100-80GB.
