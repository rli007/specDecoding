---
id: H33
title: A thinner DFlash plus a small add-on that sees the previous word
idea: A thinner DFlash plus an add-on that sees the previous word
proposed_by: claude
so_far: Planned; you said not now
cost: Under $1 to start, $10 cap
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: framed
rank: 5
updated: 2026-12-09
owner:
ceiling: Bound, nothing trained: two DFlash layers plus a word table draft in 19.13 ms against 31.48, giving +6.77% tokens/s at DFlash's accepted tokens and +17.45% at 10% more. The +20% bar needs 12% to 13% more.
prediction: Written before any training. Tokens per round at 24 rows on the 80 MT-Bench first turns, against the untouched DFlash drafter: (1) five frozen layers plus the better add-on, +4% to +9%; I give 50% that it beats the n-gram table of card H06 (+6.48%). (2) Two layers plus that add-on, 88% to 98% of DFlash; I give 35% that it is faster than five layers plus the same add-on, 5% that it reaches +20% tokens/s.
kill_if: Stage 1, the better add-on gives under +3% tokens per round at 24 rows on the 200 gate answers. Then close before stage 2. Stage 2, two layers plus the add-on commit under 93.4% of what five layers plus the same add-on commit, so the thinner drafter is slower. Then drop the thin half and move the add-on to card H06.
next: Owner's yes to write the training script (free) and run the smoke test (under $1). Stage 1 and stage 2 each need their own yes.
prior_art: treeflash, dspark, domino, dominotree, dforktree, dflash, redrafter
evidence: research/onchip_drafter_20261209
---

## Mechanism

`speedup = tokens per round x plain ms / (verify ms + draft ms)`. DFlash has two faults on this chip. Its five layers are
most of its 31.48 ms, because every layer's weights stream from DRAM. And it scores each draft position alone, so a tree
built from its scores joins words that do not go together ("New Angeles").

Two changes. **Thin:** two layers instead of five, which cuts draft ms. **Add-on:** a small network that rescores each
candidate given the word before it, which raises tokens per round. Binding resource: memory traffic, relieved by the
first and barely touched by the second. The output stays the 4-bit target's, since it still checks every word.

The add-on must be small in bytes, and the published one for trees is not. TreeFlash's corrects the drafter's state, so
the 263 MB output head streams a second time: at least 12.65 ms here, which takes +6.49% more tokens to repay. Two
byte-light forms, both writing to the scores through their own rank-256 table:

- **word table** (DSpark's): previous word's row times the table. 0.51 ms.
- **gated** (ours): the drafter's state and the previous word's embedding through a 256-wide gate, then the table. Sees
  the context as TreeFlash's does, in 18.5 MB. 0.58 ms, repaid by +0.3% more tokens.

Prices assume at most 64 (position, previous word) pairs, one full array pass. Vector-unit work is not priced. Control:
the saving should shrink as bandwidth grows.

<!-- checks
31.48 = research/onchip_drafter_20261209/hybrid.json :: dflash_ms
263 = research/onchip_drafter_20261209/addon.json :: weights_mb.output_head
12.65 = research/onchip_drafter_20261209/addon.json :: add_ons.treeflash.ms
+6.49% = research/onchip_drafter_20261209/addon.json :: add_ons.treeflash.more_tokens_to_break_even_pct
0.51 = research/onchip_drafter_20261209/addon.json :: add_ons.table.ms
18.5 = research/onchip_drafter_20261209/addon.json :: weights_mb.gated
0.58 = research/onchip_drafter_20261209/addon.json :: add_ons.gated.ms
+0.3% = research/onchip_drafter_20261209/addon.json :: add_ons.gated.more_tokens_to_break_even_pct
-->

## Ceiling

Two layers plus a word table: 19.13 ms, +6.77% tokens/s at DFlash's accepted tokens, +17.45% at 10% more, -3.91% at 10%
fewer. Two layers break even at 93.69% of DFlash's tokens per round, and beat five layers plus the same add-on only
above 93.41% of theirs. Layers are assumed to cost the same each.

<!-- checks
19.13 = research/onchip_drafter_20261209/hybrid.json :: layers["2"].draft_ms
+6.77% = research/onchip_drafter_20261209/hybrid.json :: layers["2"].gain_pct_by_acceptance["1"]
+17.45% = research/onchip_drafter_20261209/hybrid.json :: layers["2"].gain_pct_by_acceptance["1.1"]
-3.91% = research/onchip_drafter_20261209/hybrid.json :: layers["2"].gain_pct_by_acceptance["0.9"]
93.69% = research/onchip_drafter_20261209/addon.json :: thin["2"].share_of_dflash_tokens_to_break_even_pct
93.41% = research/onchip_drafter_20261209/addon.json :: share_of_5_layer_plus_add_on_tokens_for_2_layers_to_win_pct
-->

## Prior art

- `treeflash` (read): the same idea for trees, on DFlash. +7.5% tokens per round over DDTree at 16 nodes, +12.4% at 64,
  unquantized Qwen3. Freezing DFlash and training only the add-on kept nearly all of it.
- `dspark` (read): the word table, on chains. Its 2-layer version beats a 5-layer DFlash in accepted length on Qwen3-4B.
- `domino` (abstract), `dominotree` (read): a recurrent add-on, then trees on it. `dforktree` (read): counted word
  patterns instead of a trained add-on; our replay of it gave +6.48% at 24 rows (card H06).
- `redrafter` (read): word by word only.

Every part is published. What none of them does: choose the drafter's size and the add-on's form by the bytes they
stream, with a 4-bit target. That is the claim available, and it needs the size-against-speed curve to carry it.

<!-- checks
+7.5% = lab/papers/treeflash.md :: "+7.5% tokens per round"
+12.4% = lab/papers/treeflash.md :: "+12.4% and +9.1% at 64"
+6.48% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> gain_vs_ddtree_same_rows_pct
-->

## Plan

Two stages, so the cheap half can stop the dear half. One A100-80GB at about $3 an hour. All costs are estimates until
the smoke test times a step. **Cap: $10 in all**, set by each job's time limit; every step is saved to the volume, so a
cut-off loses nothing (card H32's run was cut off and went over).

**Text.** 4,000 of the 10,000 saved answers of the unquantized model (2,400 chat, 800 maths, 800 code): 3,600 to train, 200
to stop early, 200 for the gates. Only the answers were saved. Their prompts are rebuilt by `generate.py` with the same
seed, and each pair is checked by how likely the target finds the answer's first words. If the pairs do not match, write
the answers again (about $0.60). None is MT-Bench.

**Teacher.** The 4-bit target, as deployed, reads each prompt and answer once. Saved: the five layers' states DFlash reads,
and the target's own next word at every position. That word is the label.

| Stage | What runs | Trains | Cost |
|---|---|---|---|
| Smoke | 20 answers: prompts match, untouched DFlash reproduces its saved lists, loss falls, time per step | a few steps | under $1 |
| 1. Add-on | DFlash frozen, five layers. Its 12 states at 16 random points per answer are computed once and reused | word table; gated add-on | $2 to $4 |
| 2. Thin | copy DFlash, keep layers 1 and 2, then train with the better add-on and without it; the same for all five layers | the layers (386M weights for two) and the add-on | $3 to $5 |

Stage 2's four arms separate the causes: two or five layers, with or without the add-on, same text and steps.
**Stage 2 is a short fine-tune of copied drafter layers, at the edge of the owner's "no full drafter training" rule, so it
needs an explicit yes.** Stage 1 trains only a drafter head, which the rule allows.

**Training.** Cross-entropy on the next 12 words, with the correct previous word given. AdamW, up to three passes over the
text, stopped on the 200 early-stop answers. Quantized to 4 bits before scoring, like the deployed drafter.

**Scoring.** Each version's top-32 lists and add-on scores at every position of the 80 saved 4-bit answers come home, then
free replay: 24-row tree, `lab/price.py`, paired bootstrap over prompts. Compared with untouched DFlash, and with the n-gram
table of card H06, which used the same text. Development tier: these prompts have been tuned on before.

**If both stages pass:** the size curve (one, two, three, five layers) at 32 and 64 GB/s, then compile the drafter.

**Main risks.** Too little text: TreeFlash used 100,000 samples and DSpark 1.3 million, though both suggest the add-on
needs little when DFlash is already trained. Two layers may lose more than the add-on returns. And the add-on overlaps
with the n-gram table, which is free.

## Log

- 2026-12-09: framed at the owner's request ("Yes, write it"), from card H27's hybrid. TreeFlash was found and read while
  writing it; the plan was split in two because TreeFlash shows the add-on trains with DFlash frozen. Nothing has run.
