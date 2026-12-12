---
id: H39
title: Let the 1B chooser add its own guesses as well as rank the drafter's
idea: The 1B model already works out its own best guesses. Use them, and stop throwing them away
proposed_by: claude
so_far: Replay with compiled prices: +17.5% on fresh locked prompts (14.7 to 20.2) and +16.8% on the old 80; the tiny judge alone gives +12.9% and +11.0%. Under the +20% bar
cost: About $5 for a cheaper reader (card H35, in its own session)
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: framed
rank: 1
updated: 2026-12-11
owner:
ceiling: If the 1B's list always held the right token that the drafter's top 16 lacks, +22.83% tokens/s when a suggested token cannot grow and +28.21% when the branch below it grows by the tiny judge (oracle replay that peeks, up to 64 rows, one seed). The champion is +13.52%.
prediction: Written before the Modal run and before any arm was replayed. NF4 target, 32 GB/s, 80 MT-Bench first turns, out of fold, up to 64 rows with the 1% stop rule, tokens/s over today's decoder. Arm A (the drafter's top 16 plus the 1B's top 4; a suggested token cannot grow), +15.5% to +17.5%, with 5.88 to 5.98 tokens per round and 84.2% to 84.7% acceptance per token. Arm B (A, and branches the 1B has not read grow by the tiny judge), +17% to +21%. Control C (the champion with the same growth and no suggestions), +13.8% to +15.3%. I give 75% that A passes the kill rule, 35% that B reaches +20%, and under 5% that A does.
kill_if: Neither A nor B is half a point of tokens/s above the champion at three seeds with a paired interval over it that excludes zero. Then the 1B's own guesses do not earn their rows, and the list has to be fixed in the drafter (card H19).
next: The owner's choice. (a) A reader cheaper than the 1B (card H35, being framed in its own session since 2026-12-11). (b) Ask the 1B only where it helps: on summaries it does worse than the tiny judge on both halves; develop that on the open half. (c) A row in CLAIMS.md for a gain under the bar. This card has looked at the locked half twice; a third look would mean little.
prior_art: treegraft-adaptive-multi-drafter-graftin, strong-drafts-need-compact-memories-long, specmquant, ml-specqd, trispec-ternary-speculative-decoding-via, weaver
evidence: research/tree_picker_20261209
---

From the owner's question of 2026-12-09, how to reach 88% acceptance per token. Perfect picking from the drafter's top 16 gives
87.7%, so a picker alone cannot get there; the list has to improve. The squeezed 1B (card H37) reads every guess and computes
its own favourite next tokens at no extra time, and only its scores of the drafter's 16 are kept. About 9 of every 100 tokens
it tries are outside that 16.

<!-- checks
87.7% = research/branch_judge_20261209/breakdown.json :: funnel["perfect, top 16"].of_tries_pct.chosen
-->

## Mechanism

Each round the 1B reads 63 guesses in one pass and scores the drafter's top 16 after each. The change: after each guess it
has read, its own top 4 tokens join the candidates. Tokens per round rise. Draft ms do not move, because the 1B's output
head is already streamed (the 4.353 ms term of `helper_ms`; corrected 2026-12-10: that term is the head for one row, and
its 64 rows are not charged). Binding resource: memory traffic, untouched.
Not priced: finding the top 4 of 128,256 scores on each of 64 rows, which is controller work (CLAIMS.md B3).

One limit was missed when the idea was written down. A suggested token is outside the drafter's top 16, so it is not among
the 63 guesses and the 1B has not read the branch below it. If the token is right, the round ends one token later. The
earlier line "half of them recovered would mean about 88%" counted the recovered token and not the failed try after it. So
there are two arms: A, where a suggested token ends its branch, and B, where the branch below it grows on the tiny judge's
chances (the drafter's lists and word pairs, which need no reading). B changes a second thing, so control C applies the same
growth to the champion without suggestions.

<!-- checks
4.353 = research/tree_picker_20261209/h39_price.py :: "+ 4.353 +"
-->

## Ceiling

Two replays that peek: wherever the branch is right so far, the 1B has read it and the right token is outside the drafter's
top 16, the token is offered as a sure guess. Same bench, prices and prompts as the champion; one seed.

| | Tokens per round | Acceptance per token | Rows a round | Tokens/s gain |
|---|---:|---:|---:|---:|
| Champion, `squeezed_1b` (three seeds) | 5.7395 | 83.7% | 27.9 | +13.52% |
| Every such token suggested; it cannot grow | 6.2379 | 85.3% | 29.2 | +22.83% |
| The same, and unread branches grow by the tiny judge | 6.8432 | 87.2% | 42.7 | +28.21% |

Both pass the +20% bar, so the run is worth its cost. The second ceiling includes whatever the growth is worth by itself,
which control C measures.

<!-- checks
5.7395 = research/tree_picker_20261209/results.csv :: where picker=squeezed_1b, rows_asked=64, seeds=3 -> tokens_per_round
83.7% = research/tree_picker_20261209/results.csv :: where picker=squeezed_1b, rows_asked=64, seeds=3 -> acceptance_per_token_pct
27.9 = research/tree_picker_20261209/results.csv :: where picker=squeezed_1b, rows_asked=64, seeds=3 -> rows
+13.52% = research/tree_picker_20261209/results.csv :: where picker=squeezed_1b, rows_asked=64, seeds=3 -> gain_pct
6.2379 = research/tree_picker_20261209/results.csv :: where picker=suggest_ceiling, rows_asked=64, seeds=1 -> tokens_per_round
85.3% = research/tree_picker_20261209/results.csv :: where picker=suggest_ceiling, rows_asked=64, seeds=1 -> acceptance_per_token_pct
29.2 = research/tree_picker_20261209/results.csv :: where picker=suggest_ceiling, rows_asked=64, seeds=1 -> rows
+22.83% = research/tree_picker_20261209/results.csv :: where picker=suggest_ceiling, rows_asked=64, seeds=1 -> gain_pct
6.8432 = research/tree_picker_20261209/results.csv :: where picker=suggest_grow_ceiling, rows_asked=64, seeds=1 -> tokens_per_round
87.2% = research/tree_picker_20261209/results.csv :: where picker=suggest_grow_ceiling, rows_asked=64, seeds=1 -> acceptance_per_token_pct
42.7 = research/tree_picker_20261209/results.csv :: where picker=suggest_grow_ceiling, rows_asked=64, seeds=1 -> rows
+28.21% = research/tree_picker_20261209/results.csv :: where picker=suggest_grow_ceiling, rows_asked=64, seeds=1 -> gain_pct
-->

## Prior art

Surveyed on 2026-12-11 (`/survey`, two passes, discovery on; records in `lab/papers/`). **The mechanism is published.**
`treegraft-adaptive-multi-drafter-graftin` (read): a stronger same-family model rescores a cheaper drafter's candidates and
grafts its own guesses into one shared tree, which the target verifies once with the output unchanged. Llama 3.2 1B is
among its middle drafters and Llama 3.1 8B among its targets. It differs from this card in what feeds and reads the tree:
an n-gram table as the cheap drafter rather than a block drafter, a middle-model pass per frontier node rather than one
pass over the tree, ranking by path score alone rather than a trained judge, no DDTree baseline, and no quantization or
memory-bound hardware stated (GPUs). A learned scheduler calls the middle model only where it predicts a gain.
`strong-drafts-need-compact-memories-long` (read) publishes a short window as what makes a draft model cheap (chains, long
context). Earlier records: `specmquant` and `ml-specqd` (read) put a middle model between the drafter and the target that
writes tokens of its own; `trispec-ternary-speculative-decoding-via` (read) lets a smaller model accept drafts itself,
which changes the output; `weaver` (read) re-ranks DFlash's own top tokens and adds none. What is left to this card is not
the mechanism but its behaviour where reading weights is the cost: a 4-bit target, a block drafter, a trained judge, a
compiled price, and a helper that pays only with a short cache.

## Plan

1. Free: the two ceilings above (done).
2. One Modal A10 run, about $0.10, 15-minute timeout, after a two-prompt smoke test: `research/tree_picker_20261209/helper_modal.py`.
   Llama 3.2 1B at 4 bits looking back 128 tokens, raw forward passes, no training. It saves the scores of the drafter's top
   16 as before, and the 1B's own top 16 after every guess.
3. Free replays in `harness.py`, five folds by prompt, today's decoder scored in the same call: A, B and C with one seed,
   then any that is half a point over the champion with three seeds against it.

Limits known beforehand: the 80 prompts are worn (five experiments on them before this card); the 1B's time is an estimate
from one compile; a suggestion costs a tree row like any guess, and the top-4 search is not priced.

## Log

- 2026-12-09: framed. Ceilings computed (two free replays). Prediction and kill rule written before the Modal run.
- 2026-12-09: run, on the owner's "Yes, run H39". One Modal A10: a two-prompt smoke test (27 seconds), then the 80 prompts
  (81 seconds); about $0.04 by my estimate. The scores it shares with the earlier run are identical. Then three free replays,
  each with three seeds against the champion at the same tree size (`research/tree_picker_20261209/h39.json`).

  | Arm | Tokens per round | Acceptance per token | Rows a round | Tokens/s gain | Over the champion | Predicted |
  |---|---:|---:|---:|---:|---:|---|
  | A, the 1B's top 4 join the candidates | 6.012 | 84.7% | 34.1 | +16.24% (+14.55 to +17.88) | +2.39% (+1.57 to +3.23) | +15.5% to +17.5% |
  | B, A and unread branches grow | 6.4549 | 86.2% | 49.1 | +18.21% (+16.33 to +19.97) | +4.13% (+2.88 to +5.42) | +17% to +21% |
  | C, growth without suggestions | 6.0402 | 84.9% | 38.4 | +14.91% (+13.22 to +16.51) | +1.22% (+0.30 to +2.19) | +13.8% to +15.3% |

  The kill rule is not met: A and B are each more than half a point over the champion and their intervals exclude zero. All
  three are inside the predicted ranges, and B did not reach +20%. B is the new champion of the tree picker.
- 2026-12-09: why it works, from the same saved data (`research/tree_picker_20261209/h39_lists.json`). Where the drafter's top
  16 lacks the right token, the 1B's top 4 holds it 86.8% of the time and its first choice 62.2%, counted after the true
  words at every slot. So with the 1B the list is no longer the limit. What limits it is that the 1B scores only the 63
  guesses it read, and that B checks 49 rows a round under a size rule chosen for a 28-row tree.
- 2026-12-09: the owner's "Yes, retune it": set the tree size rule again for arm B, one free laptop replay
  (`research/tree_picker_20261209/stop_sweep.py`). Written before it ran. A grid of stops from 0.005 to 0.03; each fifth of the
  prompts uses the stop that is best on the other four fifths, so the knob is not chosen on the prompts it is scored on.
  Prediction: the stop chosen stays between 0.01 and 0.02 and the gain moves from +18.21% to between +18.2% and +18.8%; 15%
  that it is kept, 5% that it reaches +20%. Dropped if it is not half a point over arm B at 0.01 with an interval above zero.

<!-- checks
6.012 = research/tree_picker_20261209/h39.json :: pickers.suggest_1b.tokens_per_round
84.7% = research/tree_picker_20261209/h39.json :: pickers.suggest_1b.acceptance_per_token_pct
34.1 = research/tree_picker_20261209/h39.json :: pickers.suggest_1b.rows
+16.24% = research/tree_picker_20261209/h39.json :: pickers.suggest_1b.gain_pct
+14.55 = research/tree_picker_20261209/h39.json :: pickers.suggest_1b.lo95
+17.88 = research/tree_picker_20261209/h39.json :: pickers.suggest_1b.hi95
+2.39% = research/tree_picker_20261209/h39.json :: pickers.suggest_1b.over_pct
+1.57 = research/tree_picker_20261209/h39.json :: pickers.suggest_1b.over_lo95
+3.23 = research/tree_picker_20261209/h39.json :: pickers.suggest_1b.over_hi95
6.4549 = research/tree_picker_20261209/h39.json :: pickers.suggest_1b_grow.tokens_per_round
86.2% = research/tree_picker_20261209/h39.json :: pickers.suggest_1b_grow.acceptance_per_token_pct
49.1 = research/tree_picker_20261209/h39.json :: pickers.suggest_1b_grow.rows
+18.21% = research/tree_picker_20261209/h39.json :: pickers.suggest_1b_grow.gain_pct
+16.33 = research/tree_picker_20261209/h39.json :: pickers.suggest_1b_grow.lo95
+19.97 = research/tree_picker_20261209/h39.json :: pickers.suggest_1b_grow.hi95
+4.13% = research/tree_picker_20261209/h39.json :: pickers.suggest_1b_grow.over_pct
+2.88 = research/tree_picker_20261209/h39.json :: pickers.suggest_1b_grow.over_lo95
+5.42 = research/tree_picker_20261209/h39.json :: pickers.suggest_1b_grow.over_hi95
6.0402 = research/tree_picker_20261209/h39.json :: pickers.squeezed_1b_grow.tokens_per_round
84.9% = research/tree_picker_20261209/h39.json :: pickers.squeezed_1b_grow.acceptance_per_token_pct
38.4 = research/tree_picker_20261209/h39.json :: pickers.squeezed_1b_grow.rows
+14.91% = research/tree_picker_20261209/h39.json :: pickers.squeezed_1b_grow.gain_pct
+13.22 = research/tree_picker_20261209/h39.json :: pickers.squeezed_1b_grow.lo95
+16.51 = research/tree_picker_20261209/h39.json :: pickers.squeezed_1b_grow.hi95
+1.22% = research/tree_picker_20261209/h39.json :: pickers.squeezed_1b_grow.over_pct
+0.30 = research/tree_picker_20261209/h39.json :: pickers.squeezed_1b_grow.over_lo95
+2.19 = research/tree_picker_20261209/h39.json :: pickers.squeezed_1b_grow.over_hi95
86.8% = research/tree_picker_20261209/h39_lists.json :: groups["all slots"].of_those_in_1b_top_4_pct
62.2% = research/tree_picker_20261209/h39_lists.json :: groups["all slots"].of_those_in_1b_top_1_pct
-->

- 2026-12-09: the retune ran (one laptop job, three seeds, `research/tree_picker_20261209/h39_stop.json`). Every fifth of the
  prompts chose a stop of 0.02.

  | Stop | Tokens per round | Acceptance per token | Rows a round | Tokens/s gain | Over the 0.01 rule |
  |---|---:|---:|---:|---:|---:|
  | 0.005 | 6.5935 | 86.5% | 60.2 | +16.12% | -1.77% |
  | 0.01 (arm B above) | 6.4549 | 86.2% | 49.1 | +18.21% | |
  | 0.02, the out-of-fold choice | 6.1702 | 85.4% | 32.6 | +19.99% (+18.26 to +21.70) | +1.51% (+0.63 to +2.31) |
  | 0.03 | 5.9665 | 84.8% | 25.2 | +19.23% | +0.86% |

  Kept: more than half a point over arm B at 0.01, interval above zero. The stop landed where predicted; the gain did not (I
  said +18.2% to +18.8%, and gave 15% that it would be kept). It is at the +20% bar and not over it, and these prompts have
  now been used for nine experiments since the last fresh set, so nothing more should be tried on them.

<!-- checks
6.5935 = research/tree_picker_20261209/h39_stop.json :: grid["0.005"].tokens_per_round
86.5% = research/tree_picker_20261209/h39_stop.json :: grid["0.005"].acceptance_per_token_pct
60.2 = research/tree_picker_20261209/h39_stop.json :: grid["0.005"].rows
+16.12% = research/tree_picker_20261209/h39_stop.json :: grid["0.005"].gain_pct
-1.77% = research/tree_picker_20261209/h39_stop.json :: grid["0.005"].over_pct
6.1702 = research/tree_picker_20261209/h39_stop.json :: out_of_fold.tokens_per_round
85.4% = research/tree_picker_20261209/h39_stop.json :: out_of_fold.acceptance_per_token_pct
32.6 = research/tree_picker_20261209/h39_stop.json :: out_of_fold.rows
+19.99% = research/tree_picker_20261209/h39_stop.json :: out_of_fold.gain_pct
+18.26 = research/tree_picker_20261209/h39_stop.json :: out_of_fold.lo95
+21.70 = research/tree_picker_20261209/h39_stop.json :: out_of_fold.hi95
+1.51% = research/tree_picker_20261209/h39_stop.json :: out_of_fold.over_pct
+0.63 = research/tree_picker_20261209/h39_stop.json :: out_of_fold.over_lo95
+2.31 = research/tree_picker_20261209/h39_stop.json :: out_of_fold.over_hi95
5.9665 = research/tree_picker_20261209/h39_stop.json :: grid["0.03"].tokens_per_round
84.8% = research/tree_picker_20261209/h39_stop.json :: grid["0.03"].acceptance_per_token_pct
25.2 = research/tree_picker_20261209/h39_stop.json :: grid["0.03"].rows
+19.23% = research/tree_picker_20261209/h39_stop.json :: grid["0.03"].gain_pct
+0.86% = research/tree_picker_20261209/h39_stop.json :: grid["0.03"].over_pct
-->

- 2026-12-10: the job for the one look is written, at the owner's "Yes, write it": `research/tree_picker_20261209/locked_modal.py`
  runs the logic of `fresh.py` on Modal, so the locked half never reaches the laptop. Not run. Nothing is fitted on the fresh
  prompts: the pickers are fitted on the old 80, and the pickers scored, the tree size rule and the seeds are frozen in
  `fresh.py`. Checked on the laptop on the old prompts (`python fresh.py --check`): fold by fold it gives +19.99% again,
  and it rebuilds the saved 63-guess pools to within a few guesses. The Modal glue itself is untested until the smoke test.
- 2026-12-10: **prediction for the look, written before any run of that job.** Tokens/s over today's decoder on the same
  prompts, NF4 target, 32 GB/s, `suggest_1b_grow` at a 2% stop. Locked half, pooled (80 prompts): +14% to +19%. I give 10%
  that it is at or above +20%, 35% that its interval contains +20%, and 97% that the interval excludes zero. By source: the
  Vicuna-bench questions +16% to +21%; the news summaries the lowest of the four, +5% to +14%, because the 1B looks back 128
  tokens and cannot see the article. `judge_look`, with no extra model, +8% to +12% pooled.
  **What each outcome means, also fixed now.** Under +10% on the locked half: the result on the old prompts was mostly fitted
  to them, and nothing more is built on this picker until the open half shows why. From +10% to +20%: the gain is real and
  under the bar, and the way past it is a cheaper reader (card H35). At or above +20% with the lower end of the interval above
  +15%: it goes into CLAIMS.md as the first lossless method result, still an oracle replay. The old-prompt number is retired
  either way.
- 2026-12-10: the ask, in five lines. *What runs:* `locked_modal.py --limit 4` (four open prompts), then `--card H39` (all 160;
  the locked 80 are the headline, the open 80 a second fresh sample). *Why this:* it is the only test of the picker on prompts
  that no choice has seen. *Command:* `MODAL_PROFILE=ryan10035869 modal run --env main research/tree_picker_20261209/locked_modal.py --card H39`.
  *Cost:* cents for the smoke test, then about $0.30 by my estimate; the timeouts cap it at $1.33. *What ends it:* the outcomes
  above. A second look by this card is refused by the job unless forced, and would be validation tier.

- 2026-12-10: **the look**, on the owner's "Yes, start it". The frozen code and the prediction were committed first
  (`a9a18a5`). The first smoke test failed before any scoring (the tokenizer load asked the network); a one-line fix
  (`855c1f3`) changed nothing that is scored, and the second smoke test passed on four open prompts. Then one run of
  `locked_modal.py --card H39`: 15 minutes, about $0.16 by my estimate. Pickers fitted on the old 80 prompts only; today's
  24-row decoder replayed on the same prompts. Oracle replay; the 1B's time is an estimate.

  | Fresh prompts | Prompts | Today: tokens per round | Tiny judge alone | Picker: tokens per round | Picker: tokens/s gain | Predicted |
  |---|---:|---:|---:|---:|---:|---|
  | **Locked half** | 80 | 4.651 | +13.16% | 6.647 | **+20.78%** (+17.89 to +23.51) | +14% to +19% |
  | Open half | 80 | 4.576 | +13.20% | 6.612 | +22.31% (+19.70 to +24.86) | |
  | Both | 160 | 4.613 | +13.18% | 6.630 | +21.54% (+19.73 to +23.42) | |
  | Locked: Vicuna bench | 38 | 4.343 | +11.85% | 6.384 | +23.45% (+21.36 to +25.53) | +16% to +21% |
  | Locked: SVAMP | 14 | 4.831 | +16.41% | 8.290 | +44.07% (+38.49 to +50.58) | |
  | Locked: HumanEval | 14 | 6.832 | +17.33% | 9.493 | +16.90% (+9.61 to +24.18) | |
  | Locked: CNN/DailyMail | 14 | 3.867 | +12.47% | 4.701 | +5.19% (+1.22 to +9.52) | +5% to +14%, the lowest |

  **Against the prediction.** The locked half came out above my range; I had given 10% to +20% or more. The chat questions
  and the tiny judge alone (predicted +8% to +12%) were above theirs too. The summaries were the lowest, as predicted, at the
  bottom of the range. So the result on the old prompts was not fitted to them.
  **Under the rule fixed beforehand** it qualifies for CLAIMS.md: at or above +20%, lower end above +15%. The repo's own
  rule puts an audit before a headline changes, so CLAIMS.md is not edited yet.
  **What it depends on.** The mix of tasks. Without the arithmetic problems the locked half reads +18.42%; without the
  summaries, +24.70% (`fresh_look_H39_mix.json`; arithmetic on the groups, no interval). On code the 1B adds nothing to the
  tiny judge, and on summaries it does worse than the judge alone: it looks back 128 tokens, cannot see the article, and
  costs its 28 ms all the same.

<!-- checks
4.651 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.today.tokens_per_round
+13.16% = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.judge_look.gain_pct
6.647 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.suggest_1b_grow.tokens_per_round
+20.78% = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.suggest_1b_grow.gain_pct
+17.89 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.suggest_1b_grow.lo95
+23.51 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.suggest_1b_grow.hi95
4.576 = research/tree_picker_20261209/fresh_look_H39.json :: groups.open.today.tokens_per_round
+13.20% = research/tree_picker_20261209/fresh_look_H39.json :: groups.open.judge_look.gain_pct
6.612 = research/tree_picker_20261209/fresh_look_H39.json :: groups.open.suggest_1b_grow.tokens_per_round
+22.31% = research/tree_picker_20261209/fresh_look_H39.json :: groups.open.suggest_1b_grow.gain_pct
+19.70 = research/tree_picker_20261209/fresh_look_H39.json :: groups.open.suggest_1b_grow.lo95
+24.86 = research/tree_picker_20261209/fresh_look_H39.json :: groups.open.suggest_1b_grow.hi95
4.613 = research/tree_picker_20261209/fresh_look_H39.json :: groups["both halves"].today.tokens_per_round
+13.18% = research/tree_picker_20261209/fresh_look_H39.json :: groups["both halves"].judge_look.gain_pct
6.630 = research/tree_picker_20261209/fresh_look_H39.json :: groups["both halves"].suggest_1b_grow.tokens_per_round
+21.54% = research/tree_picker_20261209/fresh_look_H39.json :: groups["both halves"].suggest_1b_grow.gain_pct
+19.73 = research/tree_picker_20261209/fresh_look_H39.json :: groups["both halves"].suggest_1b_grow.lo95
+23.42 = research/tree_picker_20261209/fresh_look_H39.json :: groups["both halves"].suggest_1b_grow.hi95
4.343 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, vicuna_bench"].today.tokens_per_round
+11.85% = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, vicuna_bench"].judge_look.gain_pct
6.384 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, vicuna_bench"].suggest_1b_grow.tokens_per_round
+23.45% = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, vicuna_bench"].suggest_1b_grow.gain_pct
+21.36 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, vicuna_bench"].suggest_1b_grow.lo95
+25.53 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, vicuna_bench"].suggest_1b_grow.hi95
4.831 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, svamp"].today.tokens_per_round
+16.41% = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, svamp"].judge_look.gain_pct
8.290 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, svamp"].suggest_1b_grow.tokens_per_round
+44.07% = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, svamp"].suggest_1b_grow.gain_pct
+38.49 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, svamp"].suggest_1b_grow.lo95
+50.58 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, svamp"].suggest_1b_grow.hi95
6.832 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, humaneval"].today.tokens_per_round
+17.33% = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, humaneval"].judge_look.gain_pct
9.493 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, humaneval"].suggest_1b_grow.tokens_per_round
+16.90% = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, humaneval"].suggest_1b_grow.gain_pct
+9.61 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, humaneval"].suggest_1b_grow.lo95
+24.18 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, humaneval"].suggest_1b_grow.hi95
3.867 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, cnn_dailymail"].today.tokens_per_round
+12.47% = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, cnn_dailymail"].judge_look.gain_pct
4.701 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.tokens_per_round
+5.19% = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.gain_pct
+1.22 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.lo95
+9.52 = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.hi95
+18.42% = research/tree_picker_20261209/fresh_look_H39_mix.json :: locked.suggest_1b_grow.without_svamp_gain_pct
+24.70% = research/tree_picker_20261209/fresh_look_H39_mix.json :: locked.suggest_1b_grow.without_cnn_dailymail_gain_pct
$0.16 = research/tree_picker_20261209/spend.json :: jobs[4].estimated_usd
-->

- 2026-12-10: audited, on the owner's "Yes, audit it" (`/audit`, six lenses; a first attempt died on a network error before it
  read anything): **77 objections, 57 fixed, 20 recorded under Limits.** A second checker upheld 17 and dismissed none. No
  headline number disagrees with its file. What changes:
  - **The result does not go into CLAIMS.md, and I withdraw "qualifies".** The rule I fixed before the look counted the gain
    as charged. The 1B's 28.1 ms is not from `lab/price.py`: `helper_ms` stretches a one-row compile to 64 rows and assumes
    a 128-slot cache that no compile has. At the compiled 2,048 slots the same formula gives 50.5 ms, and the champion
    reads +10.08% on the locked half, below the tiny judge alone at +13.16%.
  - **One sentence of my Mechanism section was wrong** and is corrected above: the 4.353 ms is the 1B's head for one row.
    With the head on 64 rows and the log-softmax over the vocabulary, the audit's arithmetic adds 1.31 to 1.82 ms a round,
    which takes the as-charged +20.78% to between +19.83% and +20.10%.
  - **What stands,** in replay: 6.647 tokens per round against 4.651 on the locked half, and the tiny judge alone at +13.16%
    (+11.79 to +14.66), with its 0.5 ms scorer and its table assumed.
  - **Also recorded:** same output is assumed (CLAIMS.md B2); the 1B was scored and priced at different precisions; today's
    tree never gets the size rule; a final empty round is charged unevenly; the word-pair table's overlap with the fresh
    answers is not measured; "on code the 1B adds nothing" held on one half only; no survey for the mechanism.
  All of it is in `research/tree_picker_20261209/README.md` (Answer, Basis, Limits) and `h39_price.json`.

<!-- checks
28.1 = research/tree_picker_20261209/h39_price.json :: helper_ms_charged_128_slots
50.5 = research/tree_picker_20261209/h39_price.json :: helper_ms_at_2048_slots
+10.08% = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].gain_pct_helper_at_2048_slots
+13.16% = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.judge_look.gain_pct
1.31 = research/tree_picker_20261209/h39_price.json :: unpriced_work_low_ms
1.82 = research/tree_picker_20261209/h39_price.json :: unpriced_work_high_ms
+20.78% = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].gain_pct_as_charged
+19.83% = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].gain_pct_with_unpriced_work_high
+20.10% = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].gain_pct_with_unpriced_work_low
6.647 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.suggest_1b_grow.tokens_per_round
4.651 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.today.tokens_per_round
+11.79 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.judge_look.lo95
+14.66 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.judge_look.hi95
-->

- 2026-12-10: what a real price for the 1B would take, on the owner's "Yes, look into it". Reading only; nothing ran.
  - **The profiler can already do it.** `research/fig2_sphinx_calibrated_20261103/profile_target.py --kind draft` is how the
    one saved 1B compile was made (one row, 1,024-token prefix, 2,048 slots, 29.388 ms). It takes `--tokens` for rows,
    `--context` for the prefix and `--cache-slots`. That compile took 34 seconds; the 8B's 64-row compile took 67.
  - **Why smaller caches were called impossible.** The compiler sizes a cache as the prefix plus whole windows. The earlier
    study kept the 1,024-token prefix, so 1,152 slots was its floor. A short cache needs a short prefix: 128 tokens plus one
    128-slot window for the 64 rows is 256 slots. No saved compile uses another prefix, so it may be refused.
  - **The plan** (`research/tree_picker_20261209/compile_1b.py`, written, not run): one row at 2,048 slots as a control; 64
    rows at 2,048 slots; 64 rows and one row with a 128-token prefix and 256 slots.
  - **Still not covered by any compile:** the log-softmax over the vocabulary on 64 rows, the search for the 1B's top 4, and
    the rows the 1B needs to catch up on accepted tokens it never read (its own suggestions and the branches the tiny judge
    grew). The replay gives the 1B a complete cache for free.
- 2026-12-10: **prediction, written before any compile.** 64 rows at 2,048 slots: 47 to 58 ms (the formula says 50.5). 64
  rows at 256 slots: 29 to 34 ms, if it builds; I give 70% that it builds. The formula gives 29.57 ms at 256 slots, and
  the locked half reads +20% only at 29.58 ms or less, so the margin is nothing even before the work no compile covers.
  I give 15% that the compiled price leaves the locked half at or above +20%, and 85% that the 1B still pays over the tiny
  judge. **What each outcome means:** at or under 29.58 ms all told, the bar is met as charged. Between that and 43.6 ms,
  the 1B pays over the tiny judge and the method is under the bar; the way on is a cheaper reader (card H35). Above 43.6 ms,
  the 1B is dropped and the tiny judge alone is the method.
- 2026-12-10: the ask, in five lines. *What runs:* four compiles of one 1B layer, one at a time, single thread. *Why this:*
  the whole speed result hangs on one uncompiled price, and nothing cheaper can settle it. *Command:*
  `python research/tree_picker_20261209/compile_1b.py`. *Cost:* about five minutes of the laptop, no money, no model
  weights loaded. *What ends it:* the three outcomes above.

<!-- checks
29.388 = research/fig2_sphinx_calibrated_20261103/runs_bw32/draft1b_nf4_n1/summary.json :: extrapolated_full_model_ms
50.5 = research/tree_picker_20261209/h39_price.json :: helper_ms_at_2048_slots
29.57 = research/tree_picker_20261209/h39_price.json :: helper_ms_formula_at_256_slots
29.58 = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].helper_ms_at_which_the_gain_is_20_pct
43.6 = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].helper_ms_at_which_the_1b_stops_paying_over_the_tiny_judge
-->

- 2026-12-10: **compiled**, on the owner's "Yes, compile": four one-layer compiles of the 1B in 2 minutes 35 seconds on the
  laptop, single thread (`research/tree_picker_20261209/compile_1b.py`, `helper_compiled.json`). Voyager `db08440`, NF4
  weights with INT6 inputs, 32 GB/s.

  | The 1B's pass | Compiled | Predicted | The formula said |
  |---|---:|---|---:|
  | 1 row, 2,048 slots, the control | 29.388 ms | the saved 29.388 | |
  | 64 rows, 2,048 slots | 53.699 ms | 47 to 58 | 50.5 |
  | 64 rows, 256 slots (128-token prefix) | 33.182 ms | 29 to 34, if it builds | 29.57 |
  | 1 row, 256 slots | 22.977 ms | | |

  The control reproduces the saved compile, the short cache built, and both passes landed inside the predicted ranges. With
  the log-softmax over the vocabulary (1.027 ms for 64 rows, from the DFlash drafter's compile) the pass is 34.209 ms. That
  is between 29.58 and 43.6 ms, so by the rule fixed beforehand **the 1B pays over the tiny judge and the method is under
  the bar.**
- 2026-12-10: re-priced. The pooled gains of the saved results at the compiled price (`h39_price.json`; exact for a pooled
  gain, no interval): **locked fresh half +17.65%** (it read +20.78% as charged), old 80 prompts +16.88%, open half +19.14%.
  The tiny judge alone is +13.16%, so the helper is worth 4.5 points on fresh prompts. Built with the usual 2,048-slot
  cache it reads +8.70% and does not pay. The result files still carry the formula's 28.1 ms; the price is not in
  `lab/price.py` yet. Still unpriced: the search for the 1B's top 4, and the rows it needs to catch up on accepted tokens
  it never read.

<!-- checks
29.388 = research/tree_picker_20261209/helper_compiled.json :: runs["rows 1, prefix 1024, cache 2048"].extrapolated_full_model_ms
53.699 = research/tree_picker_20261209/helper_compiled.json :: runs["rows 64, prefix 1024, cache 2048"].extrapolated_full_model_ms
33.182 = research/tree_picker_20261209/helper_compiled.json :: runs["rows 64, prefix 128, cache 256"].extrapolated_full_model_ms
22.977 = research/tree_picker_20261209/helper_compiled.json :: runs["rows 1, prefix 128, cache 256"].extrapolated_full_model_ms
50.5 = research/tree_picker_20261209/h39_price.json :: helper_ms_at_2048_slots
29.57 = research/tree_picker_20261209/h39_price.json :: helper_ms_formula_at_256_slots
1.027 = research/tree_picker_20261209/h39_price.json :: log_softmax_64_rows_ms
34.209 = research/tree_picker_20261209/h39_price.json :: helper_ms_compiled_256_slots_plus_log_softmax
29.58 = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].helper_ms_at_which_the_gain_is_20_pct
43.6 = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].helper_ms_at_which_the_1b_stops_paying_over_the_tiny_judge
a: +17.65% = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].gain_pct_compiled_256_slots_plus_log_softmax
+20.78% = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].gain_pct_as_charged
+16.88% = research/tree_picker_20261209/h39_price.json :: groups["old 80, champion"].gain_pct_compiled_256_slots_plus_log_softmax
+19.14% = research/tree_picker_20261209/h39_price.json :: groups["fresh open, champion"].gain_pct_compiled_256_slots_plus_log_softmax
j: +13.16% = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.judge_look.gain_pct
4.5 = calc :: a - j
+8.70% = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].gain_pct_compiled_2048_slots
28.1 = research/tree_picker_20261209/h39_price.json :: helper_ms_charged_128_slots
-->

- 2026-12-11: scoring fixed, on the owner's "Yes, fix and re-score". (1) `lab/price.py` has `helper_ms`: the 1B helper priced
  only from its compiles, with the log-softmax borrowed per row from the DFlash compile; `pickers.py` uses it in place of the
  formula. (2) `harness.py` charges a round that starts on an answer's last token as an ordinary round of each decoder; it
  cost today's tree 24 rows and a sized picker 2. (3) `rescore.py` scores today's tree with the size rule as a second
  baseline, and picks every stop out of fold. `harness.py --check` still passes. Runs from here go to `results_v2.csv`.
  **Prediction, written before the re-score** (old 80 prompts, tokens/s): today's tree with the size rule, +0.3% to +1.5%
  over itself at 24 rows. The tiny judge, +10.3% to +11.3% over 24 rows and +9.3% to +10.6% over the sized tree. The 1B
  that only ranks, +9.5% to +10.9%. The champion, +16.0% to +17.0% over 24 rows and +14.8% to +16.3% over the sized tree.

- 2026-12-11: **scored again** (`research/tree_picker_20261209/rescore.py`, seven minutes on the laptop). Old 80 prompts,
  three seeds, every tree-size setting chosen out of fold, tokens/s over today's tree at 24 rows:

  | Decoder | Gain | Predicted | Over today's tree with the size rule | Predicted |
  |---|---:|---|---:|---|
  | Today's tree with the size rule | -0.58% (-1.09 to -0.07) | +0.3% to +1.5% | | |
  | Tiny judge alone | +10.98% (+9.80 to +12.18) | +10.3% to +11.3% | +11.62% | +9.3% to +10.6% |
  | 1B that only ranks | +10.14% (+8.51 to +11.61) | +9.5% to +10.9% | | |
  | Champion | **+16.79%** (+15.10 to +18.46) | +16.0% to +17.0% | +17.47% | +14.8% to +16.3% |

  The three gains over 24 rows landed inside my ranges. I was wrong about the baseline: the size rule makes today's tree
  slower, not faster, so the fixed 24-row tree is the stronger baseline and the two "over the sized tree" figures came out
  above my ranges. Nothing of the pickers' gain is sizing alone. The uneven last-round charge was worth about 0.1 points
  (+16.88% by arithmetic before the fix). And a 1B that only ranks no longer pays over the tiny judge; it pays only when
  its own guesses join the tree. The champion's lower end, +15.10%, is above the tiny judge's +10.98%.

<!-- checks
-0.58% = research/tree_picker_20261209/rescore.json :: pickers.today.gain_pct
-1.09 = research/tree_picker_20261209/rescore.json :: pickers.today.lo95
-0.07 = research/tree_picker_20261209/rescore.json :: pickers.today.hi95
+10.98% = research/tree_picker_20261209/rescore.json :: pickers.judge_look.gain_pct
+9.80 = research/tree_picker_20261209/rescore.json :: pickers.judge_look.lo95
+12.18 = research/tree_picker_20261209/rescore.json :: pickers.judge_look.hi95
+11.62% = research/tree_picker_20261209/rescore.json :: pickers.judge_look.over_pct
+10.14% = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.gain_pct
+8.51 = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.lo95
+11.61 = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.hi95
+16.79% = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.gain_pct
+15.10 = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.lo95
+18.46 = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.hi95
+17.47% = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.over_pct
+16.88% = research/tree_picker_20261209/h39_price.json :: groups["old 80, champion"].gain_pct_compiled_256_slots_plus_log_softmax
-->

- 2026-12-11: a second look at the fresh prompts, on the owner's "Yes, score them". It is this card's second look at the
  locked half, so by lab/PROTOCOL.md it is validation tier, and it decides nothing: the pickers and their settings are
  unchanged. It exists to put intervals on the compiled-price gains, to apply the even last-round charge, and to score
  today's tree with the size rule on fresh prompts too. `locked_modal.py --again --reuse` takes the guesses and the 1B's
  scores the first look saved on the volume, so only the scoring differs and no GPU is needed.
  **Prediction, written before the run** (locked half, tokens/s over today's tree at 24 rows): champion +17.3% to +17.7%
  (the arithmetic said +17.65% before the last-round fix), with an interval of about 2.8 points either way; tiny judge
  alone +12.9% to +13.2%; today's tree with the size rule between -1.2% and 0.0%.

- 2026-12-11: **the second look**, 160 fresh prompts under the corrected scoring (`fresh_look_H39_look2.json`; six minutes of
  a Modal CPU function, about $0.06, after a smoke test on four open prompts). Same pickers, same saved guesses and 1B
  scores as the first look. Validation tier.

  | Fresh prompts | Tiny judge alone | Champion | Predicted for the champion | Today's tree with the size rule |
  |---|---:|---:|---|---:|
  | **Locked half** | +12.91% (+11.55 to +14.40) | **+17.54%** (+14.72 to +20.21) | +17.3% to +17.7% | -0.65% |
  | Open half | +12.94% | +19.01% (+16.44 to +21.53) | | -0.32% |
  | Both | +12.93% | +18.27% (+16.50 to +20.11) | | -0.49% |
  | Locked: chat questions | +11.72% | +20.22% (+18.19 to +22.26) | | |
  | Locked: arithmetic | +15.58% | +39.90% | | |
  | Locked: code | +17.23% | +13.79% (+6.68 to +20.86) | | |
  | Locked: summaries | +12.07% | +2.22% (-1.63 to +6.42) | | |

  All three predictions held: the champion, the tiny judge (+12.9% to +13.2%) and the sized tree (-1.2% to 0.0%). The
  +20% bar sits at the very top of the locked half's interval. On fresh prompts too, sizing today's tree does not help it.
  By source the picture sharpened: with its time charged in full, the 1B is not distinguishable from no gain on summaries
  and is below the tiny judge on code on this half, while on chat questions and arithmetic it adds 8 to 24 points to the
  judge. Without the arithmetic problems the locked half reads +15.26%.

<!-- checks
+12.91% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.judge_look.gain_pct
+11.55 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.judge_look.lo95
+14.40 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.judge_look.hi95
+17.54% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.gain_pct
+14.72 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.lo95
+20.21 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.hi95
-0.65% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.today_sized.gain_pct
+12.94% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.judge_look.gain_pct
+19.01% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.suggest_1b_grow.gain_pct
+16.44 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.suggest_1b_grow.lo95
+21.53 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.suggest_1b_grow.hi95
-0.32% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.today_sized.gain_pct
+12.93% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["both halves"].judge_look.gain_pct
+18.27% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["both halves"].suggest_1b_grow.gain_pct
+16.50 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["both halves"].suggest_1b_grow.lo95
+20.11 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["both halves"].suggest_1b_grow.hi95
-0.49% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["both halves"].today_sized.gain_pct
+11.72% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].judge_look.gain_pct
+20.22% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].suggest_1b_grow.gain_pct
+18.19 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].suggest_1b_grow.lo95
+22.26 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].suggest_1b_grow.hi95
+15.58% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, svamp"].judge_look.gain_pct
+39.90% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, svamp"].suggest_1b_grow.gain_pct
+17.23% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].judge_look.gain_pct
+13.79% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].suggest_1b_grow.gain_pct
+6.68 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].suggest_1b_grow.lo95
+20.86 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].suggest_1b_grow.hi95
+12.07% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].judge_look.gain_pct
+2.22% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.gain_pct
-1.63 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.lo95
+6.42 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.hi95
+15.26% = research/tree_picker_20261209/fresh_look_H39_look2_mix.json :: locked.suggest_1b_grow.without_svamp_gain_pct
$0.06 = research/tree_picker_20261209/spend.json :: jobs[6].estimated_usd
-->

- 2026-12-11: prior art surveyed, on the owner's "Yes, survey it" (`/survey`, two passes with discovery; reading only).
  TreeGraft publishes this card's mechanism (see Prior art), so no novelty is claimed for it. Its scheduler is a published
  form of next step (b), asking the 1B only where it helps.
- 2026-12-11: a TreeGraft-style baseline, on the owner's "Yes, add it" (one free laptop replay of `treegraft.py`, saved data).
  **Prediction, written before the run.** Old 80 prompts, development tier, paired with the champion's saved results. With one
  1B pass a round: 5.7 to 6.1 tokens per round, +11% to +15% over today's tree at 24 rows, 1.5 to 5 points under the champion;
  the 1B's top 10 within half a point of its top 4. With TreeGraft's call pattern (5 calls a round, each at least the 1-row
  compiled price): -10% to -20% at 256 slots, so it loses to today's tree. 75% that the top-4 arm sits wholly below the
  champion. If instead it is within half a point with an interval that includes zero, the trained judge is not a difference
  worth claiming.
- 2026-12-11: **the TreeGraft-style baseline, run** (`research/tree_picker_20261209/treegraft.json`, a quarter of an hour on the
  laptop, $0). Old 80 prompts, development tier; tokens by oracle replay, compiled prices; paired with the champion's saved
  results.

  | | Tokens per round | Rows a round | Tokens/s over today's 24 rows | Against the champion |
  |---|---:|---:|---:|---:|
  | Champion (`suggest_1b_grow`) | 6.17 | 32.9 | +16.79% | – |
  | TreeGraft's rule, the 1B's top 4 join, one 1B pass | 5.45 | 33.3 | +2.98% (-1.78 to +7.24) | -11.83 (-15.41 to -8.75) |
  | TreeGraft's rule, the 1B's top 10 join, one 1B pass | 5.46 | 34.9 | +2.61% | -12.14 |
  | The top-4 arm with TreeGraft's 5 calls a round, 256 slots (a lower bound on its time) | | | -23.63% | |
  | The same at 2,048 slots | | | -30.62% | |

  Two of the predictions held (the arms tie; the top-4 arm is wholly below the champion), and the gap is three times what I
  predicted. On this drafter and this chip, the trained judge and the one-pass reading are each worth more than the
  mechanism they share with TreeGraft. Limits: TreeGraft's learned scheduler is not modelled; its cheap drafter is an n-gram
  table where ours is DFlash, whose later slots do not depend on the branch, so letting unread branches grow on the
  drafter's chances may understate its rule (an earlier no-judge check in which only read branches grew did better in tokens
  per round); and the 1B's scores are the 4-bit-rounded 1B with a 128-token window.

<!-- checks
6.17 = research/tree_picker_20261209/treegraft.json :: champion.tokens_per_round ~ 0.006
32.9 = research/tree_picker_20261209/treegraft.json :: champion.rows
+16.79% = research/tree_picker_20261209/treegraft.json :: champion.gain_pct
5.45 = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.tokens_per_round
33.3 = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.rows
+2.98% = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.gain_pct
-1.78 = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.lo95
+7.24 = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.hi95
-11.83 = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.over_pct
-15.41 = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.over_lo95
-8.75 = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.over_hi95
5.46 = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b.tokens_per_round ~ 0.006
34.9 = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b.rows
+2.61% = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b.gain_pct
-12.14 = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b.over_pct
-23.63% = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.treegraft_calls["256"].gain_pct
-30.62% = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.treegraft_calls["2048"].gain_pct
-->
- 2026-12-11: a second TreeGraft adaptation, on the owner's "Yes, run it" (one free laptop replay, saved data): only branches the
  1B read can grow, so DFlash's branch-blind chances never rank a guess. **Prediction, written before the run.** Old 80 prompts,
  one 1B pass a round: 5.6 to 6.0 tokens per round, +8% to +13% over today's tree at 24 rows, 4 to 9 points under the champion;
  85% that the top-4 arm stays wholly below it. Within 2 points of the champion would mean the first gap was mostly my
  adaptation, and the trained judge is not a difference worth claiming.
- 2026-12-11: **the second adaptation, run** (`research/tree_picker_20261209/treegraft_read.json`, laptop, $0). Old 80 prompts,
  development tier, paired with the champion's saved results.

  | Only branches the 1B read grow | Tokens per round | Rows a round | Tokens/s over today's 24 rows | Against the champion |
  |---|---:|---:|---:|---:|
  | The 1B's top 4 join, one 1B pass | 5.61 | 31.4 | +6.69% (+3.10 to +9.89) | -8.65 (-10.97 to -6.56) |
  | The 1B's top 10 join, one 1B pass | 5.62 | 34.3 | +5.71% | -9.48 |
  | The top-4 arm with TreeGraft's 5 calls a round, 256 slots (a lower bound on its time) | | | -20.52% | |

  The fairer adaptation closes part of the gap and still sits wholly below the champion, so the judge is worth about 9 points
  over the 1B's chances alone, and the call pattern still loses to today's tree. Predictions: four held; the gain fell under
  the predicted +8% to +13%, and the arms differ by about a point. Every fold chose the grid's lowest stop (0.005).

<!-- checks
5.61 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.tokens_per_round ~ 0.006
31.4 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.rows
+6.69% = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.gain_pct
+3.10 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.lo95
+9.89 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.hi95
-8.65 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.over_pct
-10.97 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.over_lo95
-6.56 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.over_hi95
5.62 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_read.tokens_per_round ~ 0.006
34.3 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_read.rows
+5.71% = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_read.gain_pct
-9.48 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_read.over_pct
-20.52% = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.treegraft_calls["256"].gain_pct
0.005 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.stop_by_fold["0"]
-->
