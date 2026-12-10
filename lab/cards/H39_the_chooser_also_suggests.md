---
id: H39
title: Let the 1B chooser add its own guesses as well as rank the drafter's
idea: The 1B model already works out its own best guesses. Use them, and stop throwing them away
proposed_by: claude
so_far: +19.99% speed in replay, the best so far (was +13.5%) and at the +20% bar, on prompts used for every choice
cost: About $0.30 (one Modal job, capped at $1.33), my estimate
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: framed
rank: 1
updated: 2026-12-10
owner:
ceiling: If the 1B's list always held the right token that the drafter's top 16 lacks, +22.83% tokens/s when a suggested token cannot grow and +28.21% when the branch below it grows by the tiny judge (oracle replay that peeks, up to 64 rows, one seed). The champion is +13.52%.
prediction: Written before the Modal run and before any arm was replayed. NF4 target, 32 GB/s, 80 MT-Bench first turns, out of fold, up to 64 rows with the 1% stop rule, tokens/s over today's decoder. Arm A (the drafter's top 16 plus the 1B's top 4; a suggested token cannot grow), +15.5% to +17.5%, with 5.88 to 5.98 tokens per round and 84.2% to 84.7% acceptance per token. Arm B (A, and branches the 1B has not read grow by the tiny judge), +17% to +21%. Control C (the champion with the same growth and no suggestions), +13.8% to +15.3%. I give 75% that A passes the kill rule, 35% that B reaches +20%, and under 5% that A does.
kill_if: Neither A nor B is half a point of tokens/s above the champion at three seeds with a paired interval over it that excludes zero. Then the 1B's own guesses do not earn their rows, and the list has to be fixed in the drafter (card H19).
next: The owner's yes for research/tree_picker_20261209/locked_modal.py: a smoke test on four open prompts (cents), then the one look at the fresh prompts (about $0.30, capped at $1.33), with the locked half as the headline. Nothing more on the old 80 prompts. To go clearly past +20%: a checker cheap enough to read twice (card H35).
prior_art: specmquant, ml-specqd, trispec-ternary-speculative-decoding-via, weaver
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
head is already streamed in full and charged (the 4.353 ms term of `helper_ms`). Binding resource: memory traffic, untouched.
Not priced: finding the top 4 of 128,256 scores on each of 64 rows, which is controller work (CLAIMS.md B3).

One limit was missed when the idea was written down. A suggested token is outside the drafter's top 16, so it is not among
the 63 guesses and the 1B has not read the branch below it. If the token is right, the round ends one token later. The
earlier line "half of them recovered would mean about 88%" counted the recovered token and not the failed try after it. So
there are two arms: A, where a suggested token ends its branch, and B, where the branch below it grows on the tiny judge's
chances (the drafter's lists and word pairs, which need no reading). B changes a second thing, so control C applies the same
growth to the champion without suggestions.

<!-- checks
4.353 = research/tree_picker_20261209/pickers.py :: "+ 4.353 +"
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

Records already in the ledger; no new search was made for this card. `specmquant` (read) and `ml-specqd` (read) put a
middle model between the drafter and the target, and the middle model writes tokens of its own. `trispec-ternary-speculative-decoding-via`
(read) lets a smaller model fix drafts itself, which changes the output. `weaver` (read) picks among DFlash's own top tokens and
adds none. Not in those records: a middle model whose own guesses join the drafter's in one tree, with the 4-bit target
deciding every token.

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
