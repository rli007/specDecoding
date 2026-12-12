# Diary

Newest last. Write the prediction before the run. Copy this form:

```
## <date> <picker name>
Idea: ...
Prediction (before running): ...        Drop if: ...
Result: tokens per round ..., acceptance ..., gain ... (95% ... to ...), over champion ... (95% ... to ...)
Kept or dropped, and why: ...           Spent: $0
```

Experiments since fresh prompts: **12** (stop at 15). The champion is at the bar: ask for fresh prompts before trying more.

## 2026-12-09 Five free ideas, before the loop
No prediction was written for these; they were a first look.
1. **Choose from 32 options, or add the word table's and the chat's own suggestions** (`judge_32`, `judge_more`). Dropped: under half
   a point. The extra options hold 58% of the tokens missing from the top 16, but the judge rarely picks them.
2. **Look at neighbouring slots** (`judge_look`). Kept: +1.03% over `judge_chat` (+0.54 to +1.55), three seeds.
3. **A longer look ahead** (`judge_ahead`). Dropped: no better than `judge_look`.
4. **A wider network** (`judge_wide`, `judge_look_wide`). Dropped: +0.03 points on top of `judge_look` and tree size.
5. **Let the tree size vary** (`--rows 64 --stop`). Kept: with `judge_look` +1.49% over `judge_chat` (+0.82 to +2.18); with
   `squeezed_1b` +1.38% over itself at 24 rows (+0.77 to +2.04).
   Neighbouring slots did not help `squeezed_1b`, which already knows more.

## 2026-12-09 `suggest_1b`, `suggest_1b_grow`, `squeezed_1b_grow` (card H39)
Idea: the squeezed 1B's own top 4 tokens after each guess join the drafter's top 16 as candidates. A suggested token is
outside the drafter's 16, so the 1B has not read the branch below it and it cannot grow (arm A, `suggest_1b`). Arm B,
`suggest_1b_grow`: branches the 1B has not read grow on `judge_chat`'s chances. Control C, `squeezed_1b_grow`: the champion
with the same growth and no suggestions.
Ceilings, which peek (one seed, `--rows 64 --stop 0.01`): `suggest_ceiling` 6.2379 tokens per round, 85.3%, +22.83%;
`suggest_grow_ceiling` 6.8432, 87.2%, +28.21%.
Prediction (before the Modal run and before any arm): A +15.5% to +17.5% tokens/s, 5.88 to 5.98 tokens per round, 84.2% to
84.7% acceptance per token. B +17% to +21%. C +13.8% to +15.3%. 75% that A is kept, 35% that B reaches +20%.
Drop if: neither A nor B is half a point over `squeezed_1b` (+13.52%) at three seeds with `over_lo95` above zero.
Result (three seeds, each against `squeezed_1b` at the same tree size; `h39.json`):
- A `suggest_1b`: 6.012 tokens per round, 84.7% acceptance, 34.1 rows, +16.24% (95% +14.55 to +17.88); over the champion +2.39%
  (+1.57 to +3.23).
- B `suggest_1b_grow`: 6.4549, 86.2%, 49.1 rows, +18.21% (+16.33 to +19.97); over the champion +4.13% (+2.88 to +5.42).
- C `squeezed_1b_grow`: 6.0402, 84.9%, 38.4 rows, +14.91% (+13.22 to +16.51); over the champion +1.22% (+0.30 to +2.19).
All three are inside the predicted ranges; A's tokens per round came out a little above (6.01 against 5.88 to 5.98). B did not
reach +20%.
Kept or dropped, and why: all kept, and B is the new champion. Where the drafter's top 16 lacks the right token, the 1B's top 4
holds it 86.8% of the time (`h39_lists.json`), so with the 1B the list is no longer the limit. What limits it is that the 1B
scores only the 63 guesses it read. The tree size rule was not set again for the bigger tree.
Spent: about $0.04 of Modal by my estimate (27 s smoke and 81 s run on one A10, start-up included).

## 2026-12-09 the tree size rule for `suggest_1b_grow` (card H39)
Idea: `--stop 0.01` was chosen for `squeezed_1b` (28 rows a round). `suggest_1b_grow` checks 49. Try a grid of stops, 0.005 to
0.03. So that this knob is not chosen on the prompts it is scored on, each fifth of the prompts uses the stop that gives the
most tokens/s on the other four fifths (`stop_sweep.py`).
Prediction (before running): the stop chosen stays between 0.01 and 0.02, and the gain moves from +18.21% to between +18.2% and
+18.8%. A guess is worth adding when its chance exceeds the row price times tokens per round over ms a round, about 0.02 if
the chances are true; for `squeezed_1b` the chances between 0.01 and 0.02 ran about twice too low, which is why 0.01 won
there. 15% that the retune is kept; 5% that it reaches +20%.
Drop if: the out-of-fold choice is not half a point over `suggest_1b_grow` at 0.01, three seeds, with `over_lo95` above zero.
Then 0.01 stays.
Result (three seeds, `h39_stop.json`): every fifth chose 0.02. 6.1702 tokens per round, 85.4% acceptance, 32.6 rows, +19.99%
(95% +18.26 to +21.70); over the same picker at 0.01, +1.51% (+0.63 to +2.31). The grid: 0.005 +16.12% (60.2 rows), 0.0075
+17.24%, 0.01 +18.21% (49.1 rows), 0.015 +19.43%, 0.02 +19.99%, 0.03 +19.23% (25.2 rows).
The stop landed where predicted (0.02, the top of my range); the gain did not: I said +18.2% to +18.8% and gave 15% that it
would be kept. I trusted the wrong precedent. For `squeezed_1b` the low chances ran too low, so 0.01 won; here the extra
guesses come from the tiny judge below branches the 1B has not read, and they are worth what their chance says.
Kept or dropped, and why: kept. `suggest_1b_grow --stop 0.02` is the champion, at the bar and not over it.     Spent: $0

## 2026-12-10 the one look at the fresh prompts (cards H39, H02): written, not run
`fresh.py` scores pickers fitted on the old 80 on prompts they have not seen; `locked_modal.py` runs it on Modal on the collection
of card H02. Frozen: `suggest_1b_grow` and `judge_look` at `--rows 64 --stop 0.02`, three seeds, against `today` at 24 rows.
`python fresh.py --check` on the old prompts: +19.99% again (6.1702 tokens per round), and 96.9% of the rebuilt guesses are the
saved ones. My first version of that check compared tokens where it should compare whole guesses and read 38.9%; the pools
were right and the check was wrong.
Prediction (before any run): locked half pooled +14% to +19%; 10% that it is at or above +20%. Vicuna bench +16% to +21%; news
summaries lowest, +5% to +14%; `judge_look` +8% to +12%. Under +10% means the old result was mostly fitted to its prompts.
This is not a loop experiment and does not use the old prompts: the count above stays at 9.
Result of the look (2026-12-10, `fresh_look_H39.json`): locked half +20.78% (+17.89 to +23.51), 6.647 tokens per round against
4.651; open half +22.31%; `judge_look` +13.16% on the locked half. Vicuna bench +23.45%, SVAMP +44.07%, HumanEval +16.90%,
CNN/DailyMail +5.19%. Above my range for the pooled figure, the chat questions and the tiny judge; the summaries were lowest
as predicted. I expected the old result to shrink on fresh prompts and it did not.
Spent: about $0.19 of Modal by my estimate (smoke tests and the look).

## 2026-12-10 the audit of the fresh-prompt result (card H39)
`/audit`, six lenses: 77 objections, 17 upheld by a second checker, none dismissed. No headline number disagrees with its file.
The one that matters: the 1B's 28.1 ms is `helper_ms`, not `lab/price.py`. It assumes a 128-slot cache no compile has. At the
compiled 2,048 slots it is 50.5 ms and the champion reads +10.08% on the locked half, below `judge_look` alone (+13.16%)
(`h39_price.json`). I had called 28 ms "estimated" and reported the result as at the bar. That was too strong, and one of my
own sentences was wrong: the 4.353 ms head term is for one row, not 64.
What stands: `judge_look` alone on fresh prompts, and the token counts. Next: compile the 1B at 64 rows and a short cache.
Not a loop experiment; the count above stays at 9.

## 2026-12-10 a real price for the 1B: the plan (card H39), nothing run
The profiler behind the one saved 1B compile takes rows, prefix and cache slots, and a compile is about a minute. `compile_1b.py`
would compile one row and 64 rows at 2,048 slots, and at a 128-token prefix with 256 slots, the smallest cache that holds a
128-token look-back and 64 rows.
Prediction (before any compile): 47 to 58 ms at 2,048 slots; 29 to 34 ms at 256 slots if it builds (70%). The locked half reads
+20% only at 29.58 ms or less, and the formula at 256 slots is 29.57. 15% that the bar survives; 85% that the 1B still pays
over the tiny judge (under 43.6 ms).
Result (2026-12-10, `helper_compiled.json`, four compiles in 2 min 35 s): control 29.388 ms, as saved. 64 rows: 53.699 ms at 2,048
slots (predicted 47 to 58) and 33.182 ms at 256 slots (predicted 29 to 34; it built). With the log-softmax, 34.209 ms: between
29.58 and 43.6, so the 1B pays over the tiny judge and the method is under the bar. Re-priced (`h39_price.json`): locked fresh
half +17.65%, old 80 +16.88%, open half +19.14%; at 2,048 slots +8.70%; `judge_look` alone +13.16%.
The formula under-charged by 5.1 ms. Helper times come from compiles from here on.

## 2026-12-11 scoring fixed, and the old 80 prompts scored again (card H39)
Three changes, on the owner's yes. The 1B's time comes from its compiles through `lab/price.py` (34.209 ms with the log-softmax,
where the formula charged 28.08). A round that starts on an answer's last token is charged as an ordinary round of each decoder
(it cost today's tree 24 rows and a sized picker 2). And today's tree gets the size rule as a second baseline. `harness.py
--check` still passes: nothing at 24 rows without a helper moved. New runs go to `results_v2.csv`.
`rescore.py` picks every stop out of fold, the two lower rows included, which were picked on the scored prompts before.
Prediction (before running): today's tree with the size rule, +0.3% to +1.5% over itself at 24 rows. `judge_look` +10.3% to
+11.3% over 24 rows and +9.3% to +10.6% over the sized tree. `squeezed_1b` +9.5% to +10.9% over 24 rows. `suggest_1b_grow` +16.0%
to +17.0% over 24 rows and +14.8% to +16.3% over the sized tree. 95% that the champion's lower interval end stays above the tiny
judge's gain.
This is the tenth scoring of ideas on the old prompts, and it changes no idea: the count above goes to 10.
Result (`rescore.json`, seven minutes): today's tree with the size rule -0.58% (-1.09 to -0.07); `judge_look` +10.98% (+9.80 to
+12.18); `squeezed_1b` +10.14% (+8.51 to +11.61); `suggest_1b_grow` +16.79% (+15.10 to +18.46), and +17.47% over the sized tree.
The three gains over 24 rows were inside my ranges. The baseline went the other way from my guess: the size rule hurts today's
tree, so 24 fixed rows is the stronger baseline. A 1B that only ranks no longer beats the tiny judge.

## 2026-12-11 a second look at the fresh prompts under the fixed scoring (card H39)
Validation tier: it is card H39's second look at the locked half, and nothing about the pickers changed. `locked_modal.py --again
--reuse H39_2026-12-10T20:40Z` replays the saved guesses and 1B scores with the compiled price and the even last-round charge,
and adds today's tree with the size rule (`today_sized`, stop 0.02 as every fold of the old 80 chose).
Prediction (before running), locked half: champion +17.3% to +17.7%, tiny judge +12.9% to +13.2%, sized tree -1.2% to 0.0%.
Result (`fresh_look_H39_look2.json`): locked half, champion +17.54% (+14.72 to +20.21), `judge_look` +12.91% (+11.55 to +14.40),
`today_sized` -0.65%. Open half +19.01%. All three predictions held. By source on the locked half the champion reads +20.22% on
chat, +39.90% on arithmetic, +13.79% on code (judge +17.23%) and +2.22% on summaries (judge +12.07%).
Spent: about $0.08 of Modal by my estimate (CPU only).

## 2026-12-11 treegraft_1b, treegraft_1b_m4: a TreeGraft-style baseline (card H39)
Idea: the survey of 2026-12-11 found the champion's mechanism published (TreeGraft). Measure its two differences on our bench:
its rule for building the tree (the 1B's chances replace the drafter's where it read, its own top tokens join, ranking by the
chance of the whole path, no trained judge, unread branches grow on the drafter's chances), and its call pattern (the middle
model called once per drafting step, 5 a round, where ours reads every guess in one pass). `treegraft.py`, on the owner's
"Yes, add it". Nothing is fitted; the stop is chosen out of fold as in `rescore.py`; paired with the champion's saved results.
Prediction (before running), old 80, one 1B pass a round: tokens per round 5.7 to 6.1 for both arms (champion 6.17); gain
+11% to +15% over today's tree at 24 rows, 1.5 to 5 points under the champion; the top-10 arm within half a point of the
top-4 arm. With TreeGraft's call pattern (5 calls, each at least the 1-row compiled price): -10% to -20% at 256 slots, worse at
2,048, so it loses to today's tree. 75% that the top-4 arm's interval over the champion lies wholly below zero.
What would change the paper: if the top-4 arm is within half a point of the champion with an interval that includes zero, the
trained judge is not a difference worth claiming, and what is left is the one-pass reading and the short cache.
This is a scoring on the old prompts; it changes no idea of ours. The count above goes to 11.
Result (`treegraft.json`, about a quarter of an hour on the laptop): with one 1B pass a round, the top-4 arm commits 5.45 tokens
per round at 33.3 rows and gains +2.98% over today's tree (95% -1.78 to +7.24), 11.83 points under the champion (-15.41 to
-8.75). The top-10 arm: 5.46 tokens per round, +2.61%, 12.14 points under. With TreeGraft's call pattern priced as a lower bound
(115.5 ms a round instead of 34.7): -23.63% at 256 slots and -30.62% at 2,048, far below today's tree.
Right: the two arms tie, and the top-4 arm sits wholly below the champion. Wrong: tokens per round (predicted 5.7 to 6.1), the
gain (+11% to +15%) and the gap (1.5 to 5 points); the gap is three times what I expected. The call pattern also costs more than
predicted. Why, as far as this run can say: without the judge, the 1B's chances alone rank the guesses it read, and on branches
it did not read the drafter's chances stand, which do not depend on the branch. An earlier check with no judge in which only
branches the 1B read could grow did better in tokens per round (`../branch_judge_20261209/small_lm_checks.json`), so how
unread branches are handled is part of the gap, and this adaptation may understate TreeGraft's rule.
Kept as a baseline, not a picker. Spent: $0.

## 2026-12-11 treegraft_1b_read, treegraft_1b_m4_read: the second TreeGraft adaptation (card H39)
Idea: the first adaptation let branches the 1B never read grow on DFlash's chances, which do not depend on the branch, and that
may understate TreeGraft's rule. Here only branches the 1B read can have children: every guess is scored by the 1B, and a guess
it did not read ends its branch. Same script (`treegraft.py --arms ... --out treegraft_read.json`), same prices and folds, on the
owner's "Yes, run it".
Prediction (before running), old 80, one 1B pass a round: 5.6 to 6.0 tokens per round (first adaptation 5.45, champion 6.17),
+8% to +13% over today's tree at 24 rows, 4 to 9 points under the champion; the top-10 and top-4 arms within half a point. With
TreeGraft's 5 calls a round, still below -15%. 85% that the top-4 arm stays wholly below the champion.
What would change the paper: if the top-4 arm is within 2 points of the champion, most of the first gap was my adaptation, the
trained judge is worth little, and the claim narrows to the one-pass reading.
A scoring on the old prompts; the count above goes to 12.
Result (`treegraft_read.json`): with one 1B pass a round, the top-4 arm commits 5.61 tokens per round at 31.4 rows and gains
+6.69% over today's tree (95% +3.10 to +9.89), 8.65 points under the champion (-10.97 to -6.56). The top-10 arm: 5.62 tokens
per round, +5.71%, 9.48 points under. With TreeGraft's 5 calls a round: -20.52% at 256 slots, -27.83% at 2,048.
Right: tokens per round (at the low edge), the gap (4 to 9 points), the call pattern below -15%, and the top-4 arm wholly below
the champion. Wrong: the gain (predicted +8% to +13%), and the arms differ by about a point, not half. Every fold chose the
lowest stop in the grid (0.005), so a lower stop might read a little higher; at a fixed 64 rows the top-4 arm reads +2.93%.
Why: scoring every guess by the 1B is better than letting DFlash's branch-blind chances in, which is about 3.7 points of the
first gap; the rest, about 9 points, is what the judge adds over the 1B's chances alone. Kept as the fairer baseline. Spent: $0.
