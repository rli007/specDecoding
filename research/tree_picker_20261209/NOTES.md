# Diary

Newest last. Write the prediction before the run. Copy this form:

```
## <date> <picker name>
Idea: ...
Prediction (before running): ...        Drop if: ...
Result: tokens per round ..., acceptance ..., gain ... (95% ... to ...), over champion ... (95% ... to ...)
Kept or dropped, and why: ...           Spent: $0
```

Experiments since fresh prompts: **9** (stop at 15). The champion is at the bar: ask for fresh prompts before trying more.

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
