# The tree picker: start here (2026-12-09 and 12-10, cards H34, H37, H39)

Everything about one idea: **choosing better which of the drafter's guesses the 4-bit Llama checks.** It was the owner's
idea. This folder is self-contained, so a new session can build on it without reading the rest of the repo.

| File | What it is |
|---|---|
| **README.md** | This page |
| [LOOP.md](LOOP.md) | Instructions for an automatic research loop. Point a new session here |
| [FINDINGS.md](FINDINGS.md) | What is known: how it works, every result, dead ends, ceilings, prior papers, glossary |
| [IDEAS.md](IDEAS.md) | What to try next, ranked, with cost |
| [NOTES.md](NOTES.md) | The loop's diary: one entry an experiment, prediction first |
| `results.csv` | The scoreboard before the scoring change of 2026-12-11, frozen: one row a run of the bench on the old 80 prompts |
| `results_v2.csv` | The scoreboard since that change |
| `rescore.py`, `rescore.json`, `rescore_per_prompt.json` | The old 80 scored again with the compiled 1B price, the fixed last-round charge and a sized baseline; per-prompt results kept |
| `harness.py` | The test bench: data, tree, replay, price, scoring. The only place numbers come from |
| `pickers.py` | Every picker tried. Add new ones at the bottom |
| `helper_modal.py` | The Modal run behind `suggest_1b`: the squeezed 1B's scores and its own best tokens (card H39, run 2026-12-09) |
| `over.py`, `h39.json` | A picker against a champion at the same tree size; the three-seed results of card H39 |
| `lists_1b.py`, `h39_lists.json` | How often the 1B's own list holds the right token when the drafter's top 16 does not |
| `stop_sweep.py`, `h39_stop.json` | The tree size rule for the champion, chosen for each fifth of the prompts on the other four |
| `fresh.py` | Scoring pickers on prompts they were not fitted on. `--check` runs it on the old prompts and must give the champion's numbers |
| `locked_modal.py` | The Modal job that runs `fresh.py` on the fresh prompts of card H02, so the locked half never reaches the laptop. Card H39 took its one look with it on 2026-12-10 |
| `fresh_look_H39.json`, `fresh_look_H39_look2.json` | The two looks at the fresh prompts: the first as charged by a formula, the second under the corrected scoring |
| `look_mix.py`, `fresh_look_H39_mix.json`, `fresh_look_H39_look2_mix.json` | How each look's pooled gain moves when one source is left out |
| `h39_price.py`, `h39_price.json` | What the gains read at other prices for the 1B. Written after the audit |
| `treegraft.py`, `treegraft.json`, `treegraft_read.json` | A TreeGraft-style baseline (`pickers.Grafted`) against today's tree and the champion, with TreeGraft's call pattern priced too; the second file lets only branches the 1B read grow (2026-12-11) |
| `compile_1b.py`, `helper_compiled.json`, `compiles/` | Four compiles of the 1B (2026-12-10): one row and 64 rows, at the usual cache and at a short one. They replace the formula's price |
| `spend.json` | What the Modal runs of this folder cost, by estimate |
| `pack_inputs.py`, `inputs/` | 133 MB of saved data the bench needs. Not in git; `pack_inputs.py` rebuilds it from `run_logs/` |

Older scripts and the detailed write-up, kept as they ran: [../branch_judge_20261209](../branch_judge_20261209/README.md).

## Summary

**Question.** The drafter usually lists the right token and the tree often leaves it out. Can a better picker make decoding
20% faster with the same output?

**Answer, as it stands on 2026-12-11.** Not to +20%. In replay, on 80 fresh prompts it was never tuned on:

- **A tiny judge with no extra model gains +12.91% tokens/s** (95% +11.55 to +14.40). Its scorer is charged an assumed 0.5 ms
  and its word-pair table has no place on the chip yet.
- **Asking a 1B model as well gains +17.54%** (+14.72 to +20.21), if the 1B is built with a short cache. It commits 42.9% more
  tokens per round than today's tree (6.647 against 4.651), and its 64-row pass, compiled, costs 33.2 ms at a 256-slot
  cache plus 1.0 ms for its log-softmax.
- **With the 2,048-slot cache every other price uses, the same helper gains about +8.70%**, less than the tiny judge alone.
  The 1B pays only with a short cache.

| | Old 80 prompts | Fresh, locked half | Fresh, open half |
|---|---:|---:|---:|
| Best picker, the 1B's pass compiled at a short cache (34.2 ms), scored again | +16.79% | **+17.54%** | +19.01% |
| the same picker at the compiled 2,048-slot price (53.7 ms), by arithmetic | +7.99% | +8.70% | +10.06% |
| the same picker as first scored, with a formula's 28.1 ms | +19.99% | +20.78% | +22.31% |
| Tiny judge alone, scored again | +10.98% | +12.91% | +12.94% |
| Today's tree with the pickers' size rule | -0.58% | -0.65% | -0.32% |

"Scored again" means the scoring of 2026-12-11: the 1B's time from its compiles through `lab/price.py`, and the empty last
round of an answer charged evenly. For the fresh prompts it is card H39's second look at the locked half, so it is
validation tier; nothing about the pickers changed between the looks, and the second replays the first's saved guesses.
Each ms of helper time costs 0.52 points. The locked half would have read +20% at 29.58 ms, and the 1B stops paying over
the tiny judge at about 43.6 ms. Still unpriced: the search for the 1B's top 4 tokens, and the rows it needs to catch up
on accepted tokens it never read.

<!-- checks
+12.91% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.judge_look.gain_pct
+11.55 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.judge_look.lo95
+14.40 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.judge_look.hi95
+17.54% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.gain_pct
+14.72 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.lo95
+20.21 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.hi95
p: 6.647 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.tokens_per_round
t: 4.651 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.today.tokens_per_round
42.9% = calc :: 100 * (p / t - 1)
33.2 = research/tree_picker_20261209/h39_price.json :: helper_ms_compiled_64_rows_256_slots
1.0 = research/tree_picker_20261209/h39_price.json :: log_softmax_64_rows_ms ~ 0.05
34.2 = research/tree_picker_20261209/h39_price.json :: helper_ms_compiled_256_slots_plus_log_softmax
53.7 = research/tree_picker_20261209/h39_price.json :: helper_ms_compiled_64_rows_2048_slots
28.1 = research/tree_picker_20261209/h39_price.json :: helper_ms_charged_128_slots
+16.79% = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.gain_pct
+19.01% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.suggest_1b_grow.gain_pct
+7.99% = research/tree_picker_20261209/h39_price.json :: groups["old 80, champion"].gain_pct_compiled_2048_slots
+8.70% = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].gain_pct_compiled_2048_slots
+10.06% = research/tree_picker_20261209/h39_price.json :: groups["fresh open, champion"].gain_pct_compiled_2048_slots
+19.99% = research/tree_picker_20261209/h39_price.json :: groups["old 80, champion"].gain_pct_as_charged
+20.78% = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].gain_pct_as_charged
+22.31% = research/tree_picker_20261209/h39_price.json :: groups["fresh open, champion"].gain_pct_as_charged
+10.98% = research/tree_picker_20261209/rescore.json :: pickers.judge_look.gain_pct
+12.94% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.judge_look.gain_pct
-0.58% = research/tree_picker_20261209/rescore.json :: pickers.today.gain_pct
-0.65% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.today_sized.gain_pct
-0.32% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.today_sized.gain_pct
0.52 = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].points_lost_per_ms
29.58 = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].helper_ms_at_which_the_gain_is_20_pct
43.6 = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].helper_ms_at_which_the_1b_stops_paying_over_the_tiny_judge
-->

**Basis.** Llama-3.1-8B-Instruct, NF4 target with INT6 inputs, DFlash drafter, 32 GB/s, Voyager `db08440`, answers of at most
160 tokens. Baseline: today's DDTree at a fixed 24 rows, replayed on the same prompts in the same call. Evidence, link by
link; the weakest decides the tier of a tokens/s gain:

- **Tokens:** oracle replay of saved answers and draft lists.
- **Target and drafter time:** `lab/price.py`, compiled. Tree sizes between the compiled 24, 32, 60 and 64 rows are priced
  on straight lines.
- **The 1B's time:** compiled on 2026-12-10 at 64 rows, at a 2,048-slot cache and at a 256-slot cache with a 128-token prefix
  (`compile_1b.py`, `helper_compiled.json`). Since 2026-12-11 `lab/price.py` prices it (`helper_ms`), and `rescore.json` and
  `results_v2.csv` use that. The files of 2026-12-09 and 12-10 (`results.csv`, `h39.json`, `h39_stop.json`,
  `fresh_look_H39.json`) were charged a formula's 28.1 ms; `h39_price.py` re-prices their pooled gains. The log-softmax per row
  is borrowed from the DFlash drafter's compile.
- **The 1B's scores:** Llama 3.2 1B with weights rounded to 15 levels in groups of 32 and unquantized activations. Its
  price is for NF4 weights with INT6 inputs. **Borrowed** across that gap.
- **The tiny judge's 0.5 ms and its word-pair table:** assumed; the table has no place on the chip yet. **Hypothetical.**

So every tokens/s gain here is a projection. The rows that ask the 1B rest on a design choice, a short cache for the helper,
that the rest of the repo's prices do not make.

## The numbers

### On fresh prompts: the test

Card H02's 160 prompts, with the judge fitted on the old 80 only. Scored twice with the same pickers and the same guesses:
a first look on 2026-12-10 (`fresh_look_H39.json`), charged with a formula for the 1B, and a second on 2026-12-11
(`fresh_look_H39_look2.json`) under the corrected scoring. The table is the second. The locked half is the test. Gains are
tokens/s over today's tree at 24 rows, with 95% intervals.

| Fresh prompts | Prompts | Today: tokens per round | Tiny judge alone (`judge_look`) | Champion: tokens per round | Champion: tokens/s gain |
|---|---:|---:|---:|---:|---:|
| Locked half | 80 | 4.651 | +12.91% (+11.55 to +14.40) | 6.647 | +17.54% (+14.72 to +20.21) |
| Open half | 80 | 4.576 | +12.94% (+11.03 to +14.81) | 6.612 | +19.01% (+16.44 to +21.53) |
| Locked: chat questions (Vicuna bench) | 38 | 4.343 | +11.72% (+10.27 to +13.36) | 6.384 | +20.22% (+18.19 to +22.26) |
| Locked: arithmetic (SVAMP) | 14 | 4.831 | +15.58% (+9.16 to +21.85) | 8.290 | +39.90% (+34.42 to +46.23) |
| Locked: code (HumanEval) | 14 | 6.832 | +17.23% (+13.83 to +20.91) | 9.493 | +13.79% (+6.68 to +20.86) |
| Locked: summaries (CNN/DailyMail) | 14 | 3.867 | +12.07% (+9.04 to +15.35) | 4.701 | +2.22% (-1.63 to +6.42) |

On chat questions and arithmetic the 1B adds a great deal to the tiny judge. On summaries it does much worse than the
judge alone, on both halves, and its own gain there is not distinguishable from zero. On code the locked half has it below
the judge and the open half level with it.

<!-- checks
4.651 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.today.tokens_per_round
6.647 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.tokens_per_round
+12.91% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.judge_look.gain_pct
+11.55 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.judge_look.lo95
+14.40 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.judge_look.hi95
+17.54% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.gain_pct
+14.72 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.lo95
+20.21 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.hi95
4.576 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.today.tokens_per_round
6.612 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.suggest_1b_grow.tokens_per_round
+12.94% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.judge_look.gain_pct
+11.03 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.judge_look.lo95
+14.81 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.judge_look.hi95
+19.01% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.suggest_1b_grow.gain_pct
+16.44 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.suggest_1b_grow.lo95
+21.53 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.open.suggest_1b_grow.hi95
4.343 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].today.tokens_per_round
6.384 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].suggest_1b_grow.tokens_per_round
+11.72% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].judge_look.gain_pct
+10.27 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].judge_look.lo95
+13.36 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].judge_look.hi95
+20.22% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].suggest_1b_grow.gain_pct
+18.19 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].suggest_1b_grow.lo95
+22.26 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].suggest_1b_grow.hi95
4.831 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, svamp"].today.tokens_per_round
8.290 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, svamp"].suggest_1b_grow.tokens_per_round
+15.58% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, svamp"].judge_look.gain_pct
+9.16 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, svamp"].judge_look.lo95
+21.85 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, svamp"].judge_look.hi95
+39.90% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, svamp"].suggest_1b_grow.gain_pct
+34.42 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, svamp"].suggest_1b_grow.lo95
+46.23 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, svamp"].suggest_1b_grow.hi95
6.832 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].today.tokens_per_round
9.493 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].suggest_1b_grow.tokens_per_round
+17.23% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].judge_look.gain_pct
+13.83 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].judge_look.lo95
+20.91 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].judge_look.hi95
+13.79% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].suggest_1b_grow.gain_pct
+6.68 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].suggest_1b_grow.lo95
+20.86 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].suggest_1b_grow.hi95
3.867 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].today.tokens_per_round
4.701 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.tokens_per_round
+12.07% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].judge_look.gain_pct
+9.04 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].judge_look.lo95
+15.35 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].judge_look.hi95
+2.22% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.gain_pct
-1.63 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.lo95
+6.42 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.hi95
-->

### On the 80 prompts it was built on: development results

80 MT-Bench first turns, five folds by prompt: the judge is fitted on four fifths and scored on the fifth. There is no
selection fold and every design choice was made on these prompts, so by lab/PROTOCOL.md these are development results.
Scored again on 2026-12-11 (`rescore.py`, `rescore.json`) with three changes: the 1B's time from its compiles through
`lab/price.py`, the empty last round of an answer charged evenly, and every tree-size setting chosen for each fifth of the
prompts on the other four. Gains are tokens/s over today's tree at 24 rows, with 95% intervals.

| Decoder | Tokens per round | Acceptance per token | Rows a round | Tokens/s gain | Before the fixes |
|---|---:|---:|---:|---:|---:|
| Today's tree (DDTree), 24 rows | 4.34 | 77.6% | 24 | – | – |
| Today's tree with the size rule | 4.31 | 77.4% | 23.6 | -0.58% (-1.09 to -0.07) | not scored |
| No extra model: `judge_look` | 5.06 | 81.3% | 34.8 | +10.98% (+9.80 to +12.18) | +11.18% |
| A 1B model ranks the drafter's guesses: `squeezed_1b` | 5.70 | 83.6% | 26.9 | +10.14% (+8.51 to +11.61) | +13.52% |
| The 1B also adds its own top 4 and unread branches keep growing: `suggest_1b_grow` | 6.17 | 85.4% | 32.9 | **+16.79%** (+15.10 to +18.46) | +19.99% |
| Ceiling at 24 rows: perfect picking from the drafter's top 16 | 6.95 | 87.7% | – | +60% | |

- **The size rule does not help today's tree.** It is 0.58% slower than its fixed 24 rows, so the fixed tree is the stronger
  baseline and none of the pickers' gain is sizing alone. Against the sized tree the champion reads +17.47%.
- **A 1B that only ranks does not pay over the tiny judge** at its compiled price: +10.14% against +10.98%. It earns its
  place only when its own guesses join the tree.
- Today's 24-row line and the ceiling come from the older folder's files. The runs before the fixes are in `results.csv`,
  `h39.json` and `h39_stop.json`, charged with the formula's 28.1 ms.

<!-- checks
4.31 = research/tree_picker_20261209/rescore.json :: pickers.today.tokens_per_round ~ 0.006
77.4% = research/tree_picker_20261209/rescore.json :: pickers.today.acceptance_per_token_pct
23.6 = research/tree_picker_20261209/rescore.json :: pickers.today.rows
-0.58% = research/tree_picker_20261209/rescore.json :: pickers.today.gain_pct
-1.09 = research/tree_picker_20261209/rescore.json :: pickers.today.lo95
-0.07 = research/tree_picker_20261209/rescore.json :: pickers.today.hi95
5.06 = research/tree_picker_20261209/rescore.json :: pickers.judge_look.tokens_per_round ~ 0.006
81.3% = research/tree_picker_20261209/rescore.json :: pickers.judge_look.acceptance_per_token_pct
34.8 = research/tree_picker_20261209/rescore.json :: pickers.judge_look.rows
+10.98% = research/tree_picker_20261209/rescore.json :: pickers.judge_look.gain_pct
+9.80 = research/tree_picker_20261209/rescore.json :: pickers.judge_look.lo95
+12.18 = research/tree_picker_20261209/rescore.json :: pickers.judge_look.hi95
+11.18% = research/tree_picker_20261209/results.csv :: where picker=judge_look, rows_asked=64, seeds=3 -> gain_pct
5.70 = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.tokens_per_round ~ 0.006
83.6% = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.acceptance_per_token_pct
26.9 = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.rows
+10.14% = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.gain_pct
+8.51 = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.lo95
+11.61 = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.hi95
+13.52% = research/tree_picker_20261209/results.csv :: where picker=squeezed_1b, rows_asked=64, seeds=3 -> gain_pct
6.17 = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.tokens_per_round ~ 0.006
85.4% = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.acceptance_per_token_pct
32.9 = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.rows
+16.79% = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.gain_pct
+15.10 = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.lo95
+18.46 = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.hi95
+19.99% = research/tree_picker_20261209/h39_stop.json :: out_of_fold.gain_pct
+17.47% = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.over_pct
77.6% = research/branch_judge_20261209/breakdown.json :: funnel["today"].of_tries_pct.chosen
87.7% = research/branch_judge_20261209/breakdown.json :: funnel["perfect, top 16"].of_tries_pct.chosen
28.1 = research/tree_picker_20261209/h39_price.json :: helper_ms_charged_128_slots
-->

## Limits

The audit of 2026-12-10 (`/audit`, six lenses, every objection re-tested by a second checker) raised 77 objections and
upheld 17. None showed a number that disagrees with its file for the headline results. What they change is how far the
numbers can be trusted, and it is all written here.

**What the conclusion depends on**

- **The helper pays only with a short cache.** Compiled at 64 rows it costs 53.7 ms with the usual 2,048 slots and 33.2 ms
  with 256 (a 128-token prefix and one window for the rows). The formula that the result files used said 28.1 ms, 5.1 ms
  too little. The compile has a fixed 128-token prefix: sliding the window as the answer grows is not modelled, and the
  8B target in the same round is still priced at 2,048 slots (card H16, CLAIMS.md B8).
- **Work still not priced.** The search for the 1B's top 4 tokens, the second tree build (63 guesses, then the final tree,
  under one 0.5 ms), and the rows the 1B needs to catch up on accepted tokens it never read; the replay hands it a
  complete cache. The compiles now cover its head on 64 rows, and the log-softmax is charged from another model's compile.
  Before the compiles the audit had put the head, the log-softmax and some small kernels at 1.31 to 1.82 ms a round.
- **Same output is assumed, not shown.** No decoder that verifies a tree in one pass has matched the sequential 4-bit text
  (CLAIMS.md B2). The champion also verifies larger trees than the baseline: 32.7 rows a round on the locked half.
- **The 1B was scored at one precision and priced at another** (see Basis). Its help is sensitive to precision: 91.2% of it
  survives 4-bit weights and 46.6% survives 3-bit.

**The fresh-prompt test**

- **80 prompts, and the pooled figure depends on the mix.** Under the corrected scoring the locked half reads +15.26% without
  the arithmetic problems, +14.01% without the chat questions and +21.38% without the summaries
  (`fresh_look_H39_look2_mix.json`; no intervals).
- **By source the intervals are wide** (14 prompts each). On code the 1B is below the tiny judge on the locked half and level
  with it on the open half. Only the summaries finding holds on both halves. That the 1B fails there because it cannot see
  the article is a guess; no run tested it.
- **The judge was fitted on the old 80 only, and two other parts are fitted too:** the word-pair table (answers to 6,000
  UltraChat, 2,000 GSM8K and 2,000 CodeAlpaca prompts) and the pretrained 1B. Overlap of the table's text with the fresh
  answers is not measured; the check in FINDINGS section 6 covered the old 80. SVAMP and HumanEval are the same kinds of
  task as two of the table's sources, and they show the tiny judge's largest gains. All four sources are public sets that
  either Llama model may have seen.
- **The locked half is no longer untouched for ideas built on these results.** The by-source numbers already steer the next
  idea, and the job's one-look guard counts by card, not by picker.

**The scoring**

- **The baseline is plain DDTree at a fixed 24 rows.** Given the pickers' size rule it is 0.58% slower on the old 80, so the
  fixed tree is the stronger baseline; on the fresh locked half it is 0.65% slower. Published trees that condition on the path report +11.0% to
  +20.44% over plain DDTree on unquantized GPU targets (CLAIMS.md A12); none is reproduced here. Our `counts` picker uses
  DForkTree's scoring form on our own table (+6.20% at 24 rows) and is not a reproduction.
- **The last round of an answer was charged unevenly until 2026-12-11.** When a round started on the final token, today's
  decoder paid for 24 rows and a picker with the size rule paid for 2. `harness.py` now charges each an ordinary round, and
  both sets are scored again. The fix was worth about 0.1 points.
- **Only 32 GB/s.** lab/PROTOCOL.md asks for 64 GB/s too when an idea changes verification cost; `helper_ms` is written for
  32 GB/s only.
- **Intervals.** For the old 80, `rescore_per_prompt.json` holds every prompt's tokens, rounds and ms. For the fresh look
  the per-prompt results of both looks are on the Modal volume.
- **Some checks left no file.** `fresh.py --check` prints its result; its pool comparison (96.9% of guesses shared) is on
  two prompts, and it reuses the saved pools, so it did not exercise end to end the path the fresh look used. "Training
  luck moves a trained picker by about 0.3%" was typed, not written by a script.
- **The champion's mechanism is published.** A survey on 2026-12-11 (`/survey`, with discovery) found TreeGraft
  (`lab/papers/treegraft-adaptive-multi-drafter-graftin.md`, read): a stronger same-family model rescores a cheaper drafter's
  candidates and grafts its own guesses into one tree that the target checks. It ran on GPUs, with an n-gram cheap drafter
  and no stated quantization. What is ours is the measurement on a 4-bit target on a memory-bound chip. On our bench its
  rule for building the tree (the 1B's chances replace the drafter's, no trained judge) gains +2.98% over today's tree, 11.83
  points under the champion at the same price; with its call pattern of 5 middle-model calls a round, -23.63% even as a lower
  bound (`treegraft.py`, old 80 prompts, development tier). That adaptation lets unread branches grow on DFlash's chances; a
  fairer one, where only branches the 1B read grow, gains +6.69%, still 8.65 points under the champion (-10.97 to -6.56;
  `treegraft_read.json`). Neither models TreeGraft's scheduler. FINDINGS section 8 has the rest.

<!-- checks
+2.98% = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.gain_pct
under: _ = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.over_pct
11.83 = calc :: 0 - under
-23.63% = research/tree_picker_20261209/treegraft.json :: arms.treegraft_1b_m4.treegraft_calls["256"].gain_pct
+6.69% = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.gain_pct
under2: _ = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.over_pct
8.65 = calc :: 0 - under2
-10.97 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.over_lo95
-6.56 = research/tree_picker_20261209/treegraft_read.json :: arms.treegraft_1b_m4_read.over_hi95
-->

<!-- checks
53.7 = research/tree_picker_20261209/h39_price.json :: helper_ms_compiled_64_rows_2048_slots
c: 33.2 = research/tree_picker_20261209/h39_price.json :: helper_ms_compiled_64_rows_256_slots
f: 28.1 = research/tree_picker_20261209/h39_price.json :: helper_ms_charged_128_slots
5.1 = calc :: c - f
1.31 = research/tree_picker_20261209/h39_price.json :: unpriced_work_low_ms
1.82 = research/tree_picker_20261209/h39_price.json :: unpriced_work_high_ms
32.7 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.rows
91.2% = research/branch_judge_20261209/chooser_judge.json :: versions.b4.share_of_help_kept_pct
46.6% = research/branch_judge_20261209/chooser_judge.json :: versions.b3.share_of_help_kept_pct
+15.26% = research/tree_picker_20261209/fresh_look_H39_look2_mix.json :: locked.suggest_1b_grow.without_svamp_gain_pct
+14.01% = research/tree_picker_20261209/fresh_look_H39_look2_mix.json :: locked.suggest_1b_grow.without_vicuna_bench_gain_pct
+21.38% = research/tree_picker_20261209/fresh_look_H39_look2_mix.json :: locked.suggest_1b_grow.without_cnn_dailymail_gain_pct
sized: _ = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.today_sized.gain_pct
0.65% = calc :: 0 - sized
11.0% = lab/papers/dforktree.md :: "+11.0% over DDTree"
20.44% = lab/papers/dominotree.md :: "+20.44% vs DDTree"
+6.20% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> tok_s_gain_vs_ddtree24_pct
-->

## Reproduce

```bash
cd research/tree_picker_20261209
OMP_NUM_THREADS=1 python harness.py --check
OMP_NUM_THREADS=1 python harness.py judge_look --rows 64 --stop 0.02 --seeds 3
OMP_NUM_THREADS=1 python over.py suggest_1b suggest_1b_grow squeezed_1b_grow --seeds 3 --out h39.json
OMP_NUM_THREADS=1 python stop_sweep.py suggest_1b_grow --seeds 3 --out h39_stop.json
OMP_NUM_THREADS=1 python fresh.py --check
OMP_NUM_THREADS=1 python rescore.py
python h39_price.py
```
