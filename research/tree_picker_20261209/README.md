# The tree picker: start here (2026-12-09, cards H34, H37, H39)

Everything about one idea: **choosing better which of the drafter's guesses the 4-bit Llama checks.** It was the owner's
idea. This folder is self-contained, so a new session can build on it without reading the rest of the repo.

| File | What it is |
|---|---|
| **README.md** | This page |
| [LOOP.md](LOOP.md) | Instructions for an automatic research loop. Point a new session here |
| [FINDINGS.md](FINDINGS.md) | What is known: how it works, every result, dead ends, ceilings, prior papers, glossary |
| [IDEAS.md](IDEAS.md) | What to try next, ranked, with cost |
| [NOTES.md](NOTES.md) | The loop's diary: one entry an experiment, prediction first |
| `results.csv` | The scoreboard. Every run of the test bench adds a row |
| `harness.py` | The test bench: data, tree, replay, price, scoring. The only place numbers come from |
| `pickers.py` | Every picker tried. Add new ones at the bottom |
| `helper_modal.py` | The Modal run behind `suggest_1b`: the squeezed 1B's scores and its own best tokens (card H39, run 2026-12-09) |
| `over.py`, `h39.json` | A picker against a champion at the same tree size; the three-seed results of card H39 |
| `lists_1b.py`, `h39_lists.json` | How often the 1B's own list holds the right token when the drafter's top 16 does not |
| `stop_sweep.py`, `h39_stop.json` | The tree size rule for the champion, chosen for each fifth of the prompts on the other four |
| `fresh.py` | Scoring pickers on prompts they were not fitted on. `--check` runs it on the old prompts and must give the champion's numbers |
| `locked_modal.py` | The Modal job that runs `fresh.py` on the fresh prompts of card H02, so the locked half never reaches the laptop. Written, **not run** |
| `spend.json` | What the Modal runs of this folder cost, by estimate |
| `pack_inputs.py`, `inputs/` | 133 MB of saved data the bench needs. Not in git; `pack_inputs.py` rebuilds it from `run_logs/` |

Older scripts and the detailed write-up, kept as they ran: [../branch_judge_20261209](../branch_judge_20261209/README.md).

## Summary

**Question.** The drafter usually lists the right token and the tree often leaves it out. Can a better picker make decoding
20% faster with the same output?

**Answer.** At the bar in replay, not over it: +19.99% (95% +18.26 to +21.70) against a bar of +20%. All numbers are tokens per second over today's decoder, same 80
prompts, 4-bit target, 32 GB/s.

| Picker | Tokens per round | Acceptance per token | Added ms a round | Tokens/s gain |
|---|---:|---:|---:|---:|
| Today's tree (DDTree) | 4.34 | 77.6% | – | – |
| Best with no extra model: `judge_look`, tree size set by chance | 4.95 | 80.8% | 0.5 (assumed) | **+11.18%** |
| A 1B model ranks the drafter's guesses: `squeezed_1b`, tree size set by chance | 5.74 | 83.7% | 28.6 (estimated) | +13.52% |
| Best of all: the 1B also adds its own top 4, branches it has not read keep growing, tree size set again: `suggest_1b_grow` | 6.17 | 85.4% | 28.6 (estimated) | **+19.99%** |
| Ceiling: perfect picking from the drafter's top 16 | 6.95 | 87.7% | – | +60% |

<!-- checks
+11.18% = research/tree_picker_20261209/results.csv :: where picker=judge_look, rows_asked=64, seeds=3 -> gain_pct
+13.52% = research/tree_picker_20261209/results.csv :: where picker=squeezed_1b, rows_asked=64, seeds=3 -> gain_pct
80.8% = research/tree_picker_20261209/results.csv :: where picker=judge_look, rows_asked=64, seeds=3 -> acceptance_per_token_pct
83.7% = research/tree_picker_20261209/results.csv :: where picker=squeezed_1b, rows_asked=64, seeds=3 -> acceptance_per_token_pct
+19.99% = research/tree_picker_20261209/h39_stop.json :: out_of_fold.gain_pct
+18.26 = research/tree_picker_20261209/h39_stop.json :: out_of_fold.lo95
+21.70 = research/tree_picker_20261209/h39_stop.json :: out_of_fold.hi95
85.4% = research/tree_picker_20261209/h39_stop.json :: out_of_fold.acceptance_per_token_pct
6.17 = research/tree_picker_20261209/h39_stop.json :: out_of_fold.tokens_per_round ~ 0.006
-->

**Basis.** Llama-3.1-8B-Instruct, NF4 target and DFlash drafter, 80 MT-Bench first turns of at most 160 tokens, saved lists and
answers. Oracle replay, five folds by prompt. Price: `lab/price.py`, Voyager `db08440`, 32 GB/s.

**Limits.** A replay, not a live decoder. The 80 prompts have been used for every decision so far. The 0.5 ms scorer and the 1B
model's time are estimates. Training luck moves a trained picker by about 0.3%, so its numbers differ a little between runs.
Finding the 1B's top 4 tokens on each row is not priced. Nine experiments have used these prompts since the last fresh set, so
the best row needs fresh prompts (card H02) before it is a claim.

**Reproduce.**

```bash
cd research/tree_picker_20261209
OMP_NUM_THREADS=1 python harness.py --check
OMP_NUM_THREADS=1 python harness.py judge_look --rows 64 --stop 0.02 --seeds 3
OMP_NUM_THREADS=1 python over.py suggest_1b suggest_1b_grow squeezed_1b_grow --seeds 3 --out h39.json
OMP_NUM_THREADS=1 python stop_sweep.py suggest_1b_grow --seeds 3 --out h39_stop.json
OMP_NUM_THREADS=1 python fresh.py --check
```
