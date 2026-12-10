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
| `helper_modal.py` | A Modal run that is written and not run yet (about $0.10, needs the owner's yes) |
| `pack_inputs.py`, `inputs/` | 90 MB of saved data the bench needs. Not in git; `pack_inputs.py` rebuilds it from `run_logs/` |

Older scripts and the detailed write-up, kept as they ran: [../branch_judge_20261209](../branch_judge_20261209/README.md).

## Summary

**Question.** The drafter usually lists the right token and the tree often leaves it out. Can a better picker make decoding
20% faster with the same output?

**Answer.** Partly, so far. All numbers are tokens per second over today's decoder, same 80 prompts, 4-bit target, 32 GB/s.

| Picker | Tokens per round | Acceptance per token | Added ms a round | Tokens/s gain |
|---|---:|---:|---:|---:|
| Today's tree (DDTree) | 4.34 | 77.6% | – | – |
| Best with no extra model: `judge_look`, tree size set by chance | 4.95 | 80.8% | 0.5 (assumed) | **+11.18%** |
| Best of all: `squeezed_1b`, tree size set by chance | 5.74 | 83.7% | 28.6 (estimated) | **+13.52%** |
| Ceiling: perfect picking from the drafter's top 16 | 6.95 | 87.7% | – | +60% |

<!-- checks
+11.18% = research/tree_picker_20261209/results.csv :: where picker=judge_look, rows_asked=64, seeds=3 -> gain_pct
+13.52% = research/tree_picker_20261209/results.csv :: where picker=squeezed_1b, rows_asked=64, seeds=3 -> gain_pct
80.8% = research/tree_picker_20261209/results.csv :: where picker=judge_look, rows_asked=64, seeds=3 -> acceptance_per_token_pct
83.7% = research/tree_picker_20261209/results.csv :: where picker=squeezed_1b, rows_asked=64, seeds=3 -> acceptance_per_token_pct
-->

**Basis.** Llama-3.1-8B-Instruct, NF4 target and DFlash drafter, 80 MT-Bench first turns of at most 160 tokens, saved lists and
answers. Oracle replay, five folds by prompt. Price: `lab/price.py`, Voyager `db08440`, 32 GB/s.

**Limits.** A replay, not a live decoder. The 80 prompts have been used for every decision so far. The 0.5 ms scorer and the 1B
model's time are estimates. Training luck moves a trained picker by about 0.3%, so its numbers differ a little between runs.

**Reproduce.**

```bash
cd research/tree_picker_20261209
OMP_NUM_THREADS=1 python harness.py --check
OMP_NUM_THREADS=1 python harness.py judge_look --rows 64 --stop 0.02 --seeds 3
```
