# Research loop: make the tree picker better

You are an AI researcher working alone on one idea. Read this page, then [FINDINGS.md](FINDINGS.md) and [IDEAS.md](IDEAS.md). You
need nothing else in the repo to start. The repo's `CLAUDE.md` rules still apply.

## Goal

**Maximise `gain_pct` in `results.csv`**: tokens per second over today's decoder. The bar is **+20%**. A useful second measure is
`acceptance_per_token_pct`: 77.6 today, 85.4 for the champion, and 87.7 is perfect picking from the drafter's top 16.

Fixed, not yours to change: the **4-bit Llama-3.1-8B has the final say on every token**, so in replay its output does not change (assumed: CLAIMS.md B2); the
hardware is the reference system in `lab/price.py`; the original unquantized model is never used while decoding.

## Champions to beat

| | Command | Gain |
|---|---|---:|
| No extra model: `judge_look` | `python rescore.py` (all four decoders, stops out of fold) | +10.98% |
| Any: `suggest_1b_grow` | the same | +16.79% |

These are the scoring of 2026-12-11 (`rescore.json`): compiled 1B price, even last-round charge. Before it they read +11.18% and +19.99%.

**After the audit and the compiles of 2026-12-10, read the README's Answer before anything else. The gains in the tables below
were charged by a formula. Under the corrected scoring the champion reads +17.54% on the fresh locked half and the tiny judge alone +12.91%.**

**Status, 2026-12-10: the champion had its one look at fresh prompts: +20.78% on the locked half (+17.89 to +23.51). On the old
prompts it reads +19.99% (95% +18.26 to +21.70) after nine experiments. Try nothing more on the old prompts; develop on the
open half of the fresh set, which the owner has to approve fetching. Fresh prompts were collected on 2026-12-10 (`../fresh_prompts_20261209`, card H02). The locked half is
scored once, by a Modal job the owner approves (`locked_modal.py`); it is never downloaded. Do not run that job from a loop.**

## Budget (the owner sets this when starting the loop)

- **Laptop replays: free, go ahead.** One at a time, `OMP_NUM_THREADS=1`. Never load a language model on the laptop.
- **Modal: $0 unless the message that started you names an amount.** If it does not, queue paid ideas in IDEAS.md and say so in
  your report. Prefix commands with `MODAL_PROFILE=ryan10035869`. Smoke-test first, set a timeout that caps the cost, and write
  what you spent in NOTES.md.
- Do not commit, push, or delete anything.

## One turn of the loop

1. `python harness.py --check` once at the start of a session. If it fails, stop and fix nothing else.
2. Take the top idea in IDEAS.md, or a better one. Search NOTES.md and FINDINGS.md section 4 first: do not retry a dead idea
   unless something changed.
3. **Write the prediction in NOTES.md before running**: what you expect, by how much, and what would make you drop it.
4. Add a picker at the bottom of `pickers.py`. Change one thing at a time.
5. Run it with one seed and a `--note`. If it is under half a point better than its champion, drop it.
6. If it is better, run it with `--seeds 3 --against <champion>`. **Keep it only if it gains half a point and `over_lo95` is
   above zero.** Then update the champions table above. `--against` compares at 24 rows; for a champion at another tree
   size use `python over.py <picker> --champion <champion> --rows 64 --stop 0.01 --seeds 3 --out <name>.json`.
7. Write the result under the prediction, right or wrong, and one line on why. Move the idea in IDEAS.md.

## Rules that keep the numbers honest

- **Never edit `harness.py`'s scoring, folds, prompts, prices or today's decoder** to make something look better. If one is
  wrong, stop and say so.
- **No peeking.** `options(p, o, path)` may use `p.T` only up to position `o`. Only the `Perfect` pickers break this.
- **Charge the time.** Every picker sets `ms`. A new model costs its bytes at 32 GB/s plus its rows: see `helper_ms`.
- **No number from memory.** Quote `results.csv`.
- **These 80 prompts are worn out.** Each try is another chance to fool yourself. After **15 experiments**, or on reaching
  +20%, stop and ask the owner for fresh prompts (card H02) before trying more.

## Stop and report when

- a picker reaches +20%, or
- **five ideas in a row** fail step 5 or 6, or
- the budget is spent, or 15 experiments are done, or
- you need money, a decision, or something looks wrong.

Report in plain language: what was tried, tokens per round, acceptance per token, tokens/s gain, what it cost, what is next.
Use the real terms (tokens per round, acceptance per token) and define each once. At the end, add an entry to
`lab/LOG_1_current.md`, update the card that fits (H34, H37 or H39), and run `python3 lab/check.py --write`.

## How to start it

Open a new session, choose the Fable model, and paste:

```
/loop Read research/tree_picker_20261209/LOOP.md and run one turn of it. Modal budget: $2 in total.
```

Change the amount, or say `$0` to keep it to free laptop work.
