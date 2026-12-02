---
name: cycle
description: Run one cycle of the research loop on one hypothesis card: orient, check prior work, bound the idea, ask for the cheapest decisive run, record the result. Use when asked to continue the research, pick up where things left off, work on a card, or "do the next thing".
argument-hint: [card id, e.g. H03; empty = top of the queue]
---

# One research cycle

You take ONE card ONE rung up the evidence ladder and then stop. Read `lab/PROTOCOL.md` sections 3 to 5 before you ask for your first run; you do not need it to orient.

State of the loop right now:

!`python3 lab/check.py --brief 2>&1 | head -14`

Card requested: $ARGUMENTS (if empty, take the highest-ranked card whose status is `framed`. An `idea` card needs `/frame` first. A `parked` card waits for a person: say what it waits for and move on).

## Steps

1. **Orient.** Read `lab/QUEUE.md`, then the card in `lab/cards/`, then the entries on the card's topic in `lab/LOG_1_current.md` (what is already known), then the first 27 lines of CLAIMS.md (basis and evidence tiers) and only the rows the card cites. Say in two sentences what the card predicts and what result would kill it. If the checker above reports errors, fix those first or tell the owner; do not build on a broken record.
2. **Claim it.** Set `status: running`, `owner: <short session label>, <today>`, `updated: <today>` on the card, then run `python3 lab/check.py --write`. If the card is already running under another owner, pick the next one.
3. **Prior work.** Every key in the card's `prior_art` must be at depth `read` before a result may be compared with it. If the closest ones are not, run `/survey` for them first.
4. **Bound it for free.** Do the arithmetic and any oracle bound that saved files allow. Price with `lab/price.py` (never your own formula). Write the ceiling after pricing in the card's Log. For a hypothesis card that serves `lossless-gain`: a ceiling under 5% closes the card now (`outcome: infeasible`); a ceiling under 20% cannot be the headline alone, so say that and let the owner decide. Cards that serve other needs have no speed bar.
5. **Ask for the run.** Find the cheapest run that can fail the kill rule. Ask the owner in five lines: what runs, why it is the cheapest decisive test, the exact command, the time or dollars, and what result ends the card. Do not run anything before the owner says yes. One yes covers one run.
6. **Run and record.** The script writes its own result files into `research/<topic>_<YYYYMMDD>/`. It scores the baseline on the same prompts. Write the README with Question, Answer, Basis, Limits, Reproduce and a `<!-- checks -->` block for every headline number.
7. **Audit.** Run `/audit research/<folder>` and fix or record every objection. Before a headline number in CLAIMS.md changes, run `/audit research/<folder> full`.
8. **Close the loop.** On the card: add a dated Log entry with the result beside the prediction. Then either close it (`status: closed`, `outcome`, `result`, `learned`, `evidence`, `claims`; `evidence` is an existing path: the research folder, or for a close at the Bound stage the saved file the arithmetic used), or release it for the next session (`status: framed`, `owner` cleared, `next` updated). Never leave a card `running` when you stop. Edit the CLAIMS.md row if a claim changed. Add an entry for the experiment to the research log (`lab/LOG_1_current.md` if it changes what is done next, else `lab/LOG_2_settled.md`; the form is in lab/PROTOCOL.md section 7), with its check lines in `lab/LOG_checks.txt`. Run `python3 lab/check.py --write` until it passes.
9. **Tell the owner** in plain words: what was predicted, what happened, what you now believe differently, and the single next step.

## Hard limits

- No model loads, replays, compiles or Modal jobs without the owner's yes in this conversation.
- Never type a number from memory. Quote the file a script wrote.
- Do not edit a prediction or a kill rule after a run, and do not change `lab/price.py`, the prompt split or the baseline to make a result pass.
- If the run fails, the result is "failed", with the error. Not a number.
