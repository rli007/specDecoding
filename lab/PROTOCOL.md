# The research loop

How work is done in this repo, on one page. `CLAUDE.md` holds the rules that are always in force;
this file is read when you start a cycle. The slash commands (`/cycle`, `/survey`, `/frame`, `/audit`)
walk you through it.

The loop exists to stop four things that have already happened here: numbers quoted on the wrong basis,
papers cited without being read, ideas retried because nobody saw they were dead, and sessions drifting
into sweeps with no prediction and no stop rule.

## 1. The records

| Record | Holds | Edited by |
|---|---|---|
| [CLAIMS.md](../CLAIMS.md) | What we currently believe, with basis, tier and evidence path | Hand, one row at a time |
| `lab/cards/H##_*.md` | One hypothesis each: mechanism, ceiling, prediction, kill rule, log, result | Hand |
| [QUEUE.md](QUEUE.md) | The ranked list of cards | `python lab/check.py --write` only |
| `lab/papers/<key>.md` | One paper each: identity, reading depth, numbers with their location | `lab/ingest.py`, then hand for "What it means for us" |
| [LITERATURE.md](LITERATURE.md) | The index of papers, by topic and depth | `python lab/check.py --write` only |
| The research log: [LOG.md](LOG.md) (index), `LOG_1_current.md`, `LOG_2_settled.md`, `LOG_3_history.md`, `LOG_4_data_and_documents.md` | Every experiment, report and saved result set: what was asked, done and found, and the takeaway. Sorted by how much it matters now. | Hand, one entry per result; the index by `--write` |
| `research/<topic>_<YYYYMMDD>/` | One experiment: script, result files, README | Hand; never moved or renamed |
| [price.py](price.py) | The only pricing code | Rarely |
| [check.py](check.py) | The mechanical checks | Rarely |

One home per fact. If something is wrong, fix it where it lives. Do not write a new summary.

For a hardware proposal, use the [shared-row literature comparison](../CLAIMS.md#what-a-second-row-role-buys-on-sphinx-2026-12-01) and the [priced worked example](cards/H10_cheaper_drafting.md#what-the-extra-rows-must-earn). State which later pass or memory transfer disappears and how the effect should change on a different hardware basis.

## 2. One cycle

A cycle takes one card one rung up the evidence ladder, then stops. Rungs, cheapest first:

1. **Arithmetic** on saved numbers (free).
2. **Oracle bound** from saved data: the most the idea could give if it worked perfectly (free).
3. **Offline replay** with a held-out split (minutes, CPU).
4. **Live pilot** (Modal, dollars).
5. **Full measurement**, with an equal-output check or a quality score.

| Stage | What you do | You may leave when | Owner |
|---|---|---|---|
| **Orient** | Run `python3 lab/check.py --brief`. Read QUEUE.md, the card, the first 27 lines of CLAIMS.md (basis and tiers) and only the rows the card cites. Take the top card nobody is running, or the one the owner names. | You can say what the card predicts and what would kill it. | |
| **Survey** | Find the closest prior work in LITERATURE.md. If the closest papers are not at depth `read`, run `/survey`. | The card's `prior_art` papers are opened, not just named. | |
| **Frame** | Fill the card: mechanism, ceiling, prediction, kill rule, plan. Search the research log and the closed cards first. | `python lab/check.py` passes with the card at `framed`. | Approves the card and its first run |
| **Bound** | Rungs 1 and 2. Price with `lab/price.py`. | The ceiling after pricing is written on the card. If it is under the bar in section 3, close the card now. | |
| **Test** | The cheapest run that can fail the kill rule. One change per run. Score the baseline on the same prompts in the same script. | Result files exist, written by the script. | Approves each run |
| **Audit** | `/audit`: fresh agents recompute the headline numbers from the files and try to refute the conclusion. Two lenses for an ordinary result; all six before a headline changes. | Every objection is fixed or written under Limits. | |
| **Record** | Finish the README (Question, Answer, Basis, Limits, Reproduce) with a `checks` block. Edit the CLAIMS.md row. Write the result beside the prediction on the card. Add an entry to the research log. `python3 lab/check.py --write`. | The checker passes. | |
| **Decide** | Close the card, or set `next` to the following rung. Re-rank the queue if the result changes other cards. | The card says what happens next. | Decides on anything above rung 3 |

Write the prediction and the kill rule **before** the run, and never edit them afterwards. A result that
surprises you is information about your model of the problem; a closed card says in its `learned` line what
you now believe differently.

**Looking is free.** Reading saved raw cases with no hypothesis yet (which rounds stopped, and why) needs no
card and no approval. It is where hypotheses come from. Write what you saw into the card you then frame.

**Three kinds of card.** A *hypothesis* can be confirmed or killed by a run. A *question* can only be answered
by a person; it carries the question and which claims move with the answer. An *infrastructure* card builds
something and says when it is done. Every card names the need it serves, and QUEUE.md shows the needs that
have no card.

## 3. Scoring a method

**Reference system.** NF4 weights with INT6 activations, 32 GB/s DRAM, 64x64 array, Voyager `db08440`
(`price.REFERENCE`). This is the balanced system: memory delivers exactly the 64 weights per cycle the
array loads. Also report NF4 at 64 GB/s (above balance) when the idea touches verification cost.
Other array sizes and bandwidths that are already compiled: `python lab/price.py --table`.

**Baseline to beat.** DFlash + DDTree, block 13, 24 rows. Its speed depends on the prompts:

| Prompt set | Tokens/round | Tokens/s | Source |
|---|---:|---:|---|
| 16 first turns, ids ending 2 or 3 (the tree shape was tuned on these) | 4.425 | 22.71 (3.36x) | CLAIMS.md A3, A5 |
| All 80 first turns | 4.343 | 22.29 (3.30x) | CLAIMS.md A12 |
| 86, 96, 106, 116, 126 | 4.46 | 22.92 | CLAIMS.md A13 |
| 89, 97, 107, 119, 127, oracle replay | 4.59 | 23.55 | CLAIMS.md A14, A15 |
| 89, 97, 107, 119, 127, live packed decoder (its text differs from sequential on 4 of 5) | 4.63 | 23.78 | CLAIMS.md A14 |
| Fresh set of card H02, locked half: 80 prompts, on the Modal volume only | 4.651 | 23.87 | `research/tree_picker_20261209/fresh_look_H39.json` |
| Fresh set of card H02, open half: 80 prompts | 4.576 | 23.49 | the same file |

All seven rows cost the same 194.80 ms per round; only the prompts differ.

<!-- checks
4.425 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> tokens_per_step
22.71 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> tok_s
3.36x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> speedup
ms: 194.80 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> step_ms
plain: _ = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> plain_ms
t80: 4.343 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=ddtree_24 -> tokens_per_round
22.29 = calc :: 1000 * t80 / ms
3.30x = calc :: t80 * plain / ms
22.92 = research/row_pilots_20261130/summary.json :: baseline.tokens_s
ra: _ = research/row_pilots_20261130/summary.json :: baseline.rounds
ta: _ = research/row_pilots_20261130/summary.json :: baseline.tokens
4.46 = calc :: ta / ra
4.59 = research/layer_contribution_20261130/summary.json :: branch.test.plain.24.tokens_per_round
23.55 = research/layer_contribution_20261130/summary.json :: branch.test.plain.24.tok_s
23.78 = research/sphinx_quality_20261130/summary.json :: modes.live_original.matched_tokens_s
lt: _ = research/sphinx_quality_20261130/summary.json :: modes.live_original.matched_tokens
lr: _ = research/sphinx_quality_20261130/summary.json :: modes.live_original.rounds
4.63 = calc :: lt / lr
4.651 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.today.tokens_per_round
23.87 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.today.tokens_per_s
4.576 = research/tree_picker_20261209/fresh_look_H39.json :: groups.open.today.tokens_per_round
23.49 = research/tree_picker_20261209/fresh_look_H39.json :: groups.open.today.tokens_per_s
-->

Plain DDTree is also no longer the strongest published tree: trees that condition on the path report
double-digit gains over it on GPUs (CLAIMS.md A12). None is reproduced here yet (card H06). A method claim
says how it compares with them.

So **never compare against a baseline number from another prompt set.** Re-score the baseline on your prompts,
in your script, and report the paired difference with a 95% interval from a bootstrap over prompts.

**Prompts.** The saved data is 80 MT-Bench first turns (question ids 81 to 160), 160 tokens, user-only prompt.
Use one of two protocols and say which:

- *Fixed split*, for anything fitted on collected data: fit = ids ending 1, 3, 4 or 8 (32 prompts);
  validation = ids ending 5 (8); test = ids ending 0, 2, 6, 7 or 9 (40).
- *Five folds*, for offline tree policies: fold = `(id % 10) // 2`; fit on three, select on one, score the fifth.

Every choice (size, shape, threshold, stopping point) is made on fit or validation data. The test prompts are
scored **once per card**, at the end; write each look in the card's Log. A second look after a change makes
the result validation-tier. Every one of the 80 prompts has been used in some role already, so a result on
them is a development result. The test is the fresh set of card H02 (2026-12-10, ids 201 to 360): develop on its open half;
its locked half is scored once per card by a Modal job (`research/tree_picker_20261209/locked_modal.py`), never downloaded.

**What counts.** A result is a gain when it is priced through `lab/price.py` with every added pass, row and
scorer charged, and the interval of the paired difference excludes zero. `python3 lab/gain.py` computes that
difference from a per-prompt file. The owner's bar for a headline method is **+20% tokens/s over the
baseline** on the reference system. A gain under 5% stays on its card and does not go into CLAIMS.md
section A: the controller and cache work that the cost model leaves out has not been measured, and 12.3 ms
of it per round, about 6% of a round, would already swap the two best methods (CLAIMS.md B3).

**Lossless and lossy are separate columns.** Greedy acceptance against the unchanged target is the lossless
claim; it is an oracle projection until a live decoder reproduces the sequential quantized output
(CLAIMS.md B2). Anything that changes the target or relaxes acceptance is lossy and needs, on the same
prompts: a paired judge score (`tools/judge_typical_turn1.py`, `gpt-4o-2024-08-06`), task checks where they
exist (code that runs, the right number), and time to a completed answer with its length.

**Evidence tier.** measured, oracle replay, projection, borrowed, hypothetical (defined at the top of
CLAIMS.md). The weakest link decides the tier of a combined number. Say the tier next to the number.

## 4. Runs and approvals

The owner approves every run; one approval covers one run. To make that fast, ask with five lines:
what runs, why it is the cheapest test that can fail the kill rule, the command, the time or dollars, and
what result ends the card.

| Kind | Examples | Rule |
|---|---|---|
| Reading | Opening files, CSV or JSON arithmetic, `lab/check.py`, `lab/price.py`, `lab/test_check.py` | Not a run. No approval. |
| Offline replay | Re-scoring saved lists or pools on the CPU; fitting a small scorer | Ask. One at a time, `OMP_NUM_THREADS=1`. No LLM is loaded on the laptop. |
| Compile | `campaign.py` (Voyager) | Ask. One at a time, single thread. |
| Paid | Anything on Modal | Ask with a dollar estimate. `MODAL_PROFILE=ryan10035869`. Record the spend in the folder's `spend.json`. |

Sub-agents read, search and review. They never load a model, compile, or launch anything.

## 5. Rules that keep the record true

1. **Code writes numbers; documents quote them.** A script writes the result file. The README and CLAIMS.md
   quote it, and a `<!-- checks -->` block ties each headline number to its cell (syntax at the top of
   `lab/check.py`). Never type a number from memory or from another document's prose. The checker tests
   only numbers that have a check line, and it lists the CLAIMS.md sections that have none.
2. **A number without its basis is not quotable**: model, precision, GB/s, prompt set, tier.
3. **No paper from memory.** A paper enters the ledger by being opened. Its depth says how far it was read,
   and LITERATURE.md says what each depth may be used for. A number from a paper carries its table or section.
4. **"Not measured" and "not found" are answers.** Write them instead of filling a gap.
5. **A dead idea stays dead until something changes.** Before framing, search the research log and the closed cards.
   To reopen one, name the new fact.
6. **A fresh agent checks before a claim changes.** It gets the files, not your conclusion.
7. **Negative results are results.** Close the card with the number beside the prediction.
8. **Price one way.** `lab/price.py`. It never draws a line from 1 row to 2 rows, and tokens per round already
   include the root token.
9. **A run that failed is recorded as failed.** Never fill a table with a remembered, estimated or placeholder
   number, and never report a subsample, a different metric or the best of several tries without saying so.
10. **Do not move the goalposts.** The session whose result is being judged does not edit the prediction, the
    kill rule, the prompt split, the baseline or `lab/price.py`. If one of them is wrong, say so and ask the owner.

## 6. Several sessions at once

- Before you start work on a card, set `status: running`, `owner:` (a short session label and the date) and
  `updated:`, and run `python lab/check.py --write`. If a card is already running, pick another.
- One session writes a card. Others may append to its Log.
- If you stop before the card closes (a cycle ends, or you are waiting for the owner), release it: set
  `status: framed`, clear `owner`, set `updated`, and write the next step in the Log. `running` means a
  session is working on it now.
- Re-read a ledger just before you edit it, and change only the rows you own.
- QUEUE.md and LITERATURE.md are regenerated, never merged by hand.
- A running card untouched for a week is flagged by the checker: finish it, park it, or release it.

## 7. The research log

CLAIMS.md says what we believe. The log says what was done, result by result, so that nobody has to open a
folder to learn its conclusion. Every experiment, report and saved result set has an entry, and the checker
fails if a research folder, a report, a document, an experiment family or a closed card is missing.

- **Triage, not chronology.** `LOG_1_current.md` holds what today's work stands on and the leads still open;
  it is the one file to read in full. `LOG_2_settled.md` holds what is known and not driving work.
  `LOG_3_history.md` holds work on earlier cost bases: direction only, no numbers to quote.
  `LOG_4_data_and_documents.md` lists saved data and which documents are still current.
- **Adding a result.** Copy the form of any entry: a heading `### Title (YYYY-MM-DD, verdict)` and the lines
  Asked, Did, Found, Takeaway, Where (plus "Reopen if" for a negative result). Put it in part 1 if it changes
  what is done next, else part 2. Tie its numbers to file cells by adding `[the entry's title]` and check
  lines to `LOG_checks.txt`.
- **The ideas table** at the top of LOG.md is built from four card fields: `idea`, `proposed_by`, `so_far`, `cost`.
  Fill them in plain words when you frame a card, and update the last two after every run.
- **Moving a result.** When an entry in part 1 stops driving work, cut it and paste it into part 2. Keep
  part 1 under 50 KB; the checker warns past that.
- Find out whether something was tried: `grep -i -n -E "keyword|keyword" lab/LOG_*.md`.

## 8. When to stop

- A card closes at the first rung that fails its kill rule.
- If the ceiling after pricing is under the bar, close at the Bound stage. That is the cheapest good outcome.
- Three cards in a row on one thread that close with no gain: stop proposing on that thread, write what the
  three have in common on a card, and ask the owner.
- A question only a person can answer (the compiler's author, the mentors) becomes a `parked` card whose
  `blocked_on` is the question, so it stays visible in the queue.
- Every five closed cards, read the closed table: were the predictions any good, and should the ranking change?
