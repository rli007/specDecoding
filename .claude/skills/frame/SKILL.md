---
name: frame
description: Turn a research idea into a hypothesis card with a mechanism, a ceiling, prior art, a prediction and a kill rule, before any compute is spent. Use when the owner proposes an idea, asks "would X work", asks for new ideas, or when a cycle ends with a follow-up worth testing.
argument-hint: [the idea in a sentence]
---

# Frame an idea as a card

Idea: $ARGUMENTS

A card costs nothing to write and saves runs. Nothing is executed here except reading files and `lab/price.py`.

1. **Has it been tried?** Search before you think:
   `grep -i -n -E "<keyword>|<keyword>|<keyword>" lab/LOG_*.md lab/cards/*.md CLAIMS.md` (one alternative per keyword; try synonyms). The research log covers every experiment so far; `lab/LOG.md` is its index
   If a row matches, read its source. To reopen a dead idea you must name the fact that changed.
2. **Mechanism.** Say which term of `speedup = tokens per round x plain ms / (verify ms + draft ms)` moves and why. Name the binding resource on the reference system (NF4 at 32 GB/s: memory traffic; every pass streams the weights once) and say whether the idea relieves it. An idea that only pays when memory outruns the array belongs to the above-balance case; say so.
3. **Ceiling.** The most it could give if it worked perfectly, priced with `lab/price.py`. Use CLAIMS.md section F, the oracle bounds in A10, A12 and A15, or new arithmetic that you show. If you cannot bound it from saved files, the first rung of the plan is the bound.
4. **Prior art.** Look in `lab/LITERATURE.md`. List the closest papers by key. If the closest ones are below depth `read`, say so on the card and plan a `/survey` before any comparison. Write "none found (searched YYYY-MM-DD)" only after a `/survey` with discovery turned on.
5. **Prediction and kill rule.** A number with its basis and prompt set, and the result that ends the card. These are never edited after a run.
6. **Plan.** The ladder from PROTOCOL section 2, cheapest rung first, with the command, cost and prompt split for each run.
7. **Write the card.** If the idea already has a card with status `idea`, fill that card. Otherwise copy `lab/cards/_template.md` to `lab/cards/H<next number>_<short_name>.md`, fill every field down to `prior_art`, set `status: framed`, pick a `rank` (ceiling after pricing x chance it works / cost of the next test), and run `python3 lab/check.py --write`.
8. **Show the owner** the card in five lines and ask whether to rank it above or below the current top card.

If the owner asked for several ideas, frame at most three, and say which one you would test first and why.
