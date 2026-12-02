---
name: audit
description: Independent check of a result before it changes a claim. A fresh agent recomputes the headline numbers from the files and others try to refute the conclusion (wrong basis, leaked test prompts, uncharged cost, oracle read as a working decoder). Use after any experiment, before editing CLAIMS.md, or when asked to check, verify or review a result.
argument-hint: [research folder or CLAIMS.md section, e.g. research/row_price_20261130 or A12]
---

# Audit a result

Target: $ARGUMENTS

You wrote the result, so you are the wrong one to check it. This hands the files, not your conclusion, to agents with a clean context.

1. Run `python3 lab/check.py`. Mechanical errors come first: fix them.
2. Run the Workflow tool with the saved workflow `result-audit` (script: `.claude/workflows/result-audit.js`) and args `{ "target": "<folder or CLAIMS.md section>" }`. By default two checkers run (recompute, and wording against evidence). Add `"depth": "full"` for all six lenses; use that before a headline number in CLAIMS.md changes. It is read-only: the agents open files and do CSV or JSON arithmetic; they run no experiment.
3. It returns objections, each with the lens that raised it, the evidence, and how many independent checkers agreed. For each objection either fix the document or the script, or write it under Limits in the README. Do not argue an objection away in prose.
4. If an objection means a number is wrong, re-run the script that writes it (ask the owner first if that is a replay), never edit the number by hand.
5. Add a line to the card's Log: `audited <date>: <n> objections, <m> fixed, <k> recorded under Limits`.

What the checkers look for, so you can check yourself first:

- **Recompute**: does each headline number come out of the result files?
- **Basis**: is every number labeled with model, precision, GB/s, prompt set and tier, and is the baseline scored on the same prompts in the same script?
- **Leakage**: was anything tuned, selected or stopped on the test prompts? How many times were they looked at?
- **Price**: is every added pass, row, scorer and cache operation charged through `lab/price.py`? Is the root token counted once?
- **Overclaim**: does the wording go beyond the tier (an oracle bound called a gain, a projection called a measurement, a lossy method called lossless, five prompts called a result)?
- **Prior work**: is a comparison made against a paper that is not at depth `read`?
