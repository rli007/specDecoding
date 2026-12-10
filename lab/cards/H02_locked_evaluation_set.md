---
id: H02
title: A fresh, locked evaluation set with saved references, draft lists and per-node target probabilities
idea: Collect fresh test questions that nothing has been tuned on
proposed_by: claude
so_far: Not started
cost: One Modal run, not priced
kind: infrastructure
thread: infrastructure
serves: evaluation
status: framed
rank: 3
updated: 2026-12-01
owner:
done_when: 120 or more fresh prompts sit on the Modal volume only, with the split file committed first; the 24-row baseline is priced on them through lab/price.py; the row is in PROTOCOL.md section 3.
next: Free. Pick the prompt sources and write the collection command and its cost from the November archive runs. Then ask for one Modal run.
---

## Why

A result is only as good as the prompts it was not tuned on. Every one of the 80 prompts in use has been a
fit, tuning or test prompt in some study, the repo has no single split (PROTOCOL.md section 3 lists five
baseline values for one decoder), and the three pilots of 2026-11-30 each rest on five test prompts.

What it unlocks: a test set no session has seen; the target's probability for every verified node, which
lets acceptance rules be scored offline (CLAIMS.md A12 says no saved run recorded them); and task checks
(code that runs, a right number) for lossy methods.

## Plan

1. Free: choose sources (for example MT-Bench second turns plus two task sets with checkable answers),
   at least 120 prompts, none from question ids 81 to 160. Write and commit the split file before anything
   is generated.
2. One Modal run: the NF4 target's greedy references to 160 tokens, the DFlash top-32 lists at every
   position, the target's probability for every verified node, and plain 384-token answers for quality.
3. Keep the locked half on the Modal volume only. A file on the laptop can be read by any script, so
   "scored once per card" cannot be kept there. A look is then a Modal job, which the owner approves anyway.
4. Price the baseline on the new set through `lab/price.py`; add the row to PROTOCOL.md section 3.

## Log

- 2026-11-30: written. Nothing collected.
