---
id: H02
title: A fresh, locked evaluation set with saved references, draft lists and per-node target probabilities
idea: Collect fresh test questions that nothing has been tuned on
proposed_by: claude
so_far: Built: 160 fresh prompts on the Modal volume, 80 of them locked; the baseline is priced on both halves. One look taken (card H39)
cost: None left
kind: infrastructure
thread: infrastructure
serves: evaluation
status: closed
rank: 3
updated: 2026-12-10
owner:
done_when: 120 or more fresh prompts sit on the Modal volume only, with the split file committed first; the 24-row baseline is priced on them through lab/price.py; the row is in PROTOCOL.md section 3.
next: Nothing. A later card takes its one look at the locked half through research/tree_picker_20261209/locked_modal.py, with the owner's yes, and writes the look in its Log.
outcome: built
result: 160 fresh prompts with answers, draft lists and target scores on the Modal volume, 80 of them locked, for about $2.30. Today's 24-row decoder commits 4.651 tokens per round (23.87 tokens/s) on the locked half and 4.576 (23.49) on the open half.
learned: A locked test is practical when the look is a Modal job: the first card to use it (H39) found its token gains held on fresh prompts, which the worn 80 could not have shown.
evidence: research/fresh_prompts_20261209, research/tree_picker_20261209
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
- 2026-12-09: step 1 done, at the owner's "Yes, prepare H02" (the tree picker of card H39 stands at the +20% bar on the worn
  prompts). Home: `research/fresh_prompts_20261209`. Decisions:
  - **160 prompts, 80 open and 80 locked**, fixed by `make_split.py` in `split.json`. The open half replaces the worn 80 for
    development; the locked half stays on the volume.
  - **Sources.** 75 Vicuna-bench questions (hand-written like MT-Bench; 5 of its 80 repeat or nearly repeat an MT-Bench
    question and are dropped), 28 HumanEval, 28 SVAMP and 29 CNN/DailyMail articles of 150 to 450 words. None is a source
    of the word-pair table or of the 80 first turns. MT-Bench second turns are not used: each needs the first-turn answer
    as context, and the first turns are the worn prompts.
  - **What the run saves.** As in plan step 2, with one change: the target's own top 32 with log chances at every reference
    position (new option `--target-topk` of `tools/future_feature_probe.py`) stands in for "every verified node". It covers
    the nodes on the accepted path; a node below a wrong guess needs a live tree pass. The 384-token answers for quality are
    left to a second run on the same prompts, when a lossy card needs them.
  - **Cost.** About 57 minutes of an A100-80GB and $2.80, projected from the November run's saved timings; the two-hour
    timeout caps it at $5.89.
- 2026-12-09: the ask, in five lines. *What runs:* `collect_modal.py`, first with `--limit 4`, then all 160 prompts.
  *Why this:* it is the only way to get prompts nothing was tuned on, and one run serves every later card. *Command:*
  `MODAL_PROFILE=ryan10035869 modal run --env main research/fresh_prompts_20261209/collect_modal.py`. *Cost:* about $0.20,
  then about $2.80, capped at $5.89. *What ends it:* 160 prompts with answers, draft lists and target scores on the volume.
  Not yet built: the Modal job that scores a picker on the locked half (the next step of card H39).

<!-- checks
160 = research/fresh_prompts_20261209/split.json :: total
80 = research/fresh_prompts_20261209/split.json :: halves.locked.prompts
75 = research/fresh_prompts_20261209/split.json :: sources.vicuna_bench.take
28 = research/fresh_prompts_20261209/split.json :: sources.humaneval.take
29 = research/fresh_prompts_20261209/split.json :: sources.cnn_dailymail.take
150 = research/fresh_prompts_20261209/split.json :: sources.cnn_dailymail.min_words
450 = research/fresh_prompts_20261209/split.json :: sources.cnn_dailymail.max_words
el: _ = run_logs/dflash_topk_sphinx_20261113/resource.json :: elapsed_seconds
tk: _ = run_logs/dflash_topk_sphinx_20261113/summary.json :: topk_seconds
rate: _ = research/family_sweep_20261209/spend.json :: rate_usd_per_second
57 = calc :: (2 * (el - tk) + tk) / 60
$2.80 = calc :: (2 * (el - tk) + tk) * rate
$5.89 = calc :: 7200 * rate
-->

- 2026-12-10: collected, on the owner's "Yes, start it". The split was committed first (`5542188`). Smoke test: four prompts,
  one of each source, $0.17. The run: 160 prompts and 22401 answer positions in 43 minutes of an A100-80GB, about $2.13
  against a projection of $2.80; $2.30 in all. The target's own top 32 is saved at every position. Everything is on the
  volume `specdecoding-results` (stages `fresh_sphinx_topk_20261209` and `fresh_data_sphinx_20261209`); the laptop has counts,
  the spend and a list of prompt hashes, with no text and no answers. Still open under `done_when`: pricing the baseline on
  the new set.

<!-- checks
22401 = research/fresh_prompts_20261209/collect.json :: positions
160 = research/fresh_prompts_20261209/collect.json :: prompts
secs: _ = research/fresh_prompts_20261209/collect.json :: tool_seconds
43 = calc :: secs / 60
$0.17 = research/fresh_prompts_20261209/spend.json :: jobs[stage=fresh_sphinx_topk_20261209_smoke].estimated_usd
$2.13 = research/fresh_prompts_20261209/spend.json :: jobs[stage=fresh_sphinx_topk_20261209].estimated_usd
$2.30 = research/fresh_prompts_20261209/spend.json :: estimated_usd
-->

- 2026-12-10: baseline priced, and the card closed. `research/tree_picker_20261209/locked_modal.py` replayed today's 24-row
  decoder on both halves, with prices from `lab/price.py`: 4.651 tokens per round and 23.87 tokens/s on the locked half,
  4.576 and 23.49 on the open half. The rows are in lab/PROTOCOL.md section 3. That run was also card H39's one look at
  the locked half; the volume's `looks.json` records it. Not done from the original plan: the 384-token answers for quality
  (a second run when a lossy card needs them), and target scores below a wrong guess (they need a live tree pass).

<!-- checks
4.651 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.today.tokens_per_round
23.87 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.today.tokens_per_s
4.576 = research/tree_picker_20261209/fresh_look_H39.json :: groups.open.today.tokens_per_round
23.49 = research/tree_picker_20261209/fresh_look_H39.json :: groups.open.today.tokens_per_s
-->
