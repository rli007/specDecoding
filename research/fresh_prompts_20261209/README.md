# Fresh prompts: sources, split and collection (2026-12-09, card H02)

Every result so far was tuned or scored on the same 80 MT-Bench first turns. This folder fixes a new prompt set before
anything is generated on it. **Nothing is collected yet.**

| File | What it is |
|---|---|
| `split.json` | The set: 160 prompts, their sources and rows, and which half each is in. Written by `make_split.py` |
| `make_split.py` | Writes `split.json` from a fixed seed. No model, no download |
| `vicuna_bench_question.jsonl` | The 80 Vicuna-bench questions, copied from FastChat (Apache-2.0) |
| `collect_modal.py` | The Modal run that collects answers and draft lists. Written, **not run**; needs the owner's yes |

## Summary

**Question.** Which prompts should test results that were tuned on the 80 MT-Bench first turns, and what does collecting
them cost?

**Answer.** 160 prompts in two halves of 80. The `open` half may be downloaded and tuned on; it replaces the worn 80. The
`locked` half stays on the Modal volume and is scored once per card, by a Modal job. Collecting both is one Modal run of
about 57 minutes and about $2.80; its two-hour timeout caps the cost at $5.89.

| Source | Prompts | Open | Locked | Why it is in |
|---|---:|---:|---:|---|
| Vicuna bench (FastChat question ids 1 to 80) | 75 | 37 | 38 | Hand-written in the style of MT-Bench, so it tests whether a result was fitted to the 80 prompts |
| HumanEval | 28 | 14 | 14 | Python functions to complete; the dataset has tests, so a later run can check the code |
| SVAMP | 28 | 14 | 14 | Arithmetic word problems with one right number |
| CNN/DailyMail | 29 | 15 | 14 | News articles of 150 to 450 words to summarise: long prompts, answers that copy from them |
| All | 160 | 80 | 80 | |

Five of the 80 Vicuna-bench questions repeat or nearly repeat an MT-Bench question (ids 61, 64, 67, 68 and 77) and are left
out. MT-Bench second turns, the card's first suggestion, are not used: each needs the first-turn answer as context, and the
first turns are the worn prompts.

<!-- checks
160 = research/fresh_prompts_20261209/split.json :: total
75 = research/fresh_prompts_20261209/split.json :: sources.vicuna_bench.take
37 = research/fresh_prompts_20261209/split.json :: halves.open.vicuna_bench
38 = research/fresh_prompts_20261209/split.json :: halves.locked.vicuna_bench
28 = research/fresh_prompts_20261209/split.json :: sources.humaneval.take
14 = research/fresh_prompts_20261209/split.json :: halves.locked.humaneval
28 = research/fresh_prompts_20261209/split.json :: sources.svamp.take
14 = research/fresh_prompts_20261209/split.json :: halves.locked.svamp
29 = research/fresh_prompts_20261209/split.json :: sources.cnn_dailymail.take
15 = research/fresh_prompts_20261209/split.json :: halves.open.cnn_dailymail
80 = research/fresh_prompts_20261209/split.json :: halves.locked.prompts
150 = research/fresh_prompts_20261209/split.json :: sources.cnn_dailymail.min_words
450 = research/fresh_prompts_20261209/split.json :: sources.cnn_dailymail.max_words
el: _ = run_logs/dflash_topk_sphinx_20261113/resource.json :: elapsed_seconds
tk: _ = run_logs/dflash_topk_sphinx_20261113/summary.json :: topk_seconds
rate: _ = research/family_sweep_20261209/spend.json :: rate_usd_per_second
57 = calc :: (2 * (el - tk) + tk) / 60
$2.80 = calc :: (2 * (el - tk) + tk) * rate
$5.89 = calc :: 7200 * rate
-->

**Basis.** What the run collects, for each prompt: the greedy answer of Llama-3.1-8B-Instruct at the reference system's
precision (NF4 weights, INT6 inputs) to 160 tokens, user-only prompt; the DFlash drafter's top 32 tokens for 12 slots at
every answer position; and the target's own top 32 tokens with log chances at every position, which no saved run has. Same
tool and image as the November run behind the 80 MT-Bench lists (`run_logs/dflash_topk_sphinx_20261113`). The cost is a
projection from that run's saved timings on an A100-80GB: 80 prompts took 2007.45 seconds, of which 590.64 were the lists
for two block lengths ($1.64 at the repo's rate). For 160 prompts and one block length: twice the rest, plus 590.64 seconds.

<!-- checks
el: 2007.45 = run_logs/dflash_topk_sphinx_20261113/resource.json :: elapsed_seconds
tk: 590.64 = run_logs/dflash_topk_sphinx_20261113/summary.json :: topk_seconds
rate: _ = research/family_sweep_20261209/spend.json :: rate_usd_per_second
$1.64 = calc :: el * rate
-->

**Limits.**

- The cost assumes prompts as short as MT-Bench's. The 29 news prompts are several times longer and the drafter reads the
  whole prompt at every position, so the lists may take longer than projected. The timeout is the cap.
- `collect_modal.py` and the new `--target-topk` option of `tools/future_feature_probe.py` have not run. A four-prompt smoke
  test (one of each source, about $0.20 by my estimate) comes first.
- Vicuna bench has the same authors as MT-Bench. Whether Llama 3.1 8B or Llama 3.2 1B saw any of these public sets in
  training cannot be checked.
- SVAMP is the same kind of task as GSM8K, whose training split is a fifth of the text behind the word-pair table. Report
  results by source as well as pooled.
- Answers stop at 160 tokens: enough for lossless speed, not for checking code or a final number. Longer answers for the
  lossy curve are not in this run; they would be a second run on the same prompts.
- The prompts are public, so the locked half can be rebuilt from `split.json`. What is locked is the answers and lists.
- The baseline is not priced on the new set yet; that follows the run (`lab/price.py`, then lab/PROTOCOL.md section 3).

**Reproduce.**

```bash
python research/fresh_prompts_20261209/make_split.py
```

The run itself spends money and needs the owner's yes:

```bash
MODAL_PROFILE=ryan10035869 modal run --env main research/fresh_prompts_20261209/collect_modal.py --limit 4
```

```bash
MODAL_PROFILE=ryan10035869 modal run --env main research/fresh_prompts_20261209/collect_modal.py
```
