# Fresh prompts: sources, split and collection (2026-12-09 and 12-10, card H02)

Every result so far was tuned or scored on the same 80 MT-Bench first turns. This folder fixes a new prompt set before
anything was generated on it, and records the collection. **Collected on 2026-12-10.** The data is on the Modal volume
`specdecoding-results`; no answer or draft list of either half has been downloaded.

| File | What it is |
|---|---|
| `split.json` | The set: 160 prompts, their sources and rows, and which half each is in. Written by `make_split.py` |
| `make_split.py` | Writes `split.json` from a fixed seed. No model, no download |
| `vicuna_bench_question.jsonl` | The 80 Vicuna-bench questions, copied from FastChat (Apache-2.0) |
| `collect_modal.py` | The Modal run that collects answers and draft lists. Ran on 2026-12-10 |
| `collect.json` | What the run produced: prompts and answer tokens by source and half |
| `resolved.json` | Each prompt's id, source, row, half, length and a hash of its text. No prompt text and no answers |
| `spend.json` | What the smoke test and the run cost, by the repo's rate |

## Summary

**Question.** Which prompts should test results that were tuned on the 80 MT-Bench first turns, and what does collecting
them cost?

**Answer.** 160 prompts in two halves of 80. The `open` half may be downloaded and tuned on; it replaces the worn 80. The
`locked` half stays on the Modal volume and is scored once per card, by a Modal job. Collecting both was projected at
about 57 minutes and about $2.80, with a two-hour timeout that caps the cost at $5.89. It took 43 minutes and about $2.13,
plus $0.17 for the smoke test: 160 prompts and 22401 answer positions, with the target's own top 32 saved at each.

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

| Collected | Open prompts | Open answer tokens | Locked prompts | Locked answer tokens |
|---|---:|---:|---:|---:|
| Vicuna bench | 37 | 5844 | 38 | 6080 |
| HumanEval | 14 | 2240 | 14 | 2234 |
| SVAMP | 14 | 1417 | 14 | 1285 |
| CNN/DailyMail | 15 | 1673 | 14 | 1628 |
| All | 80 | 11174 | 80 | 11227 |

SVAMP and CNN/DailyMail answers end before 160 tokens (about 100 and 115 on average), so those sources weigh less in a
pooled tokens-per-second figure than their share of prompts.

<!-- checks
22401 = research/fresh_prompts_20261209/collect.json :: positions
secs: _ = research/fresh_prompts_20261209/collect.json :: tool_seconds
43 = calc :: secs / 60
$2.13 = research/fresh_prompts_20261209/spend.json :: jobs[stage=fresh_sphinx_topk_20261209].estimated_usd
$0.17 = research/fresh_prompts_20261209/spend.json :: jobs[stage=fresh_sphinx_topk_20261209_smoke].estimated_usd
a: 5844 = research/fresh_prompts_20261209/collect.json :: by_source_and_half["vicuna_bench, open"].tokens
b: 2240 = research/fresh_prompts_20261209/collect.json :: by_source_and_half["humaneval, open"].tokens
c: 1417 = research/fresh_prompts_20261209/collect.json :: by_source_and_half["svamp, open"].tokens
d: 1673 = research/fresh_prompts_20261209/collect.json :: by_source_and_half["cnn_dailymail, open"].tokens
11174 = calc :: a + b + c + d
e: 6080 = research/fresh_prompts_20261209/collect.json :: by_source_and_half["vicuna_bench, locked"].tokens
f: 2234 = research/fresh_prompts_20261209/collect.json :: by_source_and_half["humaneval, locked"].tokens
g: 1285 = research/fresh_prompts_20261209/collect.json :: by_source_and_half["svamp, locked"].tokens
h: 1628 = research/fresh_prompts_20261209/collect.json :: by_source_and_half["cnn_dailymail, locked"].tokens
11227 = calc :: e + f + g + h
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

- On the volume the draft lists of both halves sit in one file (`topk.pt`), beside one file a prompt (`topk_parts/`). To use
  the open half, download the open prompts' files only, or have a Modal job write an open-only file. Never `topk.pt`.
- Nothing has read the collected lists yet beyond counting tokens: no tree has been built on them.
- The costs are wall time at the repo's rate, not the bill; the Modal dashboard has that.
- Vicuna bench has the same authors as MT-Bench. Whether Llama 3.1 8B or Llama 3.2 1B saw any of these public sets in
  training cannot be checked.
- SVAMP is the same kind of task as GSM8K, whose training split is a fifth of the text behind the word-pair table. Report
  results by source as well as pooled.
- Answers stop at 160 tokens: enough for lossless speed, not for checking code or a final number. Longer answers for the
  lossy curve are not in this run; they would be a second run on the same prompts.
- The prompts are public, so the locked half can be rebuilt from `split.json`. What is locked is the answers and lists.
- The baseline is priced (2026-12-10): today's 24-row decoder commits 4.651 tokens per round on the locked half and 4.576 on
  the open half (`../tree_picker_20261209/fresh_look_H39.json`; lab/PROTOCOL.md section 3). Card H39 has taken its one look.

<!-- checks
4.651 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.today.tokens_per_round
4.576 = research/tree_picker_20261209/fresh_look_H39.json :: groups.open.today.tokens_per_round
-->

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
