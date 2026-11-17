# Text quality of EAGLE-3 typical acceptance — 2026-11-17

Typical acceptance is lossy, so its output has to be scored. This judges the saved
EAGLE-3 typical runs of `run_logs/eagle3_search_20261103` against plain greedy decoding
with FastChat's MT-Bench single-answer judge.

## Result

On 64 first-turn MT-Bench questions, typical acceptance scores within the noise of plain
greedy decoding: **−0.17** (64 rows) and **+0.11** (32 rows) on a 1–10 scale, both with
95% intervals of about ±0.5. The control, greedy EAGLE-3 against plain greedy, moves
+0.04 with the same ±0.5 spread, so ±0.5 is how much the score moves when only the wording
changes.

| configuration | compared with | questions | identical text | mean difference | 95% interval |
|---|---|---:|---:|---:|---|
| BF16 EAGLE-3 greedy, 64 rows d7 (control) | BF16 plain greedy | 48 | 14 | +0.04 | −0.46 to +0.54 |
| BF16 EAGLE-3 typical, 64 rows d7 | BF16 plain greedy | 64 | 1 | −0.17 | −0.69 to +0.36 |
| BF16 EAGLE-3 typical, 32 rows d7 | BF16 plain greedy | 64 | 2 | +0.11 | −0.36 to +0.58 |
| NF4/INT6 plain greedy | BF16 plain greedy | 16 | 0 | −0.31 | −0.94 to +0.19 |
| NF4/INT6 EAGLE-3 typical, 64 rows d7 | NF4/INT6 plain greedy | 16 | 1 | −0.25 | −0.75 to +0.19 |
| NF4/INT6 EAGLE-3 typical, 32 rows d7 | NF4/INT6 plain greedy | 16 | 0 | −0.31 | −1.44 to +0.56 |

Mean scores: BF16 plain 6.62, typical 6.45 (64 rows) and 6.73 (32 rows); NF4/INT6 plain
6.81, typical 6.56 and 6.50 (16 questions). Full tables are in `summary.md`.

What this supports: no quality loss from typical acceptance is detectable at this sample
size. What it does not: a loss smaller than about 0.7 points is not ruled out.

**One signal to check.** On the eight coding questions, typical acceptance scores lower
than plain greedy: −1.9 at 64 rows (interval −3.4 to −0.5) and −1.1 at 32 rows (−2.5 to
0.0). Coding is one of eight categories examined and has eight questions, so this may be
chance, but it is the only category where the interval excludes zero. Reasoning moves the
other way (+1.0, +1.5) with intervals that include zero.

**NF4/INT6 target quality.** The NF4/INT6 target itself scores −0.31 against BF16 on 16
questions, with an interval that includes zero. This is the first quality number for the
quantized target in the repo; 16 questions is too few to settle it.

## Setup

- **Outputs judged:** Llama-3.1-8B-Instruct, EAGLE-3 typical (T=0.7, ε=0.09, α=0.3) at
  N64 D7 K10 and N32 D7 K4, live A100 runs, EAGLE's system prompt. BF16 on questions
  x1–x6 (48) plus x7, x8 (16); NF4/INT6 on x7, x8 only.
- **Answers:** first turns only, cut to the first 256 tokens (many end mid-sentence, the
  same for every configuration).
- **Judge:** FastChat `single-v1` / `single-math-v1` prompts with GPT-4 reference answers
  for math, reasoning and coding; temperature 0; one pass. Judge model
  `gpt-4o-2024-08-06`, because `gpt-4` has been retired by OpenAI.
- **Statistics:** paired by question; bootstrap 95% intervals over questions (10,000
  resamples).
- **Cost:** 288 judge calls, about $1.30.

## Limits

- Not comparable with the August Medusa judgments (judge `gpt-4`, two turns, Vicuna-7B)
  or with published MT-Bench scores.
- First turns and 256 tokens only; a quality difference that shows up later in an answer
  is not measured.
- One judge, one pass. Judge noise is part of the ±0.5.
- NF4/INT6 rows have 16 questions (2 per category).

## Files

- `answers/*.jsonl`: decoded answers in FastChat format (source run recorded per row).
- `judgments_gpt-4o-2024-08-06.jsonl`: every prompt, judgment and score.
- `summary.md`, `summary.json`.
- `fig_quality_overview.png`: judge score against modeled Sphinx speedup for every judged
  configuration, and the per-category change under typical acceptance.
- `fig_quality_paired.png`: the six paired differences with their intervals.
- `judge.log`: the judge run's console output.

## Reproduce

```bash
python tools/judge_typical_turn1.py stage
~/Desktop/FastChat/.venv/bin/python tools/judge_typical_turn1.py judge --judge-model gpt-4o-2024-08-06
python tools/judge_typical_turn1.py summarize --judge-model gpt-4o-2024-08-06
```

`judge` needs `OPENAI_API_KEY`, sends the questions and answers to the OpenAI API, and
skips anything already in the judgments file.
