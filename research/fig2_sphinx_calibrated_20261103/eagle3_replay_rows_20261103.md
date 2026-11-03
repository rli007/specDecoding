# EAGLE-3 acceptance at N = 30 / 40 / 50 / 60 by offline CPU tree replay

Written 2026-11-03. Adds the tree sizes SpecMQuant's Figure 2 uses to
`acceptance.csv` without GPU spend. Every new row is an **oracle replay**: the
pinned official EAGLE-3 drafter (`yuhuili/EAGLE3-LLaMA3.1-Instruct-8B`,
EAGLE `cb7e084`) is re-run on CPU over the target features saved by the
September 7 A100 runs, trees are rebuilt at the requested size, and a round
accepts the longest tree path that matches the saved sequential target
stream. No target model runs; nothing here is live tree verification.

## What was run

Two feature bases exist under
`run_logs/eagle3_search_20260907/eagle3_search_20260907/` (gitignored):

| basis | label in CSV | target features | drafter | workload |
|---|---|---|---|---|
| B `bf16_oracle_screen` | `bf16` | BF16 sequential Llama-3.1-8B-Instruct | BF16 | 6 MT-Bench q (81,91,101,111,121,131), 128-token cap, 692 tokens |
| A `quant_final` | `nf4_oracle` | sequential NF4/INT6 Sphinx-mixed target | INT6 (`tools/eagle3_quantization.py`, 9 linears) | 12 MT-Bench q (81..132), 256-token cap, 1,820 tokens |

Depth 5 (five recurrent expansions after the initial prediction) throughout.
Top-K = 10 for every new row: it is the official EAGLE-3 default, the K of
the existing N60 row, and it won K = 6 at every N on both bases (table below),
so the sweep changes one variable. `drafts_per_round` excludes the free root
and `tokens_per_round = drafts_per_round + 1`; `rounds` is the total across
questions. The replay was run free-running (it chooses its own round
boundaries), which is the only meaningful mode when the tree differs from the
recorded one.

## Results (drafts accepted per round, free-run; rounds in parentheses)

| N | B bf16 K=10 | B bf16 K=6 | A nf4_oracle K=10 | A nf4_oracle K=6 |
|---:|---|---|---|---|
| 16/D3/K4 | 2.720 (186, recorded A100) | – | – | – |
| 24/K6 | 3.325 (160) | – | 3.303 (423) | – |
| 28/K6 | 3.325 (160) | – | 3.375 (416) | – |
| 30 | **3.465** (155) | 3.352 (159) | **3.396** (414) | 3.375 (416) |
| 40 | **3.553** (152) | 3.494 (154) | **3.550** (400) | 3.494 (405) |
| 50 | **3.707** (147) | 3.583 (151) | **3.631** (393) | 3.573 (398) |
| 60 | **3.772** (145) | 3.676 (148) | **3.703** (387) | 3.643 (392) |

Bold entries and the BF16 N24 row are in `acceptance.csv`. A-basis N24/N28
free-run calibration: 3.303 (423 rounds) and 3.375 (416) against recorded 3.292
(424) and 3.375 (416); the A-basis N24/N28 rows in the CSV are the recorded A100
values, not these replays.

## Fidelity

* **BF16 basis is near-exact.** Replaying the recorded N24/K6 and N60/K10
  trees at the recorded round boundaries reproduces the accepted length in
  156/160 and 141/145 rounds (97.5 % / 97.2 %). Free-running at the recorded
  configs gives identical round totals (N24 160, N32 155, N60 145) and
  identical acceptance to the A100 run.
* **Quantized basis carries about 3 % uncertainty.** Fixed-boundary fidelity
  measured 2026-10-14 was 87.5 % of 1,218 rounds (CPU BF16 numerics amplified
  by INT6 code flips and log-prob ties). Free-running, N24 and N28 reproduce
  the recorded totals (423 vs 424, 416 vs 416 rounds) but N60 needs 387
  rounds instead of 378, i.e. 3.703 vs the recorded 3.815 drafts/round
  (-2.9 %). Read the A-basis N30/40/50 rows as the trend, with that error bar.
* **Oracle versus live, BF16.** The same six questions were also run with
  live BF16 tree verification (`bf16_screen`): N24 3.517 (151 rounds, 682
  tokens: one answer diverged from the sequential stream), N32 3.494 vs
  oracle 3.465, N60 3.839 vs oracle 3.772. The oracle is the conservative
  side by 1-6 %.
* The usual oracle caveat applies to every quantized-target row: the real
  quantized tree verifier diverged from sequential decoding in all six
  October checks, so these are tuning numbers, not a demonstrated lossless
  decoder.

## Labels after the 2026-11-03 curation

The three rows that were labelled `bf16` at N60/N24/N28 (3.815 / 3.292 /
3.375; 378 / 424 / 416 rounds) are the `quant_final` A100 oracle replays:
quantized target features **and** an INT6 drafter, 12 questions, 1,820
tokens. That is basis A, not BF16 live verification (the old note's "20
MT-Bench questions" matches the historical official FP16 run, whose EAGLE-3
acceptance is 4.129). The campaign session relabelled them the same day:
N24 and N28 are now `nf4_oracle`, N60 is `nf4_oracle_a100`, the 602-token
tuning-subset rows are `nf4_oracle_6q`, and the old N16 `bf16` row (a BF16
drafter on quantized features, `bf16_draft_check`) is
`bf16_drafter_on_quant_features`. `analyze.py` plots only `bf16` and
`nf4_oracle` and keeps the first row per method/N/depth/width, so the lines
are: `bf16` = basis B CPU replay at N24/30/40/50/60; `nf4_oracle` = A100
values at N24/N28 and CPU replays at N30/40/50/60. The A100 N60 value (3.815)
stays as a reference row and sits 3 % above the plotted CPU N60 replay.

Two further points exist but are not in the CSV: the BF16-basis N28/K6
replay (3.325, 160 rounds, `B_N28_D5_K6`) and the recorded A100 BF16 oracle
value at N16/D3/K4 (2.720, 186 rounds,
`bf16_oracle_screen/N16_D3_K4.json`). `test_analyze.py` now uses a synthetic
acceptance table, so it no longer depends on this file.

## Exact commands

`tools/eagle3_tree_replay.py` gained `--nodes/--depth/--width` overrides
today (uncommitted at the time of writing); they require `--free-run`. The
Instruct `embed_tokens` must already be at
`scratch/eagle3_tree_replay/llama31_8b_instruct_embed_tokens.safetensors`
(`python tools/eagle3_tree_replay.py fetch-embed`, gated HF login).

```bash
T=run_logs/eagle3_search_20260907/eagle3_search_20260907; O=run_logs/eagle3_tree_replay_20261103
# basis B (bf16): fidelity at recorded boundaries, then free-run calibration and the sweep
python -B tools/eagle3_tree_replay.py replay --trace $T/bf16_oracle_screen/N24_D5_K6.json  --output $O/B_fixed_N24_D5_K6
python -B tools/eagle3_tree_replay.py replay --trace $T/bf16_oracle_screen/N60_D5_K10.json --output $O/B_fixed_N60_D5_K10
python -B tools/eagle3_tree_replay.py replay --trace $T/bf16_oracle_screen/N24_D5_K6.json  --output $O/B_calib_N24_D5_K6 --free-run
python -B tools/eagle3_tree_replay.py replay --trace $T/bf16_oracle_screen/N60_D5_K10.json --output $O/B_N60_D5_K10 --free-run
for n in 30 40 50; do python -B tools/eagle3_tree_replay.py replay --trace $T/bf16_oracle_screen/N60_D5_K10.json --output $O/B_N${n}_D5_K10 --free-run --nodes $n --depth 5 --width 10; done
python -B tools/eagle3_tree_replay.py replay --trace $T/bf16_oracle_screen/N24_D5_K6.json  --output $O/B_N28_D5_K6 --free-run --nodes 28 --depth 5 --width 6
# basis A (quantized): same pattern on quant_final
python -B tools/eagle3_tree_replay.py replay --trace $T/quant_final/N24_D5_K6.json  --output $O/A_calib_N24_D5_K6 --free-run
python -B tools/eagle3_tree_replay.py replay --trace $T/quant_final/N60_D5_K10.json --output $O/A_N60_D5_K10 --free-run
for n in 30 40 50; do python -B tools/eagle3_tree_replay.py replay --trace $T/quant_final/N60_D5_K10.json --output $O/A_N${n}_D5_K10 --free-run --nodes $n --depth 5 --width 10; done
```

(The K = 6 alternates are the same commands with `--width 6`.) Each run
prints `TOTAL {...}`; `drafts_per_round = (appended - rounds) / rounds`.
About 0.2 s per round on a 14-core M-series laptop, 20 s per question
including model load; the whole matrix of 23 runs took 16 minutes. Outputs
(`summary.json` plus per-question `q<id>.json` with every round's candidate
pool, selected tree and accepted path) are under
`run_logs/eagle3_tree_replay_20261103/`, which is gitignored; the totals
above are the durable record.

## Relabeling applied 2026-11-03 (same day, parent session)

The warning above was acted on. Labels now say which basis each row is, and
`analyze.py` (first row per method/N/depth/width that carries the wanted
label) draws each line from one basis:

| line | label plotted | rows used |
|---|---|---|
| BF16 | `bf16` | basis B CPU replays at N = 24, 30, 40, 50, 60 (6 q, 692 tokens) |
| quantized | `nf4_oracle` | basis A: A100 replays at N = 24, 28; CPU replays at N = 30, 40, 50, 60 (12 q, 1,820 tokens) |

Kept as records but not plotted: the A100 N60 anchor (`nf4_oracle_a100`,
3.815; the CPU row 3.703 is plotted so N30-60 share one replay path), the
6-question tuning-subset rows (`nf4_oracle_6q`), and the BF16-drafter-on-
quantized-features check (`bf16_drafter_on_quant_features`). The N28 point
now sits on the quantized line only; the BF16 line has no N28 row. The
pre-relabel file is recoverable from git history (the row values were not
changed, only `acceptance_precision` and `note`).
