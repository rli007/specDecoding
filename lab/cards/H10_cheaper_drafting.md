---
id: H10
title: Cheaper drafting: the 16% of a round that is not verification
thread: drafting
serves: lossless-gain
status: idea
rank: 10
updated: 2026-12-01
next: Bound how often forecast rows could supply the next round on the correct prefix. Compare that coverage and yield to paying for ordinary DFlash at the same width.
prior_art: tidar, in-call-kv-repair, glimpse, dflash
---

On the reference system drafting is 31.5 ms of a 194.8 ms round; free drafting would give 4.01x from 3.36x
(CLAIMS.md section F). A 32k draft vocabulary was tried and lost more acceptance than it saved
(CLAIMS.md section C).

## Can some verifier rows supply the next draft?

One candidate would preselect a few possible next roots before the current target call. Forecast rows would
see their guessed prefix through an ancestor mask and share the verifier's frozen target matrices. A small
trained readout would propose the next block from each forecast. Reuse a forecast only when its parent
path **and** correction token match the actual commit. Otherwise pay for DFlash. The forecast is a proposal
and subsequent tokens still require normal target verification. TiDAR already co-schedules forecasting and
verification with a jointly trained model. This variant must justify the restriction to a frozen target.
The earlier [spare-row](../../research2/specmquant_20260929/experiments/spare_rows/README.md) and
[future-feature](../../research2/specmquant_20260929/experiments/future_features/README.md) failures are controls.

### What the extra rows must earn

Llama-3.1-8B-Instruct, NF4/INT6, 32 GB/s, 64×64, 1K prefix, Voyager `db08440`. The original
16-prompt development replay yielded 4.4247 tokens/round, or 22.714 tokens/s with 24 rows.
For +20% the target rate on these prompts is **27.26 tokens/s**. The full-depth width includes the
root, checks and any forecast rows. Each column grants the indicated share of DFlash cost saved, with
zero cost for the forecast readout or movement. Values are the required committed tokens per round.

| Full-depth rows | Pay for every draft | Avoid half the draft cost | Avoid all draft cost |
|---:|---:|---:|---:|
| 32 | 5.48 | 5.06 | 4.63 |
| 64 | 6.25 | 5.82 | 5.40 |

At 64 rows the target alone costs **197.95 ms**, exceeding today's **194.80 ms** complete 24-row round.
Filling the array and making drafting free would still require a larger yield. A useful first screen
would grant a perfect forecast **only after a correctly guessed root**, using a tree chosen without future
tokens. Compute its optimistic throughput including fallback and lost ordinary branches. Compare tuned
24 rows, ordinary trees at equal width, and repurposed rows at that width. Stop if even this bound misses
the target. If it passes, vary memory bandwidth with the same accepted paths to expose the hardware effect.
The coverage, learned forecast quality and extra work are all unknown.

<!-- checks
hg_y: 4.4247 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> tokens_per_step
22.714 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> tok_s
hg_base: 194.80 = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> step_ms
hg_d: _ = research/fig2_sphinx_calibrated_20261103/runs_bw32/dflash_block_nf4_b13_c5/summary.json :: latency_ms
hg_v32: _ = research/fig2_sphinx_calibrated_20261103/runs_bw32/target_nf4_n32_r256/summary.json :: extrapolated_full_model_ms
hg_v64: 197.95 = research/fig2_sphinx_calibrated_20261103/runs_bw32/target_nf4_n64_r256/summary.json :: extrapolated_full_model_ms
hg_goal: 27.26 = calc :: 1200 * hg_y / hg_base
5.48 = calc :: hg_goal * (hg_v32 + hg_d) / 1000
5.06 = calc :: hg_goal * (hg_v32 + hg_d / 2) / 1000
4.63 = calc :: hg_goal * hg_v32 / 1000
6.25 = calc :: hg_goal * (hg_v64 + hg_d) / 1000
5.82 = calc :: hg_goal * (hg_v64 + hg_d / 2) / 1000
5.40 = calc :: hg_goal * hg_v64 / 1000
-->
