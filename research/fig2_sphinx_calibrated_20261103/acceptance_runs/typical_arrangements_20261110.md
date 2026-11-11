# Best tree arrangements under typical acceptance (2026-11-10)

Question: with typical acceptance on, which tree shape (nodes N incl. root,
depth D, top-K) gives the most tokens per round, and which gives the most
throughput once each round is priced with the compiled Sphinx costs?

Everything here is EAGLE-3 on Llama-3.1-8B-Instruct, live packed-tree
verification on a Modal A100-80GB (workspace `ryan10035869`).  Typical rule:
Medusa's, temperature 0.7, threshold 0.09, alpha 0.3, root token kept at the
target's argmax (`tools/eagle3_search.py --typical 0.7,0.09,0.3`).  The run is
deterministic.  Outputs: [`../out_typical/`](../out_typical/)
(`arrangements.md` / `.csv` for the screen, `validation/`, `nf4_live/`,
figures H, I, J).  Scripts: `make_typical_sweep.py`, `typical_arrangements.py`,
`plot_typical_sweep.py`.  This note supersedes the 16-question probe in
`typical_probe_20261110.md`: the screen contains that probe's 16 questions and
reproduces its answers token for token.  An independent recomputation from the
raw JSONs reproduced every table below; its corrections to the prose are
applied here (review, 2026-11-10).

## Design

* **Screen:** 47 typical shapes and 6 greedy controls on 48 MT-Bench first
  turns (six per category), 256-token cap.  A hand-picked 38 of the 53
  grid points N in {16, 32, 64} x D in {5, 7, 9, 11} x K in {2, 3, 4, 6, 10}
  whose drafter pool (K + D*K*K) holds N-1 nodes (depth 5 at one K only for
  N = 16 and 32; no K = 6 or 10 at N = 16); three K=1 chains (N = D+2); N = 96
  at D 7 and 9 and N = 128 at D 9, K=10 only; three "spine" trees (the deepest
  beam path is reserved, the rest filled by score).  Greedy was run at only 6
  shapes (4 on held-out), so "best greedy" below means best of those.
* **Validation:** shapes fixed in `typical_validation_plan.json` before any
  held-out run, with 42 of the 47 screen shapes in (the last five were
  16-node shapes and lead no line): one screen winner per hardware line, the
  official default, the shape with the most tokens per round overall
  (N96_D9_K10) and the best at 64 nodes (the depth-9 spine), plus greedy
  controls at the
  same shapes and at greedy's own best shapes.  32 held-out questions (the
  other four per category), 512-token cap.
* **Quantised control:** NF4/INT6 target and INT6 drafter, live, greedy and
  typical at the two winning shapes, 16 held-out questions, 256-token cap.
* **Pricing:** round_ms = target(N) + D x frontier(K) + carry, at 64 GB/s
  DRAM, from one-layer compiles extrapolated to 32 layers.  Target cost is
  taken at compiled N; only the three chains are interpolated, on flat spans.
  BF16 and INT8 have no width-1 frontier compile, so chains are over-priced
  on those lines.  Seven NF4 drafter costs were compiled for this (`../runs_typical/`):
  a width-1 frontier pass on 64x64 (3.63 ms against 6.38 ms at width 4: a
  chain's pass runs on the vector unit) and the frontier and carry on the
  64x128 and 64x256 arrays (3.6-3.8 and 4.0-4.1 ms against 6.4-6.5 and 6.2).
  INT8 64x128 still borrows the 64x64 INT8 drafter.  Acceptance is measured on
  BF16 and applied unchanged to every line.
* **Statistics:** pooled tokens per round; 95% bootstrap over questions; shapes
  compared by paired bootstrap against the best shape on a line, and a shape
  whose interval reaches 1.0 is reported as tied ("plateau").

## Result 1: tokens per round

| shape | tokens/round (screen) | vs N64_D5_K10 |
|---|---:|---|
| N96_D9_K10 | 7.69 | 1.28 [1.23, 1.32] |
| N128_D9_K10 | 7.63 | 1.27 [1.22, 1.31] |
| N64_D9_K10 spine | 7.27 | 1.21 [1.17, 1.24] |
| N64_D11_K10 | 7.26 | 1.21 [1.16, 1.25] |
| N64_D9_K10 | 7.18 | 1.19 [1.15, 1.23] |
| N64_D7_K10 | 6.89 | 1.14 |
| N64_D5_K10 (official default) | 6.02 | reference |
| N32_D7_K4 | 6.37 | |
| N16_D7_K4 | 5.79 | |
| chains N8_D6 / N10_D8 / N12_D10 (K=1) | 4.76 / 4.83 / 5.07 | |

Depth is what buys tokens (5 -> 7 -> 9 at 64 nodes: 6.02 -> 6.89 -> 7.18) and
it saturates by depth 11.  Going from 64 to 96 nodes at depth 9 adds 7%
(1.07 [1.04, 1.10]; only 3% at depth 7) and 128 nodes add nothing more
(0.99 [0.95, 1.03]).  Top-K barely matters from K=4 up: at 64 nodes and
depth 7, K = 4 / 6 / 10 give 6.83 / 6.87 / 6.89.  K=3 and K=2 lose a few
percent.  Chains are about 30% below the best 64-node trees and 14-19% below
a 16-node tree of the same depth.  The spine variant is not separable from
the plain tree at any of the three shapes tried (+1.3%, +0.1%, -0.6%).

## Result 2: throughput (screen, modelled)

| hardware line | best typical shape | tok/s | x BF16 sequential | x same-line sequential | best greedy control | typical / greedy | plateau (not separable from the best) |
|---|---|---:|---:|---:|---|---:|---|
| BF16 64x64 | N64_D7_K10 | 17.8 | 4.65 | 4.65 | N64_D7_K10, 15.0 | 1.19 | N64 at D7 (K 4/6/10) and D9 (K 4/6/10, spine) |
| INT8 64x64 | N64_D7_K10 | 30.9 | 8.09 | 4.34 | N64_D7_K10, 26.1 | 1.19 | the same, plus N32 at D7 (K 4/6/10) and N32_D9_K6 |
| NF4 64x64 | N64_D7_K10 | 33.6 | 8.79 | 2.61 | N64_D7_K10, 28.3 | 1.19 | N64 at D7 and D9, plus N32_D7_K4 |
| INT8 64x128 | N64_D7_K10 | 31.3 | 8.18 | 4.40 | N64_D7_K10, 26.4 | 1.19 | 13 shapes: N64 and N32 at D7-D9, N96_D9_K10 |
| NF4 64x128 | N32_D7_K4 | 54.9 | 14.4 | 4.20 | N32_D5_K10, 45.8 | 1.20 | N32 at D7 (K 3/4/6/10), N32_D9_K6 (+spine) |
| NF4 64x256 | N32_D7_K4 | 52.0 | 13.6 | 4.31 | N32_D5_K10, 43.3 | 1.20 | the same six |

"x BF16 sequential" compounds quantisation and array size with speculation;
"x same-line sequential" divides by one-token decode on the same hardware
(BF16 3.82, INT8 7.12, NF4 64x64 12.88, NF4 64x128 13.07 tok/s) and is the
gain from speculation alone.  So 8.79x on NF4 64x64 is 3.37x from
quantisation times 2.61x from speculation.

The throughput optimum is two levels deeper than the official depth 5 and is
flat from depth 7 to 9.  At 64 nodes on the 64x64 lines depth 11 loses 4-5%
against depth 9 and 6-7% against depth 7.  The 96- and 128-node trees lose
21-37% on NF4 64x64 and 16-35% on INT8 64x64, because the quantised target
leaves its cost shelf at 64 rows; on BF16 64x64 they lose only 4-12% (the
BF16 target rises 13% from 64 to 96 rows, the NF4 target 47%).  On the
iso-area NF4 arrays a cheap verification pass moves the optimum to 32 nodes.
Chains never win: even with their cheaper drafter pass they reach 28-29 tok/s
on NF4 64x64 against 33.6.

## Result 3: held-out validation (32 questions, 512-token cap)

| | tokens/round typical | greedy, same shape | ratio (paired 95%) |
|---|---:|---:|---|
| N64_D7_K10 | 6.79 | 5.63 | 1.21 [1.16, 1.25] |
| N32_D7_K4 | 6.31 | 5.19 | 1.22 [1.17, 1.26] |
| N64_D5_K10 | 5.99 | 5.19 | 1.15 [1.12, 1.19] |
| N64_D9_K10 spine | 7.13 | - | |
| N96_D9_K10 | 7.47 | - | |

| hardware line | pre-chosen typical shape | tok/s | x BF16 sequential | x same-line sequential | best greedy control | typical / greedy |
|---|---|---:|---:|---:|---|---:|
| BF16 64x64 | N64_D7_K10 | 17.5 | 4.58 | 4.58 | N64_D7_K10, 14.5 | 1.21 |
| INT8 64x64 | N64_D7_K10 | 30.5 | 7.97 | 4.28 | N32_D5_K10, 25.4 | 1.20 |
| NF4 64x64 | N64_D7_K10 | 33.1 | 8.67 | 2.57 | N64_D7_K10, 27.5 | 1.21 |
| INT8 64x128 | N64_D7_K10 | 30.8 | 8.07 | 4.33 | N32_D5_K10, 25.9 | 1.19 |
| NF4 64x128 | N32_D7_K4 | 54.4 | 14.2 | 4.16 | N32_D5_K10, 45.2 | 1.20 |
| NF4 64x256 | N32_D7_K4 | 51.5 | 13.5 | 4.27 | N32_D5_K10, 42.8 | 1.21 |

The screen's winners hold on unseen questions with the same margins: about
1.2x over the best of the greedy shapes tried on every line.  On NF4 64x128 /
64x256 the 32-node tree beats the 64-node ones outright with BF16 acceptance
(0.95 [0.92, 0.98]); on the 64x64 lines N64_D7_K10, the depth-9 spine and
N32_D7_K4 are tied, and on INT8 64x128 the 32-node shape edges ahead (30.9
against 30.8, tied).  Mean answer length did not change (352 tokens typical
against 349 greedy at N64_D7_K10, a third of answers at the 512 cap), but the
answers are different text: none of the 32 is token-identical to its greedy
answer and 22 change length, by up to 208 tokens.  Live greedy is not a
fixed reference either: two greedy runs at different shapes differ by about
20 tokens per answer, against about 48 between typical and greedy.

## Result 4: NF4/INT6 live (16 held-out questions, 256-token cap)

| shape | greedy | typical | ratio (paired 95%) |
|---|---:|---:|---|
| N64_D7_K10 | 4.83 | 6.30 | 1.30 [1.21, 1.40] |
| N32_D7_K4 | 4.46 | 5.65 | 1.27 [1.16, 1.38] |

With the target and drafter quantised, typical acceptance gains 1.27-1.30x
over greedy.  BF16 on the same 16 questions and the same cap gains 1.24x, so
the difference from BF16 is not resolved (ratio of the two gains 1.03-1.06,
intervals include 1).  On that matched basis NF4 typical accepts 6-9% fewer
tokens per round than BF16 (greedy 10-12% fewer).

Priced with this measured NF4 acceptance instead of BF16 acceptance:

| hardware line | shape | tok/s | x BF16 sequential | x same-line sequential |
|---|---|---:|---:|---:|
| NF4 64x64 | N64_D7_K10 | 30.7 | 8.04 | 2.38 |
| NF4 64x128 | N32_D7_K4 | 48.8 | 12.8 | 3.73 |
| NF4 64x128 | N64_D7_K10 | 47.9 | 12.5 | 3.67 |
| NF4 64x256 | N32_D7_K4 | 46.2 | 12.1 | 3.83 |

With 16 questions the 32- against 64-node choice on the iso-area lines is a
tie (N64 / N32 = 0.98 [0.93, 1.04]).  That is mostly sample size: BF16
acceptance on the same 16 questions does not separate them either (0.96
[0.92, 1.01]).  The 32-node tree stays ahead on the point estimate.  Only
depth 7 was run under NF4, so the depth optimum with quantised acceptance is
untested.  This is the naive quantised tree verifier: greedy live matched the
quantised sequential baseline in 0 of 16 answers.

## Quality proxies (no judge model was run)

* 6.8-9.1% of emitted tokens are not the target's argmax (screen); 6.1-8.1%
  held-out; 9.1-9.7% NF4 live (8.8-8.9% for BF16 on the same questions and
  cap).  The share grows with depth: 6.8 / 7.5 / 8.2% at depth 5 / 7 / 9 for
  64 nodes, K=10.  It is lowest on coding, math and extraction (4-5%) and
  highest on roleplay, writing and humanities (8-12%).
* Their median target probability at temperature 1 is 0.24-0.26.  Outside the
  target's top five: 0.5-1.6% of them on the screen, 0.3-1.4% held-out, 1.9%
  NF4 live.  Exact BF16 logit ties with the argmax: 4-8% screen, 4-6%
  held-out.
* Mean target log-probability of the drafted tokens that were emitted: -0.23
  to -0.27 under typical on the screen (-0.22 to -0.24 held-out, -0.30 NF4
  live) against -0.14 to -0.18 under greedy (-0.21 NF4 live).
* A stop token was accepted as a non-argmax token 8 times across the 54
  typical runs: 6 in the screen (0.27% of answers), 1 held-out, 1 NF4 live.
* Typical waives 22-38% of greedy's contested stops on greedy's own path
  (23-29% at 64 nodes, K=10).  In the rounds that got longer than greedy
  would have, the share of extra tokens that comes from switching to another
  branch rises with tree size: 29-44% at 16 nodes, 36-58% at 32, 51-70% at
  64, 66-74% at 96-128.  This direct measurement replaces the probe note's
  25-30% lower bound.

## Caveats

* **Lossy and still unjudged.**  The proxies say the relaxed tokens are
  high-probability alternatives, not that the answers are as good.  The
  judged Medusa result does not transfer (that decoder samples the root).
* **Costs are modelled, and the NF4 lines are 7-10% high.**  Results 2 and 3
  apply BF16 acceptance to every line.  With measured NF4 acceptance the NF4
  figures drop by 7-10% (12.8x instead of 14.2x on NF4 64x128; 8.0x instead
  of 8.7x on NF4 64x64; see Result 4).  INT8 was not measured under typical;
  under greedy its acceptance matched BF16.
* **Live BF16 greedy is not bit-identical to sequential decoding** (3-9 of 32
  held-out answers match token for token at 512 tokens), so the greedy
  controls are lossless only up to BF16 near-ties.
* **Plateaus, not points.**  With 48 questions two typical shapes must differ
  by about 3% to separate; depth 7 against depth 9 at 64 nodes is not
  resolved.
* **Greedy was searched less than typical** (6 shapes against 47), though
  its optimum is bracketed on the 64x64 lines (64 nodes at depth 5 / 7 / 9).
  Depths 6 and 8 were not run for either rule.
* Controller work (tree construction, top-N selection) is costed at zero and
  grows with pool size; INT8 64x128 borrows a 64x64 drafter.

## Spend

Modal A100-80GB, 2026-11-10.  Modal's billing report (`modal billing report`)
shows $6.78 for the day across 15 apps, which includes the first typical
probe ($0.35): about $6.4 for this sweep.  The per-stage `run_metadata.json`
files add up to less (screen $2.60, smoke $0.05, validation $0.73, NF4
control $0.92) because a stage's metadata covers only its last run, and the
third screen stage was rerun in pieces after the laptop's network dropped.
