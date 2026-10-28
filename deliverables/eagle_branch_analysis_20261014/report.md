# EAGLE-3 branch attribution, waste, and budget

Offline CPU replay of the three quantized EAGLE-3 trees · October 14, 2026

**Most accepted drafts are the drafter’s top-1 choice, but the branches matter.** In the selected 24 / 5 / 6 tree, **81%** of accepted tokens are the top-1 child of their parent. Still, **36%** sit at or below a non-top-1 node: a single top-1 chain at the same prefixes would not have emitted them. Given that the path reached a depth, the drafter’s top-1 matches the reference **66–70%** of the time at every depth, and the reference is somewhere in its top six **90–96%** of the time.

**Most unused verification is under parents that were already wrong.** At 24 / 5 / 6, 19.7 of 23 verified draft nodes per round are not emitted. **67%** of those hang under a rejected parent; 25% are siblings of an accepted node. The commonest stop is a budget cut (**38%** of rounds): the drafter proposed the next token, but it scored below the 23-node cutoff.

**BF16 rounding rarely decides the accepted path, but often decides the tree edge.** 21% of rounds have an exact score tie at the selection cutoff. The accepted leaf is within two BF16 ULPs of being dropped in only **10 of 376** rounds. Rounds that do contain a near-tie decision miss the recorded A100 length **74%** of the time, versus 9% otherwise.

**The budget what-ifs support keeping 24–28 positions.** Re-selecting each round’s own pool, 24 → 20 positions loses 0.12 drafts/round and **−1.3%** modeled throughput (question bootstrap −2.5 to −0.2%). On the 28-position pools, 28 → 24 costs −0.5%. The wider K=10 pool peaks at N′=32. At a matched 24 positions, it accepts about as much as K=6 while costing more to draft and select.

**How to read this.** Each round’s pool holds the `K + D·K²` candidates the drafter scored; `N − 1` of them are verified. *Rank* is a node’s position among the K children of its parent, by drafter log-prob (rank 1 = top-1). *Accepted* counts draft tokens only; each round also emits one target root. Depth 1–6 is the draft token position. All numbers are aggregates; per-node values come from an approximate replay.

**Caveats that bound every number here**

- **Oracle acceptance.** “Accepted” means the longest tree path matching a saved *sequential* quantized-target token stream. It is not actual tree verification. All six saved quantized tree-verification checks diverged from sequential decoding (Oct 13 report).
- **CPU replay fidelity.** The drafter was rerun on CPU over the saved target features at the recorded round boundaries. **1066 / 1218 rounds (87.5%)** reproduce the recorded A100 accepted length. Total emitted tokens are 1,819 / 1,839 / 1,810 versus the recorded 1,820 for 24 / 28 / 60 positions. Mismatches fall in both directions.
- **Quantized drafter only.** NF4 weights with INT6 activations, as in the run; BF16-drafter trees were not replayed.
- **Small workload.** Twelve first-turn MT-Bench questions, two per category, 256-token cap.

**1. Which branches produce the accepted tokens**

![Drafter top-1 accuracy by depth, rank of accepted nodes, and share of accepted tokens on side branches](figures/01_rank_attribution.png)

| Rank attribution | 60 / 5 / 10 | 24 / 5 / 6 | 28 / 5 / 6 |
| --- | --- | --- | --- |
| Accepted drafts / round (CPU replay) | 3.788 | 3.290 | 3.421 |
| Accepted tokens that are their parent’s top-1 child | 77.3% | 81.4% | 80.3% |
| Accepted tokens at or below a non-top-1 node | 44.1% | 36.3% | 38.5% |
| Accepting rounds whose first draft was not top-1 | 94 / 351 (27%) | 81 / 376 (22%) | 78 / 372 (21%) |
| Drafter top-1 = reference, depths 1–6 | 63–72% | 66–70% | 66–71% |
| Reference anywhere in drafter top-K, depths 1–6 | 93–97% | 90–96% | 90–96% |

The drafter’s conditional accuracy barely decays with depth: once a prefix has matched, the next top-1 is right about **70%** of the time at depth 1 and still 63–69% at depth 6. Acceptance falls with depth mainly because the per-depth hits multiply. Deeper positions are reached more often in easy passages such as code, which may flatter the deep rates somewhat.

Non-top-1 choices near the root carry the most tokens, because everything beneath them is off the spine. At depth 1 of the selected tree, 81 of 376 accepted first drafts came from ranks 2–6. Question 111, round 7 is the clearest case. The drafter put 84% on its first choice, but the reference followed the 13% second choice. That branch then accepted all 6 drafts (ranks 2, 1, 1, 1, 1, 2), where a top-1 chain would have accepted none.

| 24 / 5 / 6 depth | Reached, parent expanded | Top-1 = reference | In top-6 | Accepted | Accepted ranks 1 / 2 / 3 / 4–6 |
| --- | --- | --- | --- | --- | --- |
| 1 | 420 | 70% | 91% | 376 (90%) | 295 / 51 / 12 / 18 |
| 2 | 376 | 70% | 93% | 334 (89%) | 263 / 42 / 18 / 11 |
| 3 | 324 | 68% | 90% | 251 (77%) | 216 / 23 / 8 / 4 |
| 4 | 244 | 66% | 94% | 188 (77%) | 151 / 29 / 5 / 3 |
| 5 | 186 | 70% | 92% | 140 (75%) | 120 / 15 / 2 / 3 |
| 6 | 136 | 69% | 96% | 106 (78%) | 90 / 11 / 3 / 2 |

“In top-6” minus “accepted” is the share lost to the verification budget rather than to the drafter. It is small at depths 1–2 but 13–18 points at depths 3–6. That gap is the space that budget or tree-shape changes can work in.

**2. Where the verified and drafted work goes**

![Fate of verified nodes, fate of frontier rows, and stop reasons for each tree](figures/02_waste_and_stop_reasons.png)

| Per round (share) | 60 / 5 / 10 | 24 / 5 / 6 | 28 / 5 / 6 |
| --- | --- | --- | --- |
| Verified draft nodes | 59.00 | 23.00 | 27.00 |
| Accepted (emitted) | 3.79 | 3.29 | 3.42 |
| Sibling of an accepted node, wrong token | 11.95 (22%) | 5.02 (25%) | 5.66 (24%) |
| At the stopping position, all wrong | 1.83 (3%) | 1.38 (7%) | 1.41 (6%) |
| Under an already-rejected parent | 41.30 (75%) | 13.23 (67%) | 16.42 (70%) |
| Past the end of the reference | 0.14 (0%) | 0.08 (0%) | 0.09 (0%) |
| Frontier rows computed | 50.00 | 30.00 | 30.00 |
| Row never entered the tree | 10.49 (21%) | 10.92 (36%) | 8.81 (29%) |
| Row in tree, no child verified | 11.12 (22%) | 6.53 (22%) | 6.64 (22%) |
| Row’s children verified, none accepted | 25.53 (51%) | 10.15 (34%) | 12.02 (40%) |
| Row produced an accepted child | 2.86 (6%) | 2.40 (8%) | 2.53 (8%) |
| Frontier calls that produced an accepted token | 2.86 (57%) | 2.40 (48%) | 2.53 (51%) |
| Frontier calls that fed nothing into the tree | 0.12 (2%) | 0.45 (9%) | 0.31 (6%) |

Shares in parentheses are of unused verified nodes, of frontier rows, or of frontier calls. Nodes under a rejected parent are insurance that pays only when their parent matches. They are the main cost of a wider tree: 41.3 per round at 60 positions versus 13.2 at 24. Siblings of accepted nodes are the price of hedging at positions the path actually reached.

On the drafter side, 36% of frontier rows at 24 / 5 / 6 never enter the verified tree. Rows are batched, so this costs little: a width-6 frontier call costs about the same as width 1. The expensive unit is the sequential call. **190 of 2,120 calls (9.0%) fed nothing into the tree.** That is the ceiling for any exact early-stop rule on this workload. The Oct 13 probability bound skipped 8 of 700 calls on its tuning workload. Only 48% of calls produced an accepted token.

| Why the accepted path stopped | 60 / 5 / 10 | 24 / 5 / 6 | 28 / 5 / 6 |
| --- | --- | --- | --- |
| Matched to maximum depth (6 drafts) | 125 (33%) | 106 (25%) | 113 (27%) |
| Next token was drafted but cut by N | 111 (29%) | 161 (38%) | 138 (33%) |
| Next token not in the leaf’s top-K | 96 (25%) | 130 (31%) | 133 (32%) |
| Leaf never expanded (outside beam) | 37 (10%) | 15 (4%) | 21 (5%) |
| Reference ended (EOS or cap) | 9 (2%) | 12 (3%) | 11 (3%) |

Budget cuts are fixable by a larger or better-shaped tree; drafter misses are not. Even the 60-position tree stops on a budget cut in 29% of rounds: its K=10 beam drafts the next token more often, but many of those candidates still fall below the 59-node cutoff. Leaves left outside the beam are rare at K=6.

**3. How close the boundaries were**

![Accepted-leaf margin in BF16 ULPs, extra nodes needed for one more token, and replay mismatch by fragility](figures/03_bf16_margins.png)

| BF16 score margins | 60 / 5 / 10 | 24 / 5 / 6 | 28 / 5 / 6 |
| --- | --- | --- | --- |
| Rounds with an exact score tie at the cutoff | 165 (44%) | 91 (21%) | 105 (25%) |
| Median cutoff log-prob (1 ULP there) | −5.52 (1/32 nat) | −4.23 (1/32 nat) | −4.47 (1/32 nat) |
| Median accepted-leaf margin | 96 ULPs (2.09 nats) | 109 ULPs (1.81 nats) | 100 ULPs (1.88 nats) |
| Accepted leaf tied with best excluded (0 ULPs) | 1 / 351 | 3 / 376 | 2 / 372 |
| Accepted leaf within ≤1 ULP; within ≤2 ULPs | 3; 10 (2.8%) | 8; 10 (2.7%) | 3; 8 (2.2%) |
| Budget-cut stops with next token ≤2 ULPs below cutoff | 6 / 111 | 11 / 161 | 6 / 138 |
| Rounds with any decision ≤2 ULPs (fragile) | 18 (4.8%) | 23 (5.4%) | 19 (4.6%) |
| Replay ≠ recorded length: fragile vs other rounds | 39% vs 12% | 74% vs 9% | 58% vs 9% |
| Selected nodes whose parent lost a tie (grafted) | 12 (0 accepted) | 14 (0 accepted) | 18 (1 accepted) |

Tree scores are cumulative BF16 log-probs. Near the cutoff, around −4 to −6 nats, one ULP is 1/32 nat. Exact ties are common. A child whose log-prob is below half an ULP of its parent’s score adds nothing in BF16, so it ties its parent. The accepted leaf, however, usually clears the cutoff comfortably: the median margin is about 1.8 nats. A one- or two-ULP perturbation would drop the deepest accepted token in under 3% of accepting rounds.

“Fragile” rounds have any accepted-length decision within two ULPs: leaf retention, next-token admission, or beam membership along the path. They are few but mismatch the A100 run far more often. That accounts for 17 of the 55 mismatched rounds at 24 / 5 / 6. The other 38 are not near-tie cases; the replay tool attributes such misses to CPU-versus-A100 numerics amplified by INT6 activation codes.

The official selection code has a tie edge case. When a child ties its parent at the cutoff, top-k can keep the child and drop the parent. `searchsorted` then attaches the child to the next selected index. This happened to 14 / 18 / 12 selected nodes across all rounds, and supplied one accepted token (28 / 5 / 6, question 111). A verifier port should break score ties parent-first and select with deterministic tie order, so that CPU, GPU and accelerator build the same tree.

**4. Budget what-ifs**

![Mean accepted drafts and modeled throughput when each round re-selects a smaller tree from the same pool](figures/04_budget_whatif.png)

For each recorded round, the top N′ − 1 nodes are re-selected from the same pool, in score order, and the accepted length is recomputed at the same prefix. This is exact per round but **ignores boundary shifts**: a shorter accept would move every later round. Throughput reuses the Oct 13 decode model with N′ target positions, and the 95% interval is a paired bootstrap over the 12 questions.

| N′ | 60 / 5 / 10 drafts | Δ tok/s vs 60 | 24 / 5 / 6 drafts | Δ tok/s vs 24 | 28 / 5 / 6 drafts | Δ tok/s vs 28 |
| --- | --- | --- | --- | --- | --- | --- |
| 12 | 2.862 | −3.8% [−7.5, +1.6] | 2.837 | −6.4% [−8.8, −4.4] | 2.832 | −8.0% [−10.4, −5.5] |
| 16 | 3.071 | −0.2% [−4.0, +5.4] | 3.038 | −3.1% [−4.5, −2.0] | 3.046 | −4.4% [−5.9, −3.0] |
| 20 | 3.238 | +2.4% [−1.0, +6.9] | 3.175 | −1.3% [−2.5, −0.2] | 3.209 | −2.0% [−3.7, −0.5] |
| 24 | 3.328 | +3.1% [−0.1, +7.1] | 3.290 | **own N** | 3.334 | −0.5% [−0.9, −0.1] |
| 28 | 3.410 | +3.6% [+0.7, +6.9] |  |  | 3.421 | **own N** |
| 32 | 3.503 | +4.3% [+1.7, +6.9] |  |  |  |  |
| 36 | 3.561 | +4.0% [+2.2, +5.9] |  |  |  |  |
| 40 | 3.595 | +3.2% [+1.7, +4.8] |  |  |  |  |
| 44 | 3.635 | +2.5% [+1.4, +3.8] |  |  |  |  |
| 48 | 3.685 | +2.1% [+1.3, +3.1] |  |  |  |  |
| 52 | 3.722 | +1.5% [+0.9, +2.1] |  |  |  |  |
| 56 | 3.757 | +0.7% [+0.4, +1.1] |  |  |  |  |
| 60 | 3.788 | **own N** |  |  |  |  |

At 24 / 5 / 6, four more positions cost 2.95 ms per round, 1.4% of a 212 ms round. They pay only if they add about **0.06** accepted drafts per round. Between 12 and 24 positions every step clears that bar. From 24 to 28 the gain is 0.087, just above it. The K=10 pool peaks at N′=32 (+4.3% vs 60, interval +1.7 to +6.9%). Re-selection above each configuration’s own N is also possible from these pools, since the pool does not depend on N; it was not run here.

The method checks out where it can be checked. On the 362 prefixes visited by both the 24- and 28-position replays, the pools are identical. Re-selecting the 28-position tree down to 24 gives the same accepted length as the real 24-position tree in **361 / 362** rounds. Over all rounds, though, the 28-position pools re-selected at 24 average 3.334 drafts versus 3.290 on the 24-position replay’s own rounds. The 1.3% gap comes from which prefixes each run visited. That is the scale of the boundary-shift error, so compare N′ within a curve, not between curves.

**5. Prompt categories**

![Mean accepted drafts versus verification budget for each prompt category](figures/05_category_budget_whatif.png)

| 24 / 5 / 6 category | Rounds | Drafts / round | Top-1 share | Off-spine share | Stops: full depth / budget / drafter miss | Drafts gained 20 → 24 | Δ tok/s at N′=20 | K=10 pool best N′ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| writing | 89 | 3.37 | 82% | 37% | 24% / 48% / 25% | +0.09 | −0.7% | 36 |
| roleplay | 139 | 2.15 | 73% | 41% | 4% / 35% / 53% | +0.08 | −1.1% | 40 |
| reasoning | 23 | 2.61 | 77% | 45% | 4% / 61% / 26% | +0.04 | +0.2% | 28 |
| math | 71 | 4.04 | 81% | 39% | 39% / 38% / 13% | +0.23 | −3.1% | 32 |
| coding | 94 | 4.48 | 88% | 31% | 51% / 28% / 18% | +0.14 | −1.1% | 28 |
| extraction | 8 | 3.50 | 89% | 21% | 25% / 25% / 25% | +0.00 | +1.4% | 16 |

The categories fail for different reasons. Roleplay is drafter-limited: most of its stops are drafter misses, so budget cannot help much. Coding and math often run out of depth. Writing and reasoning stop on budget cuts most often, yet math gains the most from 20 to 24 positions: the median budget-cut round at 24 / 5 / 6 would need 16 more nodes to admit its next token, and only 31 of 161 need four or fewer. With two questions per category, and extraction only 8 rounds long, these are leads rather than conclusions.

**What this supports doing next**

- Keep 24 / 5 / 6, or 28 / 5 / 6. Smaller trees lose acceptance faster than they save verification, and K=10 brings no extra acceptance at a matched budget.
- Keep the tree rather than a chain: over a third of accepted tokens depend on a non-top-1 branch.
- Look at tree *shape*, not size. Most unused nodes hang under parents that were already wrong. The per-round re-selection in `analyze.py` is exact on these pools, so alternative selection rules can be screened offline before any GPU run, for example per-depth quotas or rank caps under weak depth-1 siblings.
- Fix tie handling before porting selection to hardware: parent-first, deterministic order, or higher-precision cumulative scores.
- Early stopping can save at most about 9% of frontier calls at 24 / 5 / 6.

**Reproducibility**

The audit asserts that every replay round aligns with its recorded prefix and reference tokens. Recomputed accepted paths, using the official parent mapping, equal the replay’s in every round. Re-selection at N′ = N reproduces every round, and pricing the recorded rounds reproduces the saved Oct 13 throughputs (20.24 / 20.32 / 19.53 tok/s). 6 check groups are listed in the manifest. No model inference was run.

- [All round records](data/rounds.csv), [per-depth rank funnel](data/depth_rank.csv), [category summaries](data/category_summary.csv), [budget what-ifs](data/budget_whatif.csv).
- [Analysis source](analyze.py), [report generator](make_report.py), [source hashes and checks](data/manifest.json), [complete numeric summary](data/summary.json).
- Inputs: [tree replay tool](../../tools/eagle3_tree_replay.py), replay outputs in `run_logs/eagle3_tree_replay_20261014/` (gitignored, local only), [Oct 13 acceptance report](../eagle_acceptance_20261013/report.md).

```sh
python analyze.py --repo /Users/rli7/Desktop/specDecoding
python make_report.py
```
