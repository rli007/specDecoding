# Can 64 tree rows be made to pay? (2026-11-30)

**Question.** Rows are cheap on this hardware, yet tokens per round taper well before
64 rows. Is the tree wasting rows on the wrong candidates, and does typical acceptance
use rows better?

**Answer.** It depends on the drafter.

- **DFlash + DDTree has a large gap to an oracle, but little of it is reachable so far.**
  A perfect row selector would commit 6.3 to 8.0 tokens per round against 4.7 today (+34%
  to +71%). In 79% of rounds the right token was in the drafter's list but not on a path
  the tree kept (section 4). A small scorer that conditions on the previous token recovers
  +2.7% to +3.8% (section 5).
- **EAGLE-3 is already near its ceiling.** Perfect selection adds 6 to 13% (section 1).
- **Typical acceptance** adds 12 to 26% at every tree size, chains included, and does not
  change the taper (section 3, EAGLE-3 data).

No model was run. Everything is re-scored from saved runs.

## 1. A perfect row selector (exact, greedy acceptance)

`selector_bound.py` re-scores the saved EAGLE-3 candidate pools. "Perfect" keeps whichever
pool candidates lie on the target's own continuation, so it is the ceiling for any exact
selection rule on the same pool.

| NF4 target, 64 rows | Today | Perfect selection | Gain (95% interval) |
|---|---:|---:|---:|
| Depth 5 | 4.73 tokens/round | 5.04 | +6.5% (4.0 to 9.0) |
| Depth 7 | 5.03 | 5.56 | +10.6% (8.0 to 12.9) |
| Depth 9 | 5.05 | 5.71 | +12.9% (10.6 to 15.3) |

BF16 basis (6 questions): +5.3%, +9.0%, +11.0%. Files: `selector_bound.csv`.

Priced at NF4, 32 GB/s, perfect selection at depth 7 reaches 3.21x. Today's best EAGLE-3
shape is 3.07x and DFlash + DDTree is 3.36x, so even the ceiling does not change the ranking.

Brute force does not get there cheaply either (`rows_curve.csv`, depth 5): 64 rows 4.73,
128 rows 4.93, 256 rows 5.03.

## 2. Why paths stop (`stop_reasons.csv`, NF4, 64 rows)

| Reason the accepted path stopped | Depth 5, today | Depth 5, perfect selection | Depth 9, perfect selection |
|---|---:|---:|---:|
| Reached maximum depth | 33% | 41% | 5% |
| Right token drafted but cut by the row budget | 29% | 0% | 0% |
| Drafter never expanded the node it needed | 11% | 31% | 55% |
| Right token not in the node's top 10 | 25% | 25% | 36% |
| Answer ended | 2% | 3% | 4% |

Fixing the row budget moves the stop to the drafter. The tokens that the budget cut are
hard to rank: only 18% are their parent's top choice, 41% are rank 4 or lower, and their
median position in the 510-candidate pool is 98 (`budget_cut_nodes.csv`).

## 3. What typical acceptance buys (`typical_gain.py`, live A100 runs)

Each saved typical step also recorded what greedy would have committed on the same tree.
Settings: temperature 0.7, threshold 0.09, alpha 0.3. BF16, 48 questions unless noted.

| Tree | Typical | Greedy, same trees | Gain | Output tokens that are not the argmax |
|---|---:|---:|---:|---:|
| 12-row chain, depth 10 | 5.07 | 4.03 | +26% | 7.8% |
| 32 rows, depth 7 | 6.34 | 5.41 | +17% | 8.1% |
| 64 rows, depth 5 | 6.02 | 5.40 | +12% | 6.8% |
| 64 rows, depth 7 | 6.89 | 5.92 | +16% | 7.5% |
| 64 rows, depth 9 | 7.18 | 6.07 | +18% | 8.2% |
| 96 rows, depth 7 | 7.10 | 6.09 | +17% | 7.6% |
| 64 rows, depth 7, NF4 target (16 questions) | 6.30 | 5.19 | +21% | 9.7% |

- Each non-argmax token accepted buys about 1.5 to 2.6 tokens.
- The taper is unchanged: 32 to 64 rows adds 8.6% under typical and 9.5% under greedy;
  64 to 96 adds 3% under both.
- Relaxed acceptance replaces rows. Typical with 16 rows (5.9 tokens/round) matches greedy
  with 64 rows (5.8 to 5.9).

## 4. DFlash + DDTree: the lists know more than the tree uses (`dflash_bound.py`)

DFlash drafts a block of 13 positions in one pass and scores each position on its own.
DDTree builds the tree from those independent lists. Saved top-32 lists, 80 MT-Bench first
turns, oracle replay, free-run.

| NF4 target, 80 prompts | Tokens/round | vs 64-row DDTree | Speedup at NF4, 32 GB/s, priced at 64 rows |
|---|---:|---:|---:|
| DDTree, 24 rows (today's best shape) | 4.34 | -8% | 3.30x (at 24 rows) |
| DDTree, 64 rows | 4.71 | 0 | 3.04x |
| DDTree, 128 rows | 4.98 | +6% | not priced |
| Perfect selection, top-10 lists | 6.28 | +34% | 4.05x |
| Perfect selection, top-32 lists | 8.04 | +71% | 5.19x |

BF16 basis: 4.97 today at 64 rows, 6.48 and 8.27 with perfect selection (+31%, +67%).

Why a 64-row DDTree round stops (NF4): the right token was in the list but its path was
not kept, 79%; right token not in the top 32, 17%; answer ended, 3%; ran out of block, 1%.

How often the right token is in the list, by block position (NF4, `dflash_coverage_nf4.csv`):

| Position | Top 1 | Top 3 | Top 10 | Top 32 |
|---:|---:|---:|---:|---:|
| 1 | 81% | 94% | 98% | 99% |
| 3 | 56% | 74% | 87% | 94% |
| 5 | 39% | 58% | 75% | 87% |
| 8 | 24% | 40% | 61% | 78% |
| 12 | 9% | 22% | 44% | 67% |

The tree loses the path at position 4.8 on average. The right token there is rank 1 in 11%
of cases, rank 2 in 15%, rank 3 to 5 in 27%, rank 6 to 10 in 21%, rank 11 to 32 in 27%.

The cause is independence: the tree cannot tell which candidate at position 5 goes with
which candidate at position 4, so it spreads rows over combinations by multiplying
independent scores. The ceiling is an oracle. How much of it a real, small scorer that
conditions each position on the tokens before it can reach is not known.

## 5. Test: a small previous-token scorer (`rerank_test.py`)

Adds a pairwise term to each candidate's score, given the token before it on the path:
`drafter_logprob + scale[position] * <A e(previous), B e(candidate)>`, where `e` is the
target's input embedding reduced by PCA, and `A`, `B` are small trained matrices. The tree
is then built best-first on these conditional scores. CPU only, about 15 minutes, no
language model loaded. With the term off the code reproduces DDTree exactly.

5-fold cross-validation over the 80 prompts. Every choice (model size, weight decay, one
scale per block position, stopping epoch) is made on a validation fold, never the test fold.

| Out-of-fold, 80 prompts | 24 rows | 32 rows | 64 rows |
|---|---:|---:|---:|
| NF4: DDTree today | 4.343 | 4.441 | 4.705 |
| NF4: + previous-token scorer | 4.458 (+2.7%) | 4.562 (+2.7%) | 4.882 (+3.8%) |
| NF4: + two previous tokens | 4.423 (+1.8%) | 4.553 (+2.5%) | 4.861 (+3.3%) |
| BF16: DDTree today | 4.542 | 4.635 | 4.967 |
| BF16: + previous-token scorer | 4.656 (+2.5%) | 4.773 (+3.0%) | 5.112 (+2.9%) |

95% intervals (prompt bootstrap, NF4 previous-token): 1.9 to 3.5% at 24 rows, 2.7 to 4.8%
at 64 rows. Speedup before charging the scorer: 3.30x to 3.39x at NF4/32 GB/s (24 rows),
2.02x to 2.09x at NF4/64 GB/s. Files: `rerank_results.csv`, `rerank_accuracy.csv`, `rerank_run.log`.

How often the right candidate is ranked first, given the true previous token (NF4):

| Block position | 1 | 2 | 3 | 5 | 8 | 12 |
|---|---:|---:|---:|---:|---:|---:|
| Drafter alone | 81.2% | 67.8% | 56.0% | 39.4% | 23.5% | 9.1% |
| With the scorer | 81.2% | 68.9% | 59.1% | 45.4% | 32.3% | 18.3% |

Reading it:

- The gain is real but small: about 11% of the gap to the top-10 oracle at 64 rows.
- The scorer helps most at deep positions, which only matter in rounds that survive the
  early ones. Positions 1 to 3 decide most rounds, and there it adds 0 to 3 points.
- Validation chose scale 0 at position 1 in 18 of 20 fits: the drafter has already seen
  the token before position 1.
- A second previous token did not help. The first configuration (`--v1`, fixed size,
  scales learned by gradient) overfit after one pass and lost 0.2 to 2%
  (`rerank_results_v1.csv`).
- The scorer was trained on about 7,000 tokens of text per fold. A head trained on a real
  corpus could do better. Published numbers point the same way, though: DSpark's Markov
  head is quoted at 16 to 18% over the DFlash chain, and DDTree at 64 rows is already about
  40% above the chain here (3.36 to 4.77 tokens per round on the 16 held-out prompts); a
  search summary of TreeFlash quotes +4% over DDTree. None of those papers was read in full.

## What this means

1. For DFlash + DDTree the oracle gap is large, but one token of context recovers only a
   few percent of tokens. The oracle knows the answer; a real scorer has to predict it, and
   its top-1 accuracy stays under 50% past position 4. Exact row use looks like a
   single-digit lever for both drafters.
2. For EAGLE-3, which already conditions each level on its parent, row selection is near
   its ceiling. Its cap is depth (each level is a sequential pass), which nodes get
   expanded, and what the top-K contains.
3. Typical acceptance is a level shift bought with 7 to 10% of tokens differing from the
   target's argmax. A better rule has to improve that exchange rate or place the
   differences where they do not hurt quality. Designing one offline needs the target's
   probability for every verified node, which no saved run recorded.
4. Prior art to check before claiming anything in point 1: DSpark, DFlash 2 and xPress add
   small conditional heads to DFlash on GPUs (Qwen checkpoints; see CLAIMS.md section D).

## Limits

- Sections 1 and 2 are scored at the round starts the saved runs visited (about 1% error
  for tree size, see `research/sd_sensitivity_20261128/pool_replay_validation.csv`).
  Section 4 is a free-run replay.
- Section 1: 12 questions (NF4), 6 (BF16), oracle replay. Section 3: live runs, 48 questions,
  16 for NF4; the NF4 runs use the fake-quantized target. Section 4: 80 prompts, 160 tokens.
- Perfect selection is priced at 64 rows; it would need fewer. Prices leave out any cost
  for a re-ranker.
- Section 5 is one small model family trained on about 7,000 tokens of text per fold. It
  bounds what this cheap scorer does, not what a well-trained conditional head could do.
- Typical acceptance was measured on EAGLE-3 only.

## Reproduce (seconds, CPU, no model)

```bash
python research/make_rows_pay_20261130/selector_bound.py
```

```bash
python research/make_rows_pay_20261130/typical_gain.py
```

```bash
OMP_NUM_THREADS=1 python research/make_rows_pay_20261130/dflash_bound.py
```

The re-ranker test trains small models on the CPU (about 15 minutes, single thread):

```bash
OMP_NUM_THREADS=1 python research/make_rows_pay_20261130/rerank_test.py
```
