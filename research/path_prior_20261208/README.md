# Path priors from target text on the saved NF4 DFlash lists: the pilot (2026-12-08, card H06)

**Question.** DDTree scores DFlash's draft slots independently. DForkTree (arXiv 2611.12356) reweights each
slot's candidates by how often the target writes them after the two tokens before them, from n-gram counts
over target-generated text, at no extra target pass. Does that help on our NF4 lists, with a tenth of the
paper's text?

**Answer.** Yes. With the paper's constants and nothing fitted, tokens per round rise **+6.48%** at 24 rows
(95% interval +5.33% to +7.58%), +7.16% at 32 rows and +9.24% at 64 rows, over DDTree on the same saved lists.
Priced with 0.5 ms per round for the scorer, the 24-row tree gives **23.677 tokens/s, +6.20%** over DDTree at
24 rows (22.294; interval +5.06% to +7.31%). The pilot prediction was +3% to +8% at 24 rows with a larger gain
at 64 rows; both hold, and the kill rule (under +2% at 24 and 32 rows) is far from met. The 100,000-answer run
is worth doing. The gain grows with width, so wider trees start to pay: 64 rows now reach 5.14 tokens per round
(4.705 for DDTree) and already break even in tokens/s with DDTree at 24 rows, a larger prize for card H24.

| Rows | Tree | Tokens per round | Gain, same rows (95% interval) | Tokens/s | Gain over DDTree at 24 rows (95% interval) |
|---:|---|---:|---:|---:|---:|
| 24 | DDTree | 4.3428 | | 22.294 | |
| 24 | path prior, paper constants | 4.6242 | +6.48% (+5.33% to +7.58%) | 23.677 | +6.20% (+5.06% to +7.31%) |
| 24 | path prior, constants tuned out of fold | 4.6094 | +6.14% | 23.602 | +5.87% |
| 32 | path prior, paper constants | 4.7593 | +7.16% | 23.595 | +5.84% |
| 64 | DDTree | 4.705 | | 20.508 | |
| 64 | path prior, paper constants | 5.14 | +9.24% (+7.6% to +10.86%) | 22.355 | +0.27% |

<!-- checks
+6.48% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> gain_vs_ddtree_same_rows_pct
+5.33% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> gain_lo95
+7.58% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> gain_hi95
+7.16% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=32, arm=paper -> gain_vs_ddtree_same_rows_pct
+9.24% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=64, arm=paper -> gain_vs_ddtree_same_rows_pct
+7.6% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=64, arm=paper -> gain_lo95
+10.86% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=64, arm=paper -> gain_hi95
23.677 = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> tokens_per_s
+6.20% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> tok_s_gain_vs_ddtree24_pct
22.294 = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=ddtree -> tokens_per_s
+5.06% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> tok_s_lo95
+7.31% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> tok_s_hi95
5.14 = research/path_prior_20261208/replay_answers_10000.csv :: where rows=64, arm=paper -> tokens_per_round
4.705 = research/path_prior_20261208/replay_answers_10000.csv :: where rows=64, arm=ddtree -> tokens_per_round
4.3428 = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=ddtree -> tokens_per_round
4.6242 = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> tokens_per_round
4.6094 = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=tuned -> tokens_per_round
+6.14% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=tuned -> gain_vs_ddtree_same_rows_pct
23.602 = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=tuned -> tokens_per_s
+5.87% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=tuned -> tok_s_gain_vs_ddtree24_pct
4.7593 = research/path_prior_20261208/replay_answers_10000.csv :: where rows=32, arm=paper -> tokens_per_round
23.595 = research/path_prior_20261208/replay_answers_10000.csv :: where rows=32, arm=paper -> tokens_per_s
+5.84% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=32, arm=paper -> tok_s_gain_vs_ddtree24_pct
20.508 = research/path_prior_20261208/replay_answers_10000.csv :: where rows=64, arm=ddtree -> tokens_per_s
22.355 = research/path_prior_20261208/replay_answers_10000.csv :: where rows=64, arm=paper -> tokens_per_s
+0.27% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=64, arm=paper -> tok_s_gain_vs_ddtree24_pct
-->

Controls in the same script: the tree builder with 32 candidates and no prior commits exactly DDTree's tokens
per round at 24 and 64 rows (78, 79 and 80 of 80 prompts identical at 24, 32 and 64 rows; the rest differ by
ties in path score). Cutting to 16 candidates without a prior changes nothing (4.3428 at 24 rows), so the gain
is the prior's. Rescoring the first slot too, from the token before the root, is slightly worse at 24 rows
(+5.72%). Tuning the two weights on four folds picked the paper's pair (0.3 on the drafter's top-1 spine,
0.6 after a fork) on most folds and did not beat it.

<!-- checks
+5.72% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper_ctx1 -> gain_vs_ddtree_same_rows_pct
78 = research/path_prior_20261208/replay_answers_10000.json :: q32_lam0_prompts_matching_ddtree["24"]
-->

**Basis.** Tokens: Llama-3.1-8B-Instruct NF4 target (16-level linear inputs) and its DFlash drafter, the saved
top-32 lists of 80 MT-Bench first turns (`run_logs/dflash_topk_sphinx_20261113/topk.pt`), oracle replay against
the target's saved answers. Counts: 10,000 greedy answers by the BF16 Llama-3.1-8B-Instruct (vLLM 0.33, one
Modal A100-80GB, 832 s) to 6,000 UltraChat, 2,000 GSM8K and 2,000 CodeAlpaca prompts, capped at 512 tokens:
3,496,286 tokens, 688,479 distinct bigrams, 1,635,203 distinct trigrams. No MT-Bench prompt is in the corpus.
Prices: [lab/price.py](../../lab/price.py), NF4, 32 GB/s, 64x64 array, Voyager `db08440`, 1,024-token prefix,
one 31.48 ms DFlash pass, and 0.5 ms per round charged for the lookups and tree build. Tier: oracle replay on
a projection.

<!-- checks
3,496,286 = run_logs/path_prior_20261208/answers_10000.json :: tokens
688,479 = research/path_prior_20261208/replay_answers_10000.json :: distinct_bigrams
1,635,203 = research/path_prior_20261208/replay_answers_10000.json :: distinct_trigrams
832 = run_logs/path_prior_20261208/answers_10000.json :: function_seconds ~ 0.5
-->

Method (DForkTree Eqs. 3 to 5, as read from the arXiv page): the score of candidate c after tokens a, b is the
clipped log ratio log(P(c|a,b)/P(c)), with trigram, bigram and unigram estimates interpolated; each slot's top 16
candidates are reweighted by exp(lambda x score) and renormalised with the rest of the slot's mass kept at score
zero; lambda is 0.3 while every earlier draft token is its slot's top choice and 0.6 after a fork; the first
slot is unchanged; the tree is the best rows-1 prefixes by the product of reweighted probabilities.

**Limits.**

- Oracle replay on saved lists, not a decoder: the tree is scored against the target's saved answer, as for
  every DDTree number in this repo (CLAIMS.md B2 for what a live NF4 decoder still lacks).
- The counts come from the BF16 model, not the NF4 target whose answers are scored; the NF4 target departs
  from BF16 at about 10% of decisions (card H19). A tenth of the paper's corpus, and 4,049 of the 10,000
  answers stop at the 512-token cap.
- The smoothing constants (20 and 60) come from a summary of the paper's appendix, not a verbatim reading.
- The 0.5 ms scorer charge is an assumption. The table (about 1.6 million trigrams) does not fit the 2 MiB
  scratchpad; where it lives and what a lookup costs on Sphinx is not priced. At 24 rows the gain covers about
  12.6 ms of scorer time before falling to zero.

<!-- checks
t0: _ = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=ddtree -> tokens_per_round
t1: _ = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> tokens_per_round
r0: _ = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=ddtree -> round_ms
12.6 = calc :: (t1 / t0 - 1) * r0 ~ 0.1
-->
- 80 prompts, the same set every earlier tree policy was tuned on; the headline uses the paper's constants, so
  nothing here was fitted to them, and the tuned arm is out of fold.
- MT-Bench first turns only; no quality score is needed (greedy, lossless by construction).

**Reproduce.**

```bash
MODAL_PROFILE=ryan10035869 modal run --env main research/path_prior_20261208/generate.py   # 10,000 answers, ~14 min on one A100, ~$0.60
OMP_NUM_THREADS=1 python research/path_prior_20261208/replay.py                           # ~1 min on one CPU thread
```

`generate.py --limit 64` is the smoke test (answers_64; `replay.py --answers run_logs/path_prior_20261208/answers_64.npz --quick`
was the code check, written to `replay_answers_64.*`).
