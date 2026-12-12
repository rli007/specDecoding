---
id: H06
title: Fork-aware scoring for DFlash trees, with the scorer trained on real text and charged
idea: Rank tree branches by word patterns counted from Llama's own answers
proposed_by: both
so_far: +6.2% speed in replay; the trained judge (H34) gets more from the same counts
cost: About $6
thread: 2 make rows pay
serves: lossless-gain
status: framed
rank: 2
updated: 2026-12-08
owner:
ceiling: +34% tokens per round at 64 rows if rows were chosen perfectly from the saved top-10 lists (oracle, CLAIMS.md A12). With the full target's own scores at 32 rows: 5.75 tokens per round, +21.5% tokens/s if those scores were free (CLAIMS.md A15).
prediction: A path prior of the published, training-free kind gives +8% to +15% tokens per round over DDTree on our NF4 target at 24 to 32 rows, out of fold, and +6% to +12% tokens/s once it is charged. Under the +20% bar on its own. My estimate, revised on 2026-12-01 before any run (see Log).
kill_if: The closest papers, read in full, report under +10% over DDTree on an 8B-class target, or need more than one extra sequential pass per round. Then close: three attempts on this thread already gave 0% to +4%.
next: The 100,000-answer run: generate.py with ten times the prompts, about 2.3 hours on one Modal A100 (about $6 at the pilot's measured rate), then the same replay. Needs the owner's yes. Then price the scorer's table lookups on Sphinx (where a 1.6M-entry table lives).
prior_art: dforktree, dartree, dspark, pctree, dominotree, ddtree
evidence: research/path_prior_20261208
---

## Mechanism

DFlash scores block positions independently, so the tree cannot tell which candidate at position 5 goes with
which at position 4. In 79% of rounds the right token was in the list but on no kept path (CLAIMS.md A12).
A scorer that conditions on the path raises tokens per round at a fixed row count. It adds draft-side work.

## Ceiling

Oracle: 4.71 to 6.28 tokens per round at 64 rows. What has been reached: a previous-token scorer +2.7% to
+3.8% (CLAIMS.md A12); retrieved rank patterns 0 rounds saved (A14); a readout of 2 to 8 target layers worse
than DFlash's own scores (A15). For the policy that retained the first 24 nodes and added eight, the
observed teacher yield left 2.45 ms per round for a draft-time scorer to clear +20% on the five A15 prompts.
This is an empirical reference for that policy. Replacing initial nodes changes the feasible trees, and a
selector optimized for whole-path yield can rank them differently. An oracle on that feasible set would
give a bound; a teacher's local rankings alone do not establish one.

## Prior art

All six keys are now at depth `read` (2026-12-01): read beyond the abstract, numbers confirmed by a second reader and kept in their records.

- `dforktree`: a training-free path prior (pointwise mutual information from counts over 100K target
  responses) added to DFlash marginals. +15.1% throughput over DDTree on a 4B target and +11.0% on a 9B
  target, one target pass per round. BF16, GPU. Its ablation at 64 nodes credits the path prior alone with
  7.6% of throughput; the rest of the headline is the whole system.
- `dominotree`: a conditional drafter with a tree builder. +15.77% (4B, tree budget 32) and +20.44% (8B,
  budget 128) over DDTree. A budget of 128 does not fit a 64-row array.
- `dartree`, `pctree`, `dspark`: correction heads along branches or per parent; each adds a small serial
  loop to the drafter. `ddtree`: BF16 only, best budgets far above 64 rows.

None measures a quantized target, Llama-3.1-8B, or an accelerator. What is left for us is whether the gain
survives a 4-bit target and what the prior costs on this hardware. The scorer itself would not be new.

<!-- checks
15.1% = lab/papers/dforktree.md :: "+15.1% over DDTree (Qwen3.5-4B)"
11.0% = lab/papers/dforktree.md :: "+11.0% over DDTree"
15.77% = lab/papers/dominotree.md :: "+15.77% vs DDTree"
20.44% = lab/papers/dominotree.md :: "+20.44% vs DDTree"
7.6% = lab/papers/dforktree.md :: "adds 7.6% in throughput"
-->

## Plan

1. Survey: the six papers at depth `read`.
2. Decide with the owner whether a fourth attempt on this thread is worth a run (PROTOCOL.md section 7).
3. If yes: the cheapest published scorer on the saved lists, five folds, baseline in the same script.

## Log

- 2026-11-30: framed from CLAIMS.md A12, A14, A15. The thread has three no-gain results; ranked low.
  First prediction, before the papers were read: +3% to +8% tokens/s.
- 2026-12-01: the six papers were read in full. The literature kill rule is not triggered (double-digit
  gains on 8B-class targets, one target pass per round). Prediction raised and rank moved from 6 to 2,
  before any run. What I had wrong: I took our scorer, trained on a few thousand tokens, as the ceiling of
  the technique.
- 2026-12-08: cost estimate for the next step (an estimate, not a measurement). The DForkTree record says its
  path priors were bigram and trigram counts over 100K target-generated responses. Generating that text with
  vLLM in BF16 on one Modal A100-80GB, assuming about 350 output tokens per answer and 2,000 to 4,000 output
  tokens/s with batching, takes about 2.5 to 5 hours: about $10 to $15 at $2.50 per A100-hour plus CPU and
  memory. A 10,000-answer pilot is about $1 to $2. The repo's fake-quantized NF4 decoding (about 10 s per
  160-token answer) would cost hundreds of dollars at this scale, so the counts would come from BF16 or a
  bitsandbytes NF4 checkpoint, an approximation to the Sphinx target worth stating. The replay itself runs on
  one CPU thread in minutes, free. A local GPU with 32 GB would run the generation in a few hours at no cost.
- 2026-12-08: the owner approved a pilot ("Yes, run the pilot"). Method fixed before any run, from the
  DForkTree page (Eqs. 3 to 5, read by a web-fetch agent): candidates are each position's top 16 from the
  saved NF4 DFlash lists; the trigram PMI T(a,b,c) = log(P(c|a,b)/P(c)), clipped to [-10, 10], interpolated
  with bigram and unigram estimates; the candidate distribution is renormalised with the tail mass as one more
  class (Eq. 4); lambda 0.3 while the path is on the drafter's top-1 spine and 0.6 after a fork; the first
  draft position is left unchanged; the tree is the best rows-1 prefixes by path score. Counts come from about
  10,000 greedy BF16 answers of Llama-3.1-8B-Instruct (vLLM, one Modal A100) to public prompts disjoint from
  MT-Bench, about a tenth of the paper's corpus. The paper's lambdas are used as given, so the headline needs
  no fitting and covers all 80 prompts; a five-fold tuned-lambda arm is reported beside it.
  Pilot prediction, written before the run: +3% to +8% tokens per round at 24 rows over DDTree on the same
  saved lists (smaller than the card's +8% to +15% because the corpus is a tenth of the paper's and comes
  from the BF16 model, not the NF4 target), and a larger gain at 64 rows than at 24. Pilot kill rule: under
  +2% at 24 and 32 rows means the 100,000-answer run is not worth doing.
- 2026-12-08: pilot run (owner's yes). 10,000 BF16 answers, 3,496,286 tokens, 832 s on one A100 (about $0.60);
  replay in research/path_prior_20261208. Paper constants, nothing fitted, 80 prompts: +6.48% tokens per round
  at 24 rows (interval +5.33% to +7.58%), +7.16% at 32, +9.24% at 64; priced with 0.5 ms per round, +6.20%
  tokens/s over DDTree at 24 rows. Pilot prediction (+3% to +8% at 24 rows, larger at 64) held; the pilot kill
  rule (under +2% at 24 and 32 rows) is not met. Against the card's prediction: tokens per round below its
  +8% to +15% band at a tenth of the corpus; tokens/s inside its +6% to +12% band. The tuned-lambda arm picked
  the paper's pair on most folds. Card back to framed; the next rung needs the owner's yes.

<!-- checks
3,496,286 = run_logs/path_prior_20261208/answers_10000.json :: tokens
+6.48% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> gain_vs_ddtree_same_rows_pct
+5.33% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> gain_lo95
+7.58% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> gain_hi95
+7.16% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=32, arm=paper -> gain_vs_ddtree_same_rows_pct
+9.24% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=64, arm=paper -> gain_vs_ddtree_same_rows_pct
+6.20% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> tok_s_gain_vs_ddtree24_pct
-->
