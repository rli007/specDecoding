---
id: H06
title: Fork-aware scoring for DFlash trees, with the scorer trained on real text and charged
thread: 2 make rows pay
serves: lossless-gain
status: framed
rank: 2
updated: 2026-12-01
owner:
ceiling: +34% tokens per round at 64 rows if rows were chosen perfectly from the saved top-10 lists (oracle, CLAIMS.md A12). With the full target's own scores at 32 rows: 5.75 tokens per round, +21.5% tokens/s if those scores were free (CLAIMS.md A15).
prediction: A path prior of the published, training-free kind gives +8% to +15% tokens per round over DDTree on our NF4 target at 24 to 32 rows, out of fold, and +6% to +12% tokens/s once it is charged. Under the +20% bar on its own. My estimate, revised on 2026-12-01 before any run (see Log).
kill_if: The closest papers, read in full, report under +10% over DDTree on an 8B-class target, or need more than one extra sequential pass per round. Then close: three attempts on this thread already gave 0% to +4%.
next: Free. Work out how much target text the path prior needs (the paper used 100K target responses; we hold 80 saved answers) and whether a pilot on saved lists is meaningful. Then ask for one offline replay (CPU) or one Modal job that generates target text.
prior_art: dforktree, dartree, dspark, pctree, dominotree, ddtree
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
