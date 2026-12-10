---
id: H35
title: A small checker that reads every guess at once, sized for a chip where reading weights is the cost
idea: A small model reads all 63 guesses at once and picks the best 23
proposed_by: both
so_far: Planned. Weaver did something close on a GPU: 13 to 21% more words per round
cost: Under $1 to try, then about $5
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: framed
rank: 3
updated: 2026-12-09
owner:
ceiling: With all of the 1B model's help and the checker's own time charged, +29.82% tokens/s; with half of it, +19.12% (bound, 24 rows, 32 GB/s). The +20% bar takes 5.277 tokens per round.
prediction: Written before any training. At 24 rows on the 80 MT-Bench first turns, width 1024, the judge with the checker's scores commits 4.90 to 5.17 tokens per round, +13% to +19% over DDTree against +9.77% without. I give 60% that it passes the kill rule and 15% that it reaches the +20% bar in tokens/s.
kill_if: Under 3 points of tokens per round over the three-evidence judge of card H34 (under +12.77% over DDTree). Then a checker this small does not earn its place, and the tiny judge stays.
next: The owner's yes to write the training code (free). Then a smoke test under $1 and one run of about $5, each with its own yes.
prior_art: weaver, graft-dlm, treeflash, trispec-ternary-speculative-decoding-via, treespark, dforktree, specmquant
evidence: research/branch_judge_20261209
---

## Mechanism

Card H34 found that a picker which knows what the answer is about is worth far more than one that counts words: Llama 3.2 1B
raised the 24-row tree by 31.44%, against 9.77% for the tiny judge. But it rereads the conversation and takes 43 to 56 ms.

The 4-bit target already knows what the answer is about, and the drafter has already read its state. So the checker reads
those instead of the conversation:

1. The tiny judge proposes 63 guesses. With the round's first word that is 64 rows, exactly what the array holds.
2. **The checker**, one transformer layer, reads all 64 rows in one pass. Each row sees the target's state at the last word, the
   drafter's 12 states, and its own branch. For each row it scores the drafter's 16 words for the next position.
3. The best 23 guesses are kept, and the 4-bit target checks them as today. Output unchanged: the target decides every word.

Tokens per round rise. Draft ms rise by the checker: 52.0 million numbers at width 1024, about 2.44 ms. Binding resource: memory
traffic, hardly touched, since there is one read and no conversation cache. Control: the same checker with words only and no
states; if that does as well, the mechanism is wrong.

One read is a tidy fit and a small saving: Weaver's way, eight reads a round, prices at 4.53 ms. It is not the claim.

<!-- checks
31.44% = research/branch_judge_20261209/small_lm_judge.json :: arms.llama32_1b_24.gain_vs_ddtree_pct
9.77% = research/branch_judge_20261209/context.json :: arms.all_24.gain_vs_ddtree_pct
52.0 = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].million_numbers
2.44 = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].one_read_ms
4.53 = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].eight_reads_ms
-->

## Ceiling

Price: bytes at 4 bits and 32 GB/s plus multiply-adds at half the array's peak; the vector unit and launches are not priced.

| Of the 1B's extra help, the checker keeps | Tokens/s over today |
|---|---:|
| none (the tiny judge's picks) | +8.41% |
| a third | +15.55% |
| half | +19.12% |
| three quarters | +24.47% |
| all | +29.82% |

The bar takes 5.277 tokens per round, 21.5% over today: just over half. Size hardly moves the price, 1.67 ms at width 256 to
4.32 at 2048, so the question is how well a model this small can pick.

<!-- checks
+8.41% = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].gain_pct_if.tiny_judge
+15.55% = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].gain_pct_if.a_third
+19.12% = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].gain_pct_if.half
+24.47% = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].gain_pct_if.three_quarters
+29.82% = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].gain_pct_if.all
5.277 = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].tokens_per_round_for_20_pct
21.5% = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].for_20_pct_over_today_pct
1.67 = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["256"].one_read_ms
4.32 = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["2048"].one_read_ms
-->

## Prior art

- `weaver` (read): the closest. One layer that reads the target's and the drafter's states and the branch, and picks among
  the drafter's words. 8.31 against 6.98 tokens per round over DDTree in its best-known setting, unquantized 27B, GPU.
- `graft-dlm` (read): the tiny word-pair judge. `treeflash` (read): an add-on that sees the previous word.
- `trispec-ternary-speculative-decoding-via` (read): a small model in the middle that may approve words unchecked.

**So the checker is not new.** Not found in those papers: how its size trades against speed (Weaver and GRAFT test one size),
or a chip where reading weights is the cost. `specmquant` (read) does use a small model in the middle with a 4-bit
target, on a GPU, because checking a tree there costs compute; so a 4-bit target alone is not new either. The claim available is a measured curve: which picker, at
what size, earns its time on such a chip, from word counts to a 1B model. Cards H06 and H34 already hold four of its points.

<!-- checks
8.31 = lab/papers/weaver.md :: "8.31 against 6.98"
-->

## Plan

**0. Write the code** (free). **1. Smoke test** (under $1). **2. One run** on an A100-80GB (about $5; time limit 100 minutes;
saved after every step, so a cut-off loses nothing). **3. Replay on the laptop** (free). All costs are estimates until the smoke
test times a step. If it says the run would pass $6, use fewer answers.

| Step of the run | What happens |
|---|---|
| Rebuild the questions | The saved 10,000 answers came without their questions. `generate.py` with the same seed gives them back; check that the target finds each answer likely after its question. |
| Record | The 4-bit target reads 4,000 questions and answers. At 16 random places in each, DFlash guesses the next 12 words. Keep its states, its 16 best words for each, and the word the target would write next. 3,800 to train, 200 to stop early. |
| Train | Show the checker the true words so far; it must pick the target's next word from the 16, or say none. Widths 256, 1024 and 2048; 1024 again without the states. Word tables start from the target's own and stay fixed. |
| Score | Every position of the 80 saved answers: the checker reads the saved 63 guesses (`pool.pt`), and today's tree's 63. Files in the form `small_lm_judge.py` already reads. |

Replay arms at 24, 32 and 64 rows: today; the tiny judge; each width, with the judge and alone; words only; the 1B. The kill rule
reads width 1024 with the judge. Paired bootstrap, five folds, development tier. The recordings would also train card H33's
two add-ons at no extra cost.

**Main risks.** Text: 4,000 answers, where Weaver used 300,000. The states come from a simulated 4-bit target. The 63 guesses
are the tiny judge's, which needs the word table; the arm with today's tree tests doing without it.

## Log

- 2026-12-09: framed at the owner's request ("Yes, plan it"). Weaver and GRAFT read in full with a second reader first.
