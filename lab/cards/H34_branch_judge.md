---
id: H34
title: A tiny trained judge that picks tree branches, seeing whether their words go together
idea: Train a tiny judge to pick the tree branches that make sense
proposed_by: owner
so_far: Replay with compiled prices: the tiny judge alone gains +12.9% on fresh prompts (+11.0% on the old 80); with a 1B helper at a short cache, +17.5% (+16.8%). Under the +20% bar
cost: Free (next step is H35)
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: framed
rank: 2
updated: 2026-12-09
owner:
ceiling: A perfect judge of the saved top-10 lists commits 6.282 tokens per round against 4.343 for today's 24-row tree (oracle). The realistic bar is the word-pattern table of card H06, +6.48% at 24 rows.
prediction: Written before any training. Five folds over the 80 prompts, 24 rows, NF4: the judge with both kinds of evidence gives +7% to +10% tokens per round over DDTree; I give 45% that it beats the word-pattern table by a point or more. Without the word-pair evidence it gives under +3%.
kill_if: At 24 rows, out of fold, the judge is under one point better than the word-pattern table alone, or the 95% interval of that paired difference includes zero. Then a judge adds nothing to the table, and card H06 carries on without it.
next: The loop in research/tree_picker_20261209/LOOP.md. First idea there is card H39.
prior_art: graft-dlm, weaver, trispec-ternary-speculative-decoding-via, treespark, c2t, d3tree-learning-to-prune-block-diffusion, dforktree, treeflash, ddtree
evidence: research/branch_judge_20261209, research/tree_picker_20261209
---

## Mechanism

The owner's two ideas of 2026-12-09, combined: (1) use something really small to say how likely two tree words are to
follow each other, since few continuations make sense; (2) train a small model to decide which branches are best.

Today's tree (DDTree) ranks branches by multiplying the drafter's scores, and the drafter scores each position alone. The
judge rescores every candidate given the branch it sits on: "if the words before this one are right, is this one?" Its
evidence is of two kinds. **Drafter:** the word's score and rank, its lead over the next guess, how unsure the drafter
is, how deep it is. **Word pairs:** how often the target writes this word after the two before it. Tokens per round rise;
verify ms and draft ms do not change. Binding resource: none is relieved, so the judge must be tiny. A judge of about
2,000 weights lives on chip and streams nothing.

## Ceiling

Perfect picking: 6.282 tokens per round against 4.343. Saved evidence that word pairs carry signal, over the 80 prompts
at 24 rows: 85.5% of guesses are wasted, and 62.7% of the wasted ones contain a pair of words the target never wrote in
3.5 million words of its own, against 31.0% of the useful ones. So the owner's hunch holds, but a hard "never seen"
filter would throw away a third of the good guesses. That is the case for a judge that weighs it. (A never-seen pair
counts only when its first word appeared at least 20 times.)

A wasted guess is not always a bad one: a tree hedges, so most rows lose even when chosen perfectly.

<!-- checks
6.282 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=perfect_top10 -> tokens_per_round
4.343 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=ddtree_24 -> tokens_per_round
85.5% = research/branch_judge_20261209/look.json :: rows_24.wasted_pct
62.7% = research/branch_judge_20261209/look.json :: rows_24.wasted_any_pair_never_written_pct
31.0% = research/branch_judge_20261209/look.json :: rows_24.used_any_pair_never_written_pct
-->

## Prior art

Both halves are published; none of the five was found to join them, after two searches on 2026-12-09 (not a survey).

- `c2t` (abstract): a tiny classifier picks nodes from the path probability, the entropy and the depth. No words.
- `d3tree-learning-to-prune-block-diffusion` (abstract): a tiny judge for DFlash-style trees. It sees the word but not the
  word before it, and with a single request it keeps the whole tree.
- `dforktree` (read): word patterns counted from the target's text, at fixed strength. Our replay: +6.48% (card H06).
- `treeflash` (read): a trained add-on that sees the previous word; heavy on this hardware (card H33).
- `ddtree` (read): today's tree.

Corrected 2026-12-09: **the judge is published.** `graft-dlm` (read) trains a tiny scorer of
word pairs on the target's choices for DFlash trees. `weaver` (read) is the one-layer checker
this card was heading towards. `trispec-ternary-speculative-decoding-via` (read) puts a small model in the middle, lossily.
Not found in six searches on 2026-12-09 (not a survey): the conversation so far as evidence for the judge; an ordinary small
language model used only to choose guesses, with the target still checking every word; any of it on a
chip where reading weights is the cost. (Corrected the same day: `specmquant`, read, already puts a small model between the
drafter and a 4-bit target, on a GPU.) That last one is the claim available: which picker earns its reading time.

<!-- checks
+6.48% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> gain_vs_ddtree_same_rows_pct
-->

## Plan

1. **Free, laptop.** Train the judge on the 80 saved NF4 answers: every position, the drafter's top 16 words at each of 12
   slots. Two layers of 32. Five folds by prompt, so no prompt judges itself. Then rebuild the 24-, 32- and 64-row trees
   from its scores and replay. Arms: DDTree; the word-pattern table; the judge; the judge without word pairs (about C2T);
   the judge without drafter evidence. The last two say which of the owner's two ideas does the work. Price with the same
   0.5 ms scorer charge as card H06.
2. **If it passes, idea 1 in full:** replace the counted table with a small trained model. Card H33's stage 1 ($2 to $4)
   already trains two. A separate small language model is the other way: 100 million weights at 4 bits would stream in
   about 1.6 ms, repaid by about 0.8% more tokens. None with Llama's vocabulary is known here, so it would need training.
3. **If that passes:** a live decoder on the 4-bit target.

Development tier throughout: these prompts have been tuned on before.

## Log

- 2026-12-09: framed from the owner's two ideas. `look.py` measured how many guesses make sense. Nothing trained.
- 2026-12-09: the owner approved rung 1 ("Yes, run it"). Run, and it passed. At 24 rows the judge gives +8.16% tokens per
  round over DDTree (+7.06 to +9.22), inside the predicted +7% to +10%, and 1.68 points over the word-pattern table (paired
  +1.58%, +0.77 to +2.38), so the kill rule is not met. Priced, +7.89% tokens/s. The gain grows with rows: +12.6% at 64.
  Both of the owner's ideas are needed. Without word pairs the judge is worth 0.0% (predicted under +3%); the pairs without a
  judge are the table. Checks: trained without the kind of question it is scored on, +8.38%; with no hidden layers, +4.97%,
  so the small network matters; a second implementation counts the same tokens per round. Card released.
- 2026-12-09: the owner approved the next free replay ("Yes, run it"). Written before it ran. **Third evidence:** for each
  candidate, what the text so far holds (the question, where saved, and the answer up to the current word): how often this
  word followed the previous one, and the previous two, how often it appeared at all, and whether it is what came next the
  last time. Same network, folds, seeds and 24 rows. **Prediction:** +0.5 to +2 points of tokens per round over the judge;
  I give 40% that it is one point or more. An arm with the text so far but no word table, which would need no table on the
  chip, falls between the drafter-only judge and the two-evidence judge. **Drop rule:** drop the third evidence if it adds
  under half a point or its paired 95% interval over the judge reaches zero.

<!-- checks
+8.16% = research/branch_judge_20261209/judge.json :: arms.judge_24.gain_vs_ddtree_pct
+7.06 = research/branch_judge_20261209/judge.json :: arms.judge_24.lo95
+9.22 = research/branch_judge_20261209/judge.json :: arms.judge_24.hi95
1.68 = research/branch_judge_20261209/judge.json :: arms.judge_24.points_over_table
+1.58% = research/branch_judge_20261209/judge.json :: arms.judge_24.over_table_pct
+0.77 = research/branch_judge_20261209/judge.json :: arms.judge_24.over_table_lo95
+2.38 = research/branch_judge_20261209/judge.json :: arms.judge_24.over_table_hi95
+7.89% = research/branch_judge_20261209/judge.json :: arms.judge_24.tokens_per_s_gain_vs_ddtree24_pct
+12.6% = research/branch_judge_20261209/judge.json :: arms.judge_64.gain_vs_ddtree_pct
0.0% = research/branch_judge_20261209/judge.json :: arms.no_pairs_24.gain_vs_ddtree_pct
+8.38% = research/branch_judge_20261209/checks.json :: by_category_gain_pct
+4.97% = research/branch_judge_20261209/checks.json :: linear_gain_pct
-->
- 2026-12-09: third evidence run, and it stays. At 24 rows all three kinds give +9.77% tokens per round over DDTree (+8.65
  to +10.95), 1.61 points over the two-evidence judge (paired +1.48%, +0.65 to +2.42), inside the predicted +0.5 to +2.
  Priced, +9.49% tokens/s, and +10.1% at 32 rows (the row count chosen after the fact). Reading the question matters: with
  the answer alone it is 0.93 points and the interval touches zero. Without the word table, the text so far gives only
  +2.98%, so the table stays. Checks: no evidence comes from words not yet written; trained without the kind of question
  it is scored on, +9.91%. The saved answers stop at 160 words, so the text so far is short here. Card released.

<!-- checks
+9.77% = research/branch_judge_20261209/context.json :: arms.all_24.gain_vs_ddtree_pct
+8.65 = research/branch_judge_20261209/context.json :: arms.all_24.lo95
+10.95 = research/branch_judge_20261209/context.json :: arms.all_24.hi95
1.61 = research/branch_judge_20261209/context.json :: arms.all_24.points_over_judge
+9.49% = research/branch_judge_20261209/context.json :: arms.all_24.tokens_per_s_gain_vs_ddtree24_pct
+10.1% = research/branch_judge_20261209/context.json :: arms.all_32.tokens_per_s_gain_vs_ddtree24_pct
+1.48% = research/branch_judge_20261209/context.json :: arms.all_24.over_judge_pct
+0.65 = research/branch_judge_20261209/context.json :: arms.all_24.over_judge_lo95
+2.42 = research/branch_judge_20261209/context.json :: arms.all_24.over_judge_hi95
0.93 = research/branch_judge_20261209/context.json :: arms.all_answer_24.points_over_judge
+2.98% = research/branch_judge_20261209/context.json :: arms.no_table_24.gain_vs_ddtree_pct
+9.91% = research/branch_judge_20261209/context_checks.json :: by_category_gain_pct
-->
- 2026-12-09: the owner asked whether a really small model could do the evaluating. A look at saved cases (`misses.py`, no
  kill rule): with the three-evidence judge 63.6% of rounds still end with the right word among the drafter's 16 but left
  out of the tree, and 31.4% because it was not among them. In 31.0% of the first kind the word pair never occurs in the
  counting text, so counts cannot help there and a model of word meaning might. Proposed next: such a model, small enough
  to read only the words it scores, trained on the same 10,000 answers (free), as a fourth evidence and as a replacement
  for the word-pair table.

<!-- checks
63.6% = research/branch_judge_20261209/misses.json :: round_ends_pct["right word in the list, left out"]
31.4% = research/branch_judge_20261209/misses.json :: round_ends_pct["right word not in the list of 16"]
31.0% = research/branch_judge_20261209/misses.json :: left_out_by_pair_count_pct.never
-->
- 2026-12-09: the owner approved the small model ("Yes, build it"). Written before it ran. **The reader:** each word is 64
  numbers, started from the target's own word tables by principal components; the last four words go through one hidden
  layer of 256 to a guess at the next word's 64 numbers, and a candidate scores by how well it matches. Trained on the 10,000
  saved answers only; its settings are judged on 300 of those answers held out, never on the 80 prompts. Its scores join the
  judge as a fourth evidence. Same folds, seeds and 24 rows. **Prediction:** +0.5 to +1.5 points of tokens per round over the
  three-evidence judge; 25% that it can replace the word-pair table. **Rule:** keep it as a fourth evidence if it adds at
  least half a point and its paired 95% interval is above zero. Keep it as a replacement if the judge without the word-pair
  table, with the reader, is no more than half a point below the three-evidence judge. If neither, drop it.
- 2026-12-09: the reader ran and met neither rule, so it is dropped. As a fourth evidence it adds 0.14 points (paired -0.62% to
  +0.87%; needed half a point with the interval above zero). As a replacement for the word-pair table it is -0.94 points
  (allowed -0.5), though +8.55% tokens/s without any table. Both predictions failed. It is not broken: after "located in
  New" it says "York". It knows much the same thing as the counts, 4.92 against 5.00 on held-out text (lower is better),
  because both see only the last few words and the same text. What I had wrong: I took never-counted pairs for missing
  word knowledge, when what is missing is knowing what the answer is about. The word tables it started from are the base
  model's, the only copy here.
- Ceiling for any picker: the judge's 64-guess tree commits 5.3344 tokens per round and its 24-guess tree 4.7671. A model that
  picked the best 24 of those 64 perfectly would reach 22.8% over today's 4.3428, before its own time.

<!-- checks
0.14 = research/branch_judge_20261209/reader_judge.json :: arms.four_24.points_over_three
-0.62 = research/branch_judge_20261209/reader_judge.json :: arms.four_24.over_three_lo95
+0.87 = research/branch_judge_20261209/reader_judge.json :: arms.four_24.over_three_hi95
-0.94 = research/branch_judge_20261209/reader_judge.json :: arms.reader_only_24.points_over_three
+8.55% = research/branch_judge_20261209/reader_judge.json :: arms.reader_only_24.tokens_per_s_gain_vs_ddtree24_pct
4.92 = research/branch_judge_20261209/reader_train.json :: best_held_out_nll
5.00 = research/branch_judge_20261209/reader_train.json :: word_pair_counts_held_out_nll
p64: 5.3344 = research/branch_judge_20261209/reader_judge.json :: arms.three_64.tokens_per_round
p24: 4.7671 = research/branch_judge_20261209/reader_judge.json :: arms.three_24.tokens_per_round
d24: 4.3428 = research/branch_judge_20261209/judge.json :: arms.ddtree_24.tokens_per_round
22.8% = calc :: 100*(p64/d24 - 1)
-->
- 2026-12-09: the owner approved one Modal test ("Yes, run it", under $1). Written before it ran. **Test:** Llama 3.2 1B
  Instruct, unquantized, reads the question, the answer so far and the 63-guess tree of the three-evidence judge in one
  pass; its probability for every next word joins the judge as a fourth evidence, and the best 23 guesses are kept. Same
  folds, seeds, prompts. Its time is left out of the main number, because the question is how much a small model could
  help at most, and charged in a second one. **Prediction:** +3 to +6 points of tokens per round over the three-evidence
  judge at 24 rows; 50% that it is 4 or more. **Rule:** 4 points or more, small models are worth building. Under 2 points,
  drop them. Between, the owner decides.
- 2026-12-09: the 1B test ran (about 4 minutes of an A10, my estimate under $0.20). With Llama 3.2 1B's scores the 24-row tree
  commits 5.7083 tokens per round, +31.44% over DDTree and 21.67 points over the three-evidence judge, against a predicted +3
  to +6. By the rule, small models are worth building. Attempts to break it failed: with no trained judge, ranking by the
  1B's own probabilities, +30.6%; with another prompt's scores, -34.6%; its favourite is the target's word at 82.73% of
  positions, in line with a model of this size. The word table and the text so far add nothing once it is there (+31.51%
  without them, though they chose the guesses it read).
  **It is too slow as it stands.** Its saved compile is 29.39 ms for one row, not the bytes-only 19 ms first assumed, and reading
  many guesses adds to that. The best mix found gives +3.91% tokens/s, below the tiny judge's +9.49%. To reach +20% a checker
  that keeps all of its help has 18.1 ms a round, three quarters 9.3 ms, half 0.5 ms. The 340M and 500M models on the volume
  gave near-useless scores, so they say nothing about size. My earlier 22.8% ceiling was too low: a picker may also
  add the children of the 63 guesses.

<!-- checks
5.7083 = research/branch_judge_20261209/small_lm_judge.json :: arms.llama32_1b_24.tokens_per_round
+31.44% = research/branch_judge_20261209/small_lm_judge.json :: arms.llama32_1b_24.gain_vs_ddtree_pct
21.67 = research/branch_judge_20261209/small_lm_judge.json :: arms.llama32_1b_24.points_over_three
+3.91% = research/branch_judge_20261209/small_lm_price.json :: best.tokens_per_s_gain_pct
29.39 = research/branch_judge_20261209/small_lm_price.json :: one_row_ms
+30.6% = research/branch_judge_20261209/small_lm_checks.json :: no_training_gain_pct
+31.51% = research/branch_judge_20261209/small_lm_judge.json :: arms.llama32_1b_alone_24.gain_vs_ddtree_pct
-34.6% = research/branch_judge_20261209/small_lm_checks.json :: wrong_answer_gain_pct
82.73% = research/branch_judge_20261209/small_lm_checks.json :: agrees_pct
18.1 = research/branch_judge_20261209/small_lm_price.json :: budget_for_20_pct_ms["1"]
9.3 = research/branch_judge_20261209/small_lm_price.json :: budget_for_20_pct_ms["0.75"]
0.5 = research/branch_judge_20261209/small_lm_price.json :: budget_for_20_pct_ms["0.5"]
+9.49% = research/branch_judge_20261209/context.json :: arms.all_24.tokens_per_s_gain_vs_ddtree24_pct
-->
- 2026-12-09: the owner asked whether this has been done. Mostly yes: the word counts (`dforktree`), the judge and its word
  meanings (`graft-dlm`) and the planned one-layer checker (`weaver`) are all published this year. Prior art corrected.
- 2026-12-09: the owner asked for a checker made for this chip; it is card H35.
- 2026-12-09: the owner asked what limits the picker. The word-pair text does: the judge's gain in words is 6.56% from 1,000
  answers, 8.03% from 3,000 and 9.77% from 10,000, about 1.6 points for each tripling and not slowing. Ten times more (card
  H06's run, about $6) might add some 3 points; that is an extrapolation. Throwing out text that overlaps the test leaves 9.54%.

<!-- checks
6.56% = research/branch_judge_20261209/breakdown.json :: table_data["1000"]
8.03% = research/branch_judge_20261209/breakdown.json :: table_data["3000"]
9.77% = research/branch_judge_20261209/breakdown.json :: table_data["10000"]
9.54% = research/branch_judge_20261209/contamination.json :: tiny_judge_gain_pct.overlapping_text_removed
-->
- 2026-12-09: at the owner's request everything on this idea now has one home, research/tree_picker_20261209, with a single
  test bench and instructions for an automatic loop. Five free ideas were tried there first. Two were kept: clues from
  neighbouring slots (+1.03% over the judge), and letting the tree size vary by round. Together +11.18% tokens/s with no
  extra model; the squeezed 1B with a varying tree, +13.52%, accepts 83.7% of the tokens it tries. No prediction was
  written for these.

<!-- checks
+11.18% = research/tree_picker_20261209/results.csv :: where picker=judge_look, rows_asked=64, seeds=3 -> gain_pct
+13.52% = research/tree_picker_20261209/results.csv :: where picker=squeezed_1b, rows_asked=64, seeds=3 -> gain_pct
83.7% = research/tree_picker_20261209/results.csv :: where picker=squeezed_1b, rows_asked=64, seeds=3 -> acceptance_per_token_pct
-->
