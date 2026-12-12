# A tiny judge that picks tree branches (2026-12-09, card H34)

**Question.** Can a tiny trained network pick better tree branches than the drafter's own scores, by also seeing how often
the target writes each word after the two before it? And is the owner's hunch right that few continuations make sense?

## The judge (`judge.py`, `checks.py`)

**Answer.** Yes, modestly. At 24 rows it gives +8.16% tokens per round over DDTree (+7.06 to +9.22) and 1.68 points over the
word-pattern table of card H06 (paired +1.58%, +0.77 to +2.38). Priced with 0.5 ms per round, +7.89% tokens/s. The gain
grows with the tree: +12.6% tokens per round at 64 rows.

| 24 rows | Tokens per round | Over DDTree |
|---|---:|---:|
| DDTree (today) | 4.3428 | |
| Judge, drafter evidence only | 4.3428 | 0.0% |
| Word-pattern table, no judge | 4.6242 | +6.48% |
| **Judge, both kinds of evidence** | **4.6974** | **+8.16%** |

Word pairs carry the signal; the judge weighs it better than fixed constants do. A judge with no hidden layers gives +4.97%,
under the table. The judge has 1,665 weights.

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
+4.97% = research/branch_judge_20261209/checks.json :: linear_gain_pct
4.6974 = research/branch_judge_20261209/judge.json :: arms.judge_24.tokens_per_round
4.6242 = research/branch_judge_20261209/judge.json :: arms.table_24.tokens_per_round
+6.48% = research/branch_judge_20261209/judge.json :: arms.table_24.gain_vs_ddtree_pct
1,665 = research/branch_judge_20261209/judge.json :: weights
-->

**Checks.** Three training seeds give +8.16%, +8.21% and +8.08%. Trained without the kind of question it is scored on, +8.38%.
Trained on shuffled answers it is far worse than DDTree. A second implementation of the tree and the replay counts the same
4.7977 tokens per round on 20 prompts. The drafter-only judge and DDTree tie by chance: 40 of 80 prompts differ.

<!-- checks
+8.21% = research/branch_judge_20261209/judge.json :: seeds["1"]
+8.08% = research/branch_judge_20261209/judge.json :: seeds["2"]
+8.38% = research/branch_judge_20261209/checks.json :: by_category_gain_pct
4.7977 = research/branch_judge_20261209/checks.json :: second_replay.tokens_per_round
40 = research/branch_judge_20261209/checks.json :: same_total.prompts_with_different_rounds
-->

## A third kind of evidence: the text so far (`context.py`, `context_checks.py`)

**Answer.** It helps. The judge also sees how often each candidate followed the previous one or two words in the question and
the answer so far. At 24 rows the three kinds together give +9.77% tokens per round over DDTree (+8.65 to +10.95), 1.61 points
over the two-evidence judge (paired +1.48%, +0.65 to +2.42). Priced, +9.49% tokens/s, and +10.1% at 32 rows, chosen after the
fact. With the answer alone and not the question it is 0.93 points, with an interval that touches zero. Without the word-pair
table, +2.98%.

**Checks.** Evidence rebuilt from texts cut at the current word is identical, so nothing is read ahead. Trained without the
kind of question it is scored on, +9.91%. Saved answers stop at 160 words, so longer answers may gain more: untested.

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

## Where it still loses (`misses.py`)

With all three kinds of evidence, 63.6% of rounds end with the right word among the drafter's 16 but left out of the tree, and
31.4% because it was not among them. In 31.0% of the first kind, the word-pair text never has that pair, so counting cannot
help. Not all of these can be saved: the tree holds only 23 guesses.

<!-- checks
63.6% = research/branch_judge_20261209/misses.json :: round_ends_pct["right word in the list, left out"]
31.4% = research/branch_judge_20261209/misses.json :: round_ends_pct["right word not in the list of 16"]
31.0% = research/branch_judge_20261209/misses.json :: left_out_by_pair_count_pct.never
-->

## A very small model instead of counts: no gain (`reader_train.py`, `reader_judge.py`)

**Answer.** Dropped. A model that turns each word into 64 numbers and reads the last four words adds 0.14 points to the judge
(paired -0.62% to +0.87%). In place of the word-pair table it is -0.94 points, +8.55% tokens/s without any table. It works, and
it knows much the same thing as the counts: 4.92 against 5.00 on held-out text (lower is better). Both see only the last few
words. At 64 rows it adds more (exploratory, in the file).

**Limits.** It started from the base Llama's word tables, the only copy on this machine, and trained on 3.5 million words.

<!-- checks
0.14 = research/branch_judge_20261209/reader_judge.json :: arms.four_24.points_over_three
-0.62 = research/branch_judge_20261209/reader_judge.json :: arms.four_24.over_three_lo95
+0.87 = research/branch_judge_20261209/reader_judge.json :: arms.four_24.over_three_hi95
-0.94 = research/branch_judge_20261209/reader_judge.json :: arms.reader_only_24.points_over_three
+8.55% = research/branch_judge_20261209/reader_judge.json :: arms.reader_only_24.tokens_per_s_gain_vs_ddtree24_pct
4.92 = research/branch_judge_20261209/reader_train.json :: best_held_out_nll
5.00 = research/branch_judge_20261209/reader_train.json :: word_pair_counts_held_out_nll
-->

## How much could a small language model help? (`small_lm_*.py`)

**Answer.** A great deal in words, and the one tested is too slow. Llama 3.2 1B read the question, the answer so far and the
judge's 63 guesses; its scores joined the judge. At 24 rows: 5.7083 tokens per round, +31.44% over DDTree, 21.67 points over
the three-evidence judge. With no trained judge at all it gives +30.6%.

Its time is the problem. The saved compile is 29.39 ms for one row at 4 bits and 32 GB/s, and more rows add to it (estimated
at half the 8B's price per row). The best mix of guesses read and rows checked gives +3.91% tokens/s, less than the tiny
judge. For +20%, a checker that keeps all of the 1B's help may take 18.1 ms a round; three quarters, 9.3 ms; half, 0.5 ms.

**Checks.** With another prompt's scores it is useless (-34.6%); its favourite matches the target at 82.73% of positions; tree
scores match a plain pass over the same text; a second replay counts the same.

**Limits.** The 1B ran unquantized, and its guesses were chosen by the judge with the word-pair table. The many-row price is
an estimate, and the best mix was chosen on the prompts it is scored on. `small_lm_judge.json`'s `charged` column counts bytes
only and is too kind; use `small_lm_price.json`. The two smaller models there scored near chance, for a reason not found.

<!-- checks
5.7083 = research/branch_judge_20261209/small_lm_judge.json :: arms.llama32_1b_24.tokens_per_round
+31.44% = research/branch_judge_20261209/small_lm_judge.json :: arms.llama32_1b_24.gain_vs_ddtree_pct
21.67 = research/branch_judge_20261209/small_lm_judge.json :: arms.llama32_1b_24.points_over_three
+3.91% = research/branch_judge_20261209/small_lm_price.json :: best.tokens_per_s_gain_pct
29.39 = research/branch_judge_20261209/small_lm_price.json :: one_row_ms
+30.6% = research/branch_judge_20261209/small_lm_checks.json :: no_training_gain_pct
-34.6% = research/branch_judge_20261209/small_lm_checks.json :: wrong_answer_gain_pct
82.73% = research/branch_judge_20261209/small_lm_checks.json :: agrees_pct
18.1 = research/branch_judge_20261209/small_lm_price.json :: budget_for_20_pct_ms["1"]
9.3 = research/branch_judge_20261209/small_lm_price.json :: budget_for_20_pct_ms["0.75"]
0.5 = research/branch_judge_20261209/small_lm_price.json :: budget_for_20_pct_ms["0.5"]
-->

## Squeezing the 1B (`chooser_modal.py`, `chooser_judge.py`, card H37)

**Answer.** It can be made worth its time: at 4 bits, looking back only 128 words, it keeps 88.3% of its extra help, takes an
estimated 28.08 ms and gives +12.57% tokens/s (+10.92 to +14.13), the best here so far. Bits stop at four: 91.2% kept at 4 bits,
46.6% at 3, none at 2. Layers cannot be dropped without training: 17.1% kept with 12 of 16. Short memory is what pays, since
every row of a pass pays for every past word: 4 bits with full memory gives only +4.35%. At 64 words 81.3%, at 32, 65.8%.

**Limits.** Time is estimated from one compile. Rounding is crude. The texts average about 170 words, so the memory test is mild.
The mix of guesses read and rows checked was chosen on the prompts it is scored on.

<!-- checks
+12.57% = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m128.best.tokens_per_s_gain_pct
+10.92 = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m128.best.lo95
+14.13 = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m128.best.hi95
28.08 = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m128.best.chooser_ms
91.2% = research/branch_judge_20261209/chooser_judge.json :: versions.b4.share_of_help_kept_pct
46.6% = research/branch_judge_20261209/chooser_judge.json :: versions.b3.share_of_help_kept_pct
88.3% = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m128.share_of_help_kept_pct
81.3% = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m64.share_of_help_kept_pct
65.8% = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m32.share_of_help_kept_pct
17.1% = research/branch_judge_20261209/chooser_judge.json :: versions.b4_l12.share_of_help_kept_pct
+4.35% = research/branch_judge_20261209/chooser_judge.json :: versions.b4.best.tokens_per_s_gain_pct
-->

## Asking the 1B only sometimes: no gain (`gate.py`, card H37)

**Answer.** Dropped. Half the calls (49.3%) win nothing, and a gate that knew which would give +21.12% tokens/s. A gate trained
on what is known before the call gives +12.16%, under the +12.76% of always calling, and no cutoff does better. The tiny
judge does not know when it is wrong.

<!-- checks
+12.16% = research/branch_judge_20261209/gate.json :: arms.gate.tokens_per_s_gain_pct
+12.76% = research/branch_judge_20261209/gate.json :: arms.always.tokens_per_s_gain_pct
+21.12% = research/branch_judge_20261209/gate.json :: arms.knows.tokens_per_s_gain_pct
49.3% = research/branch_judge_20261209/gate.json :: calls_that_win_nothing_pct
-->

## Where words are lost, and how far 80 prompts can be trusted (`breakdown.py`, `contamination.py`)

**Where words are lost.** Today 73.6% of rounds end because the right word was in the drafter's top 16 and was not picked, and
12.7% because it was not in the top 32. So today the loss is in picking. Under perfect picking from 32 it is in the list: each
word is right 90.5% of the time, and the list weakens along the block, from 99.3% at the first place to 66.7% at the twelfth.

**Contamination.** The judge never scores a prompt it was trained on. The word-pair text does overlap the test: one answer shares
48.0% of its 13-word runs with it, nearly all web-page boilerplate. Without every overlapping answer the gain is 9.54%, not 9.77%.
The prompts have also been used to choose between settings: the best of forty on one half of them gives 12.59% there and
12.37% on the other half.

**Training data.** More prompts for the judge would add little: 9.32% more words from 16 prompts, 9.77% from 64. More text
behind the word pairs would add more: 6.56% from 1,000 answers, 8.03% from 3,000, 9.77% from 10,000, still rising.

**Test data.** With 80 prompts the squeezed 1B's interval is +10.95 to +14.05 tokens/s; 320 would give about +11.75 to +13.37.
That covers chance in the choice of prompts, not MT-Bench being unlike other uses.

<!-- checks
73.6% = research/branch_judge_20261209/breakdown.json :: funnel["today"].rounds_end_pct["in the top 16, left out"]
12.7% = research/branch_judge_20261209/breakdown.json :: funnel["today"].rounds_end_pct["not in the top 32"]
9.77% = research/branch_judge_20261209/breakdown.json :: table_data["10000"]
6.56% = research/branch_judge_20261209/breakdown.json :: table_data["1000"]
9.54% = research/branch_judge_20261209/contamination.json :: tiny_judge_gain_pct.overlapping_text_removed
8.03% = research/branch_judge_20261209/breakdown.json :: table_data["3000"]
90.5% = research/branch_judge_20261209/breakdown.json :: funnel["perfect, top 32"].of_tries_pct.chosen
99.3% = research/branch_judge_20261209/breakdown.json :: position[0].top32_pct
66.7% = research/branch_judge_20261209/breakdown.json :: position[11].top32_pct
9.32% = research/branch_judge_20261209/breakdown.json :: judge_data["16"][0]
+10.95 = research/branch_judge_20261209/breakdown.json :: test_size["80"]["squeezed 1B over today"][0]
+14.05 = research/branch_judge_20261209/breakdown.json :: test_size["80"]["squeezed 1B over today"][1]
+11.75 = research/branch_judge_20261209/breakdown.json :: test_size["320"]["squeezed 1B over today"][0]
+13.37 = research/branch_judge_20261209/breakdown.json :: test_size["320"]["squeezed 1B over today"][1]
12.59% = research/branch_judge_20261209/breakdown.json :: selection.on_the_half_it_was_chosen_on
12.37% = research/branch_judge_20261209/breakdown.json :: selection.on_the_other_half
48.0% = research/branch_judge_20261209/contamination.json :: test_answers_by_share_pct["123"]
-->

## The ceiling for any picker (`ceiling.py`)

At 32 GB/s and 24 rows a perfect picker of the drafter's top 16 words reaches 6.95 tokens per round and 35.68 tokens/s; of its
top 32, 8.042 and 41.28. Picking alone cannot reach 50, which takes 9.74 tokens per round. If the right word were always
listed, the 12-word block would cap it at 63.02.

<!-- checks
6.95 = research/branch_judge_20261209/ceiling.json :: tokens_per_round["16"]
35.68 = research/branch_judge_20261209/ceiling.json :: systems["32"].perfect_tokens_per_s["16"][0]
8.042 = research/branch_judge_20261209/ceiling.json :: tokens_per_round["32"]
41.28 = research/branch_judge_20261209/ceiling.json :: systems["32"].perfect_tokens_per_s["32"][0]
9.74 = research/branch_judge_20261209/ceiling.json :: systems["32"].tokens_per_round_for_50
63.02 = research/branch_judge_20261209/ceiling.json :: systems["32"].perfect_tokens_per_s.always[0]
-->

## The hunch (`look.py`)

**Asked.** The owner's hunch: only a few tree continuations make sense. Is that so, and could word pairs tell them apart?

Yes, partly. At 24 rows 85.5% of guessed words are wasted. Of the wasted ones, 62.7% sit on a path with a pair of
words the target never wrote in 3.5 million words of its own answers, against 31.0% of the accepted ones. The signal is
real and noisy: banning never-written pairs would also ban about a third of the good guesses.

<!-- checks
85.5% = research/branch_judge_20261209/look.json :: rows_24.wasted_pct
62.7% = research/branch_judge_20261209/look.json :: rows_24.wasted_any_pair_never_written_pct
31.0% = research/branch_judge_20261209/look.json :: rows_24.used_any_pair_never_written_pct
-->

**Basis.** Llama-3.1-8B-Instruct, NF4, DFlash + DDTree at 24 rows, 80 MT-Bench first turns, saved lists and answers. Word
pairs from 10,000 unquantized answers to other prompts (run_logs/path_prior_20261208). The tree reproduces the saved
baseline, 4.3428 tokens per round.

<!-- checks
4.3428 = research/branch_judge_20261209/look.json :: rows_24.tokens_per_round
-->

**Limits.** A wasted guess is not always a bad one, since a tree hedges. A pair counts as never written only if its first
word appears at least 20 times in the text. The judge's result is an oracle replay out of fold, on prompts
that have been tuned on before (development tier), not a live decoder. The 0.5 ms scorer charge is assumed: where the
1.6M-entry word table lives on the chip, and what a lookup costs, is open; each extra ms costs about half a point.

**Reproduce.** `OMP_NUM_THREADS=1 python research/branch_judge_20261209/look.py` (seconds), then `judge.py`, `checks.py`, `context.py` and `context_checks.py` (two to three minutes each).
