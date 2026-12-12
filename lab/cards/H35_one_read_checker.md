---
id: H35
title: A small checker that reads every guess at once, sized for a chip where reading weights is the cost
idea: A small trained model reads all 63 guesses at once, in the 1B helper's place
proposed_by: both
so_far: Smoke test passed; no checker worth scoring is trained yet. A checker as good as the 1B and free would read +36.5%; it needs about a third of the 1B's help to reach +20%
cost: $0.10 spent on the smoke test. The run: about $2 to $2.50 with 2,500 answers, $3.50 to $4.30 with 5,000
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: framed
rank: 3
updated: 2026-12-11
owner:
ceiling: If a checker did all the 1B helper does and took no time, +36.49% tokens/s (+34.49 to +38.43; old 80 prompts, saved replays with the 1B's compiled time taken out). Each ms it takes costs 0.67 points. Ranking as well as the 1B without suggesting, +29.18% if free. The checker's own time is not priced until it is compiled.
prediction: Written on 2026-12-11 before any training; it replaces the prediction of 2026-12-09, which is kept in the Log. Old 80 MT-Bench prompts, five folds, three seeds, tree size chosen out of fold, width 1024 with 4-bit weights, the checker charged no time, tokens/s over today's 24-row tree. Arm B (the champion's recipe with the checker in the 1B's place) reads +14% to +21%, with 5.20 to 5.55 tokens per round. Arm A (its scores only) reads +12% to +17%. The words-only control is 1 to 3 points under arm B. I give 40% that B passes the kill rule, 15% that B reaches +20% if free, and 10% that it is still at +20% once its time is compiled.
kill_if: Arm B, width 1024 at 4 bits, with the checker charged no time, reads under the champion with the 1B at its compiled price on the same prompts (+16.79% tokens/s). Then a checker trained on this little text cannot take the 1B's place at any price; no compile is needed and the card closes.
next: The owner's yes to the run (Modal, one A100-80GB, about $2 to $2.50 with 2,500 answers or $3.50 to $4.30 with 5,000; capped at $5.40). Then a ten-minute laptop replay with its own yes, which reads the kill rule.
prior_art: weaver, graft-dlm, treeflash, trispec-ternary-speculative-decoding-via, treespark, dforktree, specmquant
evidence: research/branch_judge_20261209, research/one_read_checker_20261211
---

Re-framed on 2026-12-11 with the compiled prices of card H39. The framing of 2026-12-09 is in the Log.

## Mechanism

The best tree picker (card H39) asks a 4-bit Llama 3.2 1B every round: it scores the tiny judge's 63 guesses and adds its own
tokens. That gives 6.17 tokens per round against 4.34, but its pass is compiled at 34.2 ms, and the picker ends at +16.79%,
under the bar. The 1B is slow because it reads 128 tokens of conversation with 16 layers.

The 4-bit target already knows what the answer is about, and the drafter has already read its state. So the checker reads
those instead of the conversation, and takes the 1B's place in the same recipe:

1. The tiny judge proposes 63 guesses. With the round's first token that is 64 rows, what the array holds.
2. **The checker**, one transformer layer, reads the 64 rows in one pass. A row sees its own token, its ancestors, the
   drafter's 12 slot states and the target's state at the last token. For each row it scores the drafter's best 128 tokens
   for the next slot, and "none of these". Untrained, its scores are the drafter's own.
3. The tiny judge builds the final tree with the checker's scores as one more clue. The checker's 4 best tokens outside the
   drafter's top 16 join the candidates, and branches it has not read grow by the tiny judge, as with the 1B.
4. The 4-bit target checks the tree as today. Output unchanged: the target decides every token.

Tokens per round rise. Draft ms rise by the checker's pass, which is **not priced**: it reads 33.8 million numbers a round at
width 1024 (16.1 MB at 4 bits), and it needs its own compile. Binding resource: memory traffic, hardly touched, since there is
one read of a small layer and no conversation cache. Control: the same checker with tokens only and no states; if that does
as well, the mechanism is wrong.

<!-- checks
6.17 = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.tokens_per_round ~ 0.006
4.34 = research/one_read_checker_20261211/bound.json :: old_80.today_24_rows.tokens_per_round ~ 0.006
34.2 = research/one_read_checker_20261211/bound.json :: the_1b_helper_ms ~ 0.05
+16.79% = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.gain_pct
33.8 = research/one_read_checker_20261211/sizes.json :: versions.w1024.all_millions
16.1 = research/one_read_checker_20261211/sizes.json :: versions.w1024.megabytes_at_4_bits
-->

## Ceiling

Saved replays of the old 80 prompts with the 1B's compiled time taken out and c ms a round put in
(`research/one_read_checker_20261211/bound.py`; at the 1B's own price it returns `rescore.json` again). Tokens/s over today's
24-row tree, NF4 target, 32 GB/s. The checker's time is not priced, so each column is "if it took this long".

| Of the 1B's help, the checker keeps | Free | 5 ms | 10 ms | 20 ms |
|---|---:|---:|---:|---:|
| none (the tiny judge alone) | +10.98% | +8.33% | +5.80% | +1.09% |
| a third | +19.44% | +16.58% | +13.85% | +8.77% |
| half | +23.68% | +20.72% | +17.89% | +12.62% |
| all: ranks and suggests as the 1B does | +36.49% | +33.21% | +30.08% | +24.24% |
| *ranks as the 1B does, suggests nothing* | *+29.18%* | *+26.00%* | *+22.96%* | *+17.32%* |

The first, fourth and fifth rows are replays (intervals in `bound.json`); "a third" and "half" are a straight line between the
first and the fourth. Reaching +20% takes 35.5% of the 1B's help if the checker is free and 47.1% at 5 ms. Passing the
champion with the 1B takes 22.9% if free. A checker as good as the 1B stays at +20% up to 27.87 ms a round (29.35 ms on the
fresh locked half, pooled). So the ceiling is far over the bar, and the question is how much of the 1B's help a model this
small keeps. Compiled for another model, for scale: one layer of the 1B's shape reading 64 rows costs 1.768 ms, and 6.655 ms
with its embedding, norm and full output head.

<!-- checks
+10.98% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_nothing.gain_pct_at_checker_ms["0"].gain_pct
+8.33% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_nothing.gain_pct_at_checker_ms["5"].gain_pct
+5.80% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_nothing.gain_pct_at_checker_ms["10"].gain_pct
+1.09% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_nothing.gain_pct_at_checker_ms["20"].gain_pct
+19.44% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.33"]["0"]
+16.58% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.33"]["5"]
+13.85% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.33"]["10"]
+8.77% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.33"]["20"]
+23.68% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.50"]["0"]
+20.72% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.50"]["5"]
+17.89% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.50"]["10"]
+12.62% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.50"]["20"]
+36.49% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["0"].gain_pct
+33.21% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["5"].gain_pct
+30.08% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["10"].gain_pct
+24.24% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["20"].gain_pct
+29.18% = research/one_read_checker_20261211/bound.json :: old_80.arms.ranks_only.gain_pct_at_checker_ms["0"].gain_pct
+26.00% = research/one_read_checker_20261211/bound.json :: old_80.arms.ranks_only.gain_pct_at_checker_ms["5"].gain_pct
+22.96% = research/one_read_checker_20261211/bound.json :: old_80.arms.ranks_only.gain_pct_at_checker_ms["10"].gain_pct
+17.32% = research/one_read_checker_20261211/bound.json :: old_80.arms.ranks_only.gain_pct_at_checker_ms["20"].gain_pct
35.5% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.share_pct_needed_for_20_pct["0"]
47.1% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.share_pct_needed_for_20_pct["5"]
22.9% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.share_pct_needed_to_equal_the_1b_champion["0"]
27.87 = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.checker_ms_at_which_it_reads_20_pct
29.35 = research/one_read_checker_20261211/bound.json :: fresh.locked.checker_ms_at_which_it_reads_20_pct
1.768 = research/one_read_checker_20261211/bound.json :: compiled_anchors_for_another_model_ms.one_layer_alone
6.655 = research/one_read_checker_20261211/bound.json :: compiled_anchors_for_another_model_ms.one_layer_with_embedding_norm_and_full_head
-->

## Prior art

- `weaver` (read): the closest. One layer that reads the target's and the drafter's states and the branch, and picks among
  the drafter's tokens. 8.31 against 6.98 tokens per round over DDTree in its best-known setting, unquantized 27B, GPU. It
  reads only its candidates' rows of the output head, which this checker copies.
- `graft-dlm` (read): the tiny word-pair judge. `treeflash` (read): an add-on that sees the previous token.
- `trispec-ternary-speculative-decoding-via` (read): a small model in the middle that may approve tokens unchecked.

**So the checker is not new.** Not found in those papers: how its size trades against speed (Weaver and GRAFT test one size),
or a chip where reading weights is the cost. `specmquant` (read) does use a small model in the middle with a 4-bit
target, on a GPU, because checking a tree there costs compute; so a 4-bit target alone is not new either. The claim available is a measured curve: which picker, at
what size, earns its time on such a chip, from token counts to a 1B model. Cards H06, H34, H37 and H39 already hold five of
its points. `treespark` is still at depth abstract; nothing is compared with it here, and it needs `/survey` first.

<!-- checks
8.31 = lab/papers/weaver.md :: "8.31 against 6.98"
-->

## Plan

All code is in `research/one_read_checker_20261211`. Each step that runs needs its own yes.

| Step | What happens | Cost |
|---|---|---|
| 1. Smoke test | `checker_modal.py --smoke`: 8 answers, two tiny checkers, two old prompts. Times every step and checks the job on itself | ran 2026-12-11, about $0.10 (the cap was $0.98) |
| 2. The run | One A100-80GB. Record: the 4-bit target reads 2,500 of card H06's saved answers after their questions (or 5,000, the owner's choice), and at 16 places in each the 4-bit drafter guesses 12 tokens ahead. Train: width 1024, 1024 with tokens only, then 256 and 2048; 5% of the answers held out. Score: each checker, as trained and at 4 bits, reads the saved 63 guesses at every position of the 80 old prompts | about $2 to $2.50 with 2,500 answers, $3.50 to $4.30 with 5,000; capped at $5.40 |
| 3. Replay | `replay.py` on the laptop: arms A and B in the tree picker's bench, the checker charged no time. Reads the kill rule | ten minutes, no money |
| 4. If not killed | A compile of the checker (laptop, minutes), then the open half of the fresh prompts, then this card's one look at the locked half | to be asked then |

The kill rule reads arm B at width 1024 and 4 bits. The other widths and the control are reported beside it and decide nothing.
What each outcome means, fixed now. Under +16.79%: the card closes. From there to +20%: the checker beats the champion only if
it is cheap, and cannot reach the bar by itself; a compile is the owner's call. At +20% or more: the compile is next, and the
method is at the bar only if the compiled time leaves it there.

**Main risks.** Text: 2,500 answers, where Weaver used 300,000. The answers were written by the unquantized target and are read
by the 4-bit one in a single pass, where the test's answers were written token by token; the job measures how often the two
agree. The checker can add only tokens from the drafter's top 128; the 1B could add any. The 63 guesses are the tiny judge's,
which needs the word-pair table.

<!-- checks
rate: _ = research/fresh_prompts_20261209/spend.json :: rate_usd_per_second
$0.98 = calc :: 1200 * rate
$5.40 = calc :: 6600 * rate
-->

## Log

- 2026-12-09: framed at the owner's request ("Yes, plan it"). Weaver and GRAFT read in full with a second reader first.
- 2026-12-11: **re-framed before any run**, because the card's numbers predate the compiled prices. What it said until today:
  ceiling +29.82% with all of the 1B's help and +19.12% with half, at 24 rows, with the checker charged 2.44 ms by a formula
  (bytes at the memory rate plus multiply-adds); prediction "the judge with the checker's scores commits 4.90 to 5.17 tokens
  per round, +13% to +19% over DDTree against +9.77% without; 60% that it passes the kill rule, 15% that it reaches +20%";
  kill rule "under 3 points of tokens per round over the three-evidence judge (under +12.77% over DDTree)". Three things
  changed. The 1B's own price turned out 5 ms over its formula, so the checker's 2.44 ms is withdrawn and nothing stands in
  for a compile. A 1B that only ranks does not pay at its price; it pays when its own tokens join the tree, so the checker
  is tested in that recipe. And the yardstick is no longer the three-evidence judge at 24 rows but the champion with the 1B.
- 2026-12-11: the ceiling after pricing (free arithmetic, `bound.py`): the Ceiling section above. It is over the bar, so the
  card stays open.
- 2026-12-11: what changed in the design since 2026-12-09, and why. The checker scores the drafter's top 128 a slot through
  the candidates' own rows of the target's output head, where the plan had a 256-number table for every token streamed whole:
  fewer bytes, and it can add tokens the top 16 lacks. Its output goes into the tree picker's bench in the 1B's place, so
  the bench and its scoring are untouched. Each checker is also scored with its own weights at 4 bits. Recording reads each
  answer in one pass, and 2,500 answers fit the budget where the plan said 4,000: the drafter takes 51 ms a pass.
- 2026-12-11: what ran, all free: `bound.py`; the model's self-test on random numbers; a dry run of the record, train and
  score steps on a toy target and drafter with random weights (`steps.py --dry`). No language model was loaded, nothing was
  replayed or compiled, and nothing went to Modal. The Modal glue is untested until the smoke test.
- 2026-12-11: **prediction and kill rule, written before any run:** the two fields at the top of this card. Beside them, for
  the record: on held-out answers the checker's first choice is right more often than the drafter's by 4 to 10 points over
  slots 2 to 6, and at 4 bits it reads within 1 point of the version as trained.
- 2026-12-11: **the ask, in five lines.** *What runs:* the smoke test, `checker_modal.py --smoke`: one Modal A100-80GB for a
  few minutes and a CPU function that fetches the saved answers' questions. *Why this:* it cannot fail the kill rule; it is
  what makes the run that can worth starting. It shows whether the questions still line up with the saved answers, whether
  the recomputed drafter lists equal the saved ones, how often one-pass reading agrees with token-by-token writing, and what
  the run would cost at the measured pace. *Command:*
  `MODAL_PROFILE=ryan10035869 modal run --env main research/one_read_checker_20261211/checker_modal.py --smoke`.
  *Cost:* my estimate $0.30; the time limit caps it at $0.98. *What ends it:* nothing ends the card here. If the questions
  do not line up, or the lists do not come back, the run is not asked for until that is fixed. The run itself (my estimate
  $4 to $5) and the replay are asked for afterwards, each with its own yes; the kill rule is read on the replay.
- 2026-12-11: a finding from card H39's second look that bears on the design, noted before any run. On the locked fresh
  prompts the 1B adds 8 to 24 points over the tiny judge on chat questions and arithmetic, but on summaries it reads +2.22%
  where the tiny judge alone reads +12.07%, and on code +13.79% against +17.23%. The guess there is that the 1B looks back
  128 tokens and cannot see the article. The checker does not read the conversation at all: it reads the target's and the
  drafter's states, which have read the whole prompt. So if that guess is right, the checker should not lose to the tiny
  judge on summaries; if it does, the cause is something else. Nothing tests this until step 4, where the open half is
  scored by source. It changes nothing in the smoke test, the run or the kill rule, which read the old 80 prompts only.
- 2026-12-11: **the smoke test ran**, on the owner's "Yes, run it": `checker_modal.py --smoke`, one A100-80GB for 109 seconds,
  about $0.10 by my estimate (I had said $0.30). It ran to the end on the first try. What it was for, and what it showed:
  - *Do the questions line up with the saved answers?* Yes: the 4-bit target follows 90% of an answer's tokens at the median,
    and none of the 8 answers was dropped.
  - *Do the recomputed drafter lists equal the saved ones?* The first choice in all 3,636 slots, and every saved token is among
    the 128. But the 16 best came back in the saved order in only 14.4% of slots. Most likely ties: 96.1% of those slots have
    two equal saved log chances among the 17 best, and the order of ties is not fixed (`ties.py`). Not proven; the run now
    compares the log chances themselves. The bench matches scores by token, so it is not affected.
  - *How often does one-pass reading agree with token-by-token writing?* **On 86.9% and 92.4% of tokens** of two old prompts,
    with the target's state at cosine 0.97. I had expected near-agreement. So about one training label in ten is not what the
    test's target would write, and the state the checker reads from the target is shifted between training and test. The
    drafter's first choice from the shifted states was unchanged at every place compared.
  - *What does the run cost?* The job's own projection, $7.05, averaged a one-time warm-up of 15 seconds into 8 answers and
    is wrong. At the pace after the warm-up, the start-up, recording and scoring take 27.5 minutes ($1.35) for 2,500 answers
    and 47.4 minutes ($2.33) for 5,000. Training at full size was not timed.
  - Also: the drafter's top 128 held 89% of the target's tokens against 72% for its top 16, on 32 places.
- 2026-12-11: changed in the job after the smoke test, each exercised in the dry run only: the run compares the saved log
  chances and the drafter's states from the two kinds of pass; it reports its pace after the first shard; the width-1024
  checker and its control are trained first, and a later checker is skipped if training runs so long that scoring would lose
  its time. The checker, the labels, the bench and the kill rule are unchanged.
- 2026-12-11: **where this leaves the prediction**, written beside it and not into it (it stays as written before the run).
  The one-pass labels are a weaker teacher than I assumed, and the target's state is shifted at test time. If I wrote the
  prediction today I would give 35% to passing the kill rule, not 40%. The words-only control reads no states, so it will
  show whether the shift hurts. Recording is half the price I budgeted, so twice the text (5,000 answers) fits the money the
  card already asked for; too little text is the card's first named risk. The prediction was written for 2,500 answers.
- 2026-12-11: **the ask for the run, in five lines.** *What runs:* `checker_modal.py`, one Modal A100-80GB: record, train four
  checkers, score the 80 old prompts. Nothing touches the fresh prompts. *Why this:* it is the only way to get a trained
  checker's scores, and the replay that follows it is the first test that can fail the kill rule. *Command:*
  `MODAL_PROFILE=ryan10035869 modal run --env main research/one_read_checker_20261211/checker_modal.py --answers 5000`
  (without `--answers 5000` it reads 2,500). *Cost:* about $3.50 to $4.30 with 5,000 answers, or $2 to $2.50 with 2,500;
  $1.35 to $2.33 of that is measured pace and the rest is my guess for training; the time limit caps either at $5.40. It
  leaves about 9 GB of recordings on the Modal volume. *What ends it:* nothing yet. The laptop replay that follows (ten
  minutes, its own yes) reads the kill rule: arm B at width 1024 and 4 bits under +16.79% closes the card.

<!-- checks
+29.82% = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].gain_pct_if.all
+19.12% = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].gain_pct_if.half
2.44 = research/branch_judge_20261209/checker_price.json :: systems["32"].sizes["1024"].one_read_ms
+9.77% = research/branch_judge_20261209/context.json :: arms.all_24.gain_vs_ddtree_pct
c: _ = research/tree_picker_20261209/h39_price.json :: helper_ms_compiled_64_rows_256_slots
f: _ = research/tree_picker_20261209/h39_price.json :: helper_ms_charged_128_slots
5 = calc :: c - f ~ 0.2
tk: _ = run_logs/dflash_topk_sphinx_20261113/summary.json :: topk_seconds
pos: _ = run_logs/dflash_topk_sphinx_20261113/summary.json :: positions
51 = calc :: 1000 * tk / pos ~ 0.5
rate: _ = research/fresh_prompts_20261209/spend.json :: rate_usd_per_second
$0.98 = calc :: 1200 * rate
+2.22% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.gain_pct
+12.07% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, cnn_dailymail"].judge_look.gain_pct
+13.79% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].suggest_1b_grow.gain_pct
+17.23% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, humaneval"].judge_look.gain_pct
cv: _ = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].suggest_1b_grow.gain_pct
jv: _ = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, vicuna_bench"].judge_look.gain_pct
8 = calc :: cv - jv ~ 0.6
cs: _ = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, svamp"].suggest_1b_grow.gain_pct
js: _ = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups["locked, svamp"].judge_look.gain_pct
24 = calc :: cs - js ~ 0.6
109 = research/one_read_checker_20261211/smoke.json :: seconds.all ~ 0.5
$0.10 = research/one_read_checker_20261211/spend.json :: jobs[0].estimated_usd
90% = research/one_read_checker_20261211/smoke.json :: record.agreement_median * 100 ~ 0.5
3,636 = research/one_read_checker_20261211/smoke.json :: score.drafter_lists_against_the_saved_ones.same_first_choice
14.4% = research/one_read_checker_20261211/ties.json :: smoke_test_same_order_pct
96.1% = research/one_read_checker_20261211/ties.json :: slots_with_a_tie_pct
86.9% = research/one_read_checker_20261211/smoke.json :: score.one_pass_target_against_token_by_token[0].next_token_agreement * 100 ~ 0.05
92.4% = research/one_read_checker_20261211/smoke.json :: score.one_pass_target_against_token_by_token[1].next_token_agreement * 100 ~ 0.05
0.97 = research/one_read_checker_20261211/smoke.json :: score.one_pass_target_against_token_by_token[0].state_cosine_mean ~ 0.005
$7.05 = research/one_read_checker_20261211/pace.json :: the_jobs_own_projection_usd_with_the_warm_up_averaged_in
15 = research/one_read_checker_20261211/pace.json :: warm_up_seconds_once ~ 0.5
27.5 = research/one_read_checker_20261211/pace.json :: plans["2500"].timed_parts_minutes
$1.35 = research/one_read_checker_20261211/pace.json :: plans["2500"].timed_parts_usd
47.4 = research/one_read_checker_20261211/pace.json :: plans["5000"].timed_parts_minutes
$2.33 = research/one_read_checker_20261211/pace.json :: plans["5000"].timed_parts_usd
89% = research/one_read_checker_20261211/smoke.json :: train.the_targets_token_is_in_the_drafters.top_128 * 100 ~ 0.5
72% = research/one_read_checker_20261211/smoke.json :: train.the_targets_token_is_in_the_drafters.top_16 * 100 ~ 0.5
$5.40 = research/one_read_checker_20261211/pace.json :: time_limit_usd
-->
