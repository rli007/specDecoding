# A small checker in the 1B helper's place: the bound, and the code for the test (2026-12-11, card H35)

No checker worth scoring has been trained. This folder holds what a cheaper reader would be worth, worked out from saved
replays, the code that would test one, and the smoke test of that code (2026-12-11, about $0.10). The run and the laptop
replay below each need the owner's yes.

| File | What it is |
|---|---|
| `bound.py`, `bound.json` | The ceiling: what the saved replays would read if a checker did the 1B's job in c ms a round. Arithmetic, no replay |
| `checker.py`, `sizes.json` | The checker as a model, with a self-test on random numbers, and a count of the numbers each version reads |
| `steps.py` | The run's three steps (record, train, score) as plain functions, with a dry run on a toy target |
| `checker_modal.py` | The Modal job that runs the steps with the 4-bit target and drafter. Smoke-tested; **the run itself has not run** |
| `smoke.json`, `smoke_shards.json`, `spend.json` | The smoke test's report, its two per-shard timing notes copied from the volume, and what it cost |
| `pace.py`, `pace.json` | What the run would take at the pace the smoke test measured |
| `ties.py`, `ties.json` | Ties in the saved drafter lists: why the smoke test's lists came back in another order |
| `replay.py` | The laptop replay that puts the checker's scores into the tree picker's bench. **Not run** |

The bench, the pickers and the 1B results this builds on: [../tree_picker_20261209](../tree_picker_20261209/README.md).

## Summary

**Question.** The best tree picker asks a 4-bit Llama 3.2 1B every round and pays 34.2 ms for it, which leaves it under the
+20% bar. Could a small trained checker that reads only what is already on the chip do the 1B's job for a few ms?

**Answer.** Not known: no checker has been trained. What is known is what one would be worth (old 80 MT-Bench prompts,
tokens/s over today's 24-row tree; the checker's own time is **not priced**, so each figure is "if it took this long"):

- **A checker as good as the 1B and free would read +36.49%** (95% +34.49 to +38.43). Each ms it takes costs 0.67
  points, so it would stay at +20% up to 27.87 ms a round.
- **One that only ranked as well as the 1B, and suggested nothing, would read +29.18% if free** and +20% up to 15.14 ms.
  Ranking alone did not pay for the 1B (+10.14%) only because of the 1B's price.
- **It need not match the 1B.** Keeping 35.5% of the 1B's help reaches +20% if the checker is free, 47.1% at 5 ms,
  58.7% at 10 ms. Passing today's champion with the 1B (+16.79%) takes 22.9% if free and 34.2% at 5 ms.
- **On the fresh locked prompts** the same arithmetic gives +37.38% for a free checker as good as the 1B, and +20% up to
  29.35 ms (pooled, no interval; the champion with the 1B is +17.54% there, the tiny judge alone +12.91%).

| Of the 1B's help, the checker keeps | Free | 2 ms | 5 ms | 10 ms | 15 ms | 20 ms |
|---|---:|---:|---:|---:|---:|---:|
| none: the tiny judge alone, paying for a checker that adds nothing | +10.98% | +9.90% | +8.33% | +5.80% | +3.39% | +1.09% |
| a quarter | +17.32% | +16.18% | +14.51% | +11.84% | +9.28% | +6.84% |
| a third | +19.44% | +18.28% | +16.58% | +13.85% | +11.25% | +8.77% |
| half | +23.68% | +22.48% | +20.72% | +17.89% | +15.20% | +12.62% |
| three quarters | +30.07% | +28.81% | +26.95% | +23.97% | +21.13% | +18.42% |
| all: ranks and suggests as the 1B does | +36.49% | +35.16% | +33.21% | +30.08% | +27.09% | +24.24% |
| *ranks as the 1B does, suggests nothing* | *+29.18%* | *+27.89%* | *+26.00%* | *+22.96%* | *+20.08%* | *+17.32%* |

The first, sixth and seventh rows are saved replays with the helper's time swapped (exact, with intervals in
`bound.json`). The rows between are a straight line between the first and the sixth, a bound and not a replay.

**What the checker would cost is open.** No formula is used for it. Two compiled figures exist for another model, one
decoder layer of the 1B's shape reading 64 rows with a 128-token prefix: the layer alone 1.768 ms, and 6.655 ms with
its embedding, norm and full output head (7.682 ms with the log-softmax). The checker is a different module and narrower
at its main size (33.8 million numbers a round at width 1024, 16.1 MB at 4 bits), so it needs its own compile before
any speed is claimed for it.

<!-- checks
34.2 = research/one_read_checker_20261211/bound.json :: the_1b_helper_ms ~ 0.05
+36.49% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["0"].gain_pct
+34.49 = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["0"].lo95
+38.43 = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["0"].hi95
0.67 = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.points_lost_per_ms
27.87 = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.checker_ms_at_which_it_reads_20_pct
+29.18% = research/one_read_checker_20261211/bound.json :: old_80.arms.ranks_only.gain_pct_at_checker_ms["0"].gain_pct
15.14 = research/one_read_checker_20261211/bound.json :: old_80.arms.ranks_only.checker_ms_at_which_it_reads_20_pct
+10.14% = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.gain_pct
35.5% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.share_pct_needed_for_20_pct["0"]
47.1% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.share_pct_needed_for_20_pct["5"]
58.7% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.share_pct_needed_for_20_pct["10"]
+16.79% = research/one_read_checker_20261211/bound.json :: old_80.the_1b_champion_gain_pct
22.9% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.share_pct_needed_to_equal_the_1b_champion["0"]
34.2% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.share_pct_needed_to_equal_the_1b_champion["5"]
+37.38% = research/one_read_checker_20261211/bound.json :: fresh.locked.keeps_all_gain_pct_at_checker_ms["0"]
29.35 = research/one_read_checker_20261211/bound.json :: fresh.locked.checker_ms_at_which_it_reads_20_pct
+17.54% = research/one_read_checker_20261211/bound.json :: fresh.locked.the_1b_champion_gain_pct
+12.91% = research/one_read_checker_20261211/bound.json :: fresh.locked.tiny_judge_alone_gain_pct
+10.98% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_nothing.gain_pct_at_checker_ms["0"].gain_pct
+9.90% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_nothing.gain_pct_at_checker_ms["2"].gain_pct
+8.33% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_nothing.gain_pct_at_checker_ms["5"].gain_pct
+5.80% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_nothing.gain_pct_at_checker_ms["10"].gain_pct
+3.39% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_nothing.gain_pct_at_checker_ms["15"].gain_pct
+1.09% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_nothing.gain_pct_at_checker_ms["20"].gain_pct
+17.32% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.25"]["0"]
+16.18% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.25"]["2"]
+14.51% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.25"]["5"]
+11.84% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.25"]["10"]
+9.28% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.25"]["15"]
+6.84% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.25"]["20"]
+19.44% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.33"]["0"]
+18.28% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.33"]["2"]
+16.58% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.33"]["5"]
+13.85% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.33"]["10"]
+11.25% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.33"]["15"]
+8.77% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.33"]["20"]
+23.68% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.50"]["0"]
+22.48% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.50"]["2"]
+20.72% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.50"]["5"]
+17.89% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.50"]["10"]
+15.20% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.50"]["15"]
+12.62% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.50"]["20"]
+30.07% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.75"]["0"]
+28.81% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.75"]["2"]
+26.95% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.75"]["5"]
+23.97% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.75"]["10"]
+21.13% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.75"]["15"]
+18.42% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.gain_pct["0.75"]["20"]
+35.16% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["2"].gain_pct
+33.21% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["5"].gain_pct
+30.08% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["10"].gain_pct
+27.09% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["15"].gain_pct
+24.24% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["20"].gain_pct
+27.89% = research/one_read_checker_20261211/bound.json :: old_80.arms.ranks_only.gain_pct_at_checker_ms["2"].gain_pct
+26.00% = research/one_read_checker_20261211/bound.json :: old_80.arms.ranks_only.gain_pct_at_checker_ms["5"].gain_pct
+22.96% = research/one_read_checker_20261211/bound.json :: old_80.arms.ranks_only.gain_pct_at_checker_ms["10"].gain_pct
+20.08% = research/one_read_checker_20261211/bound.json :: old_80.arms.ranks_only.gain_pct_at_checker_ms["15"].gain_pct
+17.32% = research/one_read_checker_20261211/bound.json :: old_80.arms.ranks_only.gain_pct_at_checker_ms["20"].gain_pct
1.768 = research/one_read_checker_20261211/bound.json :: compiled_anchors_for_another_model_ms.one_layer_alone
6.655 = research/one_read_checker_20261211/bound.json :: compiled_anchors_for_another_model_ms.one_layer_with_embedding_norm_and_full_head
7.682 = research/one_read_checker_20261211/bound.json :: compiled_anchors_for_another_model_ms.one_layer_with_head_and_log_softmax
33.8 = research/one_read_checker_20261211/sizes.json :: versions.w1024.all_millions
16.1 = research/one_read_checker_20261211/sizes.json :: versions.w1024.megabytes_at_4_bits
-->

**Basis.** Llama-3.1-8B-Instruct, NF4 target with INT6 inputs, DFlash drafter, 32 GB/s, 64x64 array, Voyager `db08440`.
Baseline: today's DDTree at a fixed 24 rows, replayed on the same prompts. Prompts: the 80 MT-Bench first turns, five
folds, three seeds, tree size chosen out of fold (`../tree_picker_20261209/rescore_per_prompt.json`); these are development
prompts. The fresh figures are pooled arithmetic on card H39's second look at the locked half (validation tier). Evidence,
link by link: tokens are an oracle replay; target and drafter time are compiled (`lab/price.py`); the 1B's time is compiled
with its log-softmax borrowed (`price.helper_ms`); the tiny judge's 0.5 ms and its word-pair table are assumed. So each
figure is a **projection of a hypothetical**: a checker that keeps a stated share of the 1B's help at a stated time. At the
1B's own price `bound.py` returns `rescore.json`'s numbers again, and stops if it does not.

## The checker

One transformer layer that reads a whole draft tree in one pass: the round's first token and 63 guesses, 64 rows, what
the array holds. It never reads the conversation. It reads what the chip already has after the drafter ran: each row's
own token, the drafter's 12 slot states, the target's state at the last token, and the row's ancestors. For each row it
scores the drafter's best 128 tokens for the next slot, plus "none of these". A candidate's score is the row's output
dotted with that token's row of the target's output head, added to the drafter's own log chance; the output projection
starts at zero, so an untrained checker is exactly today's lists. Only the 128 candidates' rows of the head are read
(as Weaver does), never the whole head. What it adds to the tree are its best tokens outside the drafter's top 16.

| Version | Width | Reads the states | Numbers a round | At 4 bits |
|---|---:|---|---:|---:|
| `w256` | 256 | yes | 11.4 million | 5.4 MB |
| `w1024`, the one the kill rule reads | 1,024 | yes | 33.8 million | 16.1 MB |
| `w2048` | 2,048 | yes | 82.1 million | 39.2 MB |
| `w1024_words`, the control | 1,024 | no: tokens and the drafter's lists only | 25.4 million | 12.1 MB |

Each is scored twice: as trained, and with its own weights rounded to 4 bits and its inputs to 6 the way the target's
are. The 4-bit version is the one the kill rule reads, so the checker is not scored at one precision and priced at another.

<!-- checks
11.4 = research/one_read_checker_20261211/sizes.json :: versions.w256.all_millions
5.4 = research/one_read_checker_20261211/sizes.json :: versions.w256.megabytes_at_4_bits
33.8 = research/one_read_checker_20261211/sizes.json :: versions.w1024.all_millions
16.1 = research/one_read_checker_20261211/sizes.json :: versions.w1024.megabytes_at_4_bits
82.1 = research/one_read_checker_20261211/sizes.json :: versions.w2048.all_millions
39.2 = research/one_read_checker_20261211/sizes.json :: versions.w2048.megabytes_at_4_bits
25.4 = research/one_read_checker_20261211/sizes.json :: versions.w1024_words.all_millions
12.1 = research/one_read_checker_20261211/sizes.json :: versions.w1024_words.megabytes_at_4_bits
-->

## The smoke test (2026-12-11)

One Modal A100-80GB for 109 seconds, about $0.10: 8 saved answers, two tiny checkers, the old prompts 81 and 82. It ran to
the end on the first try. Its numbers say whether the job works; they say nothing about the checker.

| Check | Result |
|---|---|
| Do the re-derived questions belong to the saved answers? | Yes. The 4-bit target follows 90% of an answer's tokens at the median and 92% of the first 8; none of the 8 was dropped |
| Do the recomputed drafter lists equal the saved ones? | The first choice does in all 3,636 slots, and every saved token is among the 128 recomputed. The 16 best came back in the saved order in only 14.4% of slots |
| Does a guess on the true branch score the same inside a tree? | Yes, to 0.008 in log chance, as trained |
| Does the rounding of the checker to 4 bits run? | Yes, for both checkers |
| Does one-pass reading agree with token-by-token writing? | **Only on 86.9% and 92.4% of the tokens** of the two old prompts |

- **The order of the lists is most likely ties.** The scores are bfloat16, which has few distinct values: 96.1% of those
  slots have two tokens with exactly the same saved log chance among the 17 best, and `torch.topk` does not fix the order
  of ties (`ties.py`). That supports the explanation and does not prove it, so the run now also compares the log chance
  of every saved token. The bench is not affected either way: scores are matched by token, not by rank.
- **One-pass reading is not the target that wrote the test's answers.** Reading a text in one pass, the 4-bit target
  picks a different next token from the token-by-token target about one time in ten, and its state at the deepest layer
  the drafter taps differs (cosine 0.97). The drafter's first choice from those states was the same at every place
  compared. So a training label is right for the test's target about nine times in ten, about as often as the
  unquantized target's own text is. It is the sensitivity to how a pass is laid out that cards H01 and H15 found.
  Recording token by token is not an option at this budget: the saved answers were written at about 8 tokens a second.
- **The drafter's top 128 held 89% of the target's tokens,** against 72% for its top 16, on 32 places only.
- **Pace.** After a one-time warm-up of 15 seconds the target reads an answer in 0.11 s and a drafter pass takes 0.023 s.
  The job's own projection averaged the warm-up in and read $7.05 for the run; that is wrong, and the job now reports
  the pace after the first shard.

<!-- checks
109 = research/one_read_checker_20261211/smoke.json :: seconds.all ~ 0.5
$0.10 = research/one_read_checker_20261211/spend.json :: jobs[0].estimated_usd
90% = research/one_read_checker_20261211/smoke.json :: record.agreement_median * 100 ~ 0.5
92% = research/one_read_checker_20261211/smoke.json :: record.first_8_tokens_agreement_mean * 100 ~ 0.5
3,636 = research/one_read_checker_20261211/smoke.json :: score.drafter_lists_against_the_saved_ones.same_first_choice
14.4% = research/one_read_checker_20261211/ties.json :: smoke_test_same_order_pct
0.008 = research/one_read_checker_20261211/smoke.json :: score.largest_gap_between_tree_and_single_branch.w256 ~ 0.0005
86.9% = research/one_read_checker_20261211/smoke.json :: score.one_pass_target_against_token_by_token[0].next_token_agreement * 100 ~ 0.05
92.4% = research/one_read_checker_20261211/smoke.json :: score.one_pass_target_against_token_by_token[1].next_token_agreement * 100 ~ 0.05
96.1% = research/one_read_checker_20261211/ties.json :: slots_with_a_tie_pct
0.97 = research/one_read_checker_20261211/smoke.json :: score.one_pass_target_against_token_by_token[0].state_cosine_mean ~ 0.005
el: _ = run_logs/dflash_topk_sphinx_20261113/resource.json :: elapsed_seconds
tk: _ = run_logs/dflash_topk_sphinx_20261113/summary.json :: topk_seconds
pos: _ = run_logs/dflash_topk_sphinx_20261113/summary.json :: positions
8 = calc :: pos / (el - tk) ~ 0.5
89% = research/one_read_checker_20261211/smoke.json :: train.the_targets_token_is_in_the_drafters.top_128 * 100 ~ 0.5
72% = research/one_read_checker_20261211/smoke.json :: train.the_targets_token_is_in_the_drafters.top_16 * 100 ~ 0.5
32 = research/one_read_checker_20261211/smoke.json :: train.places
15 = research/one_read_checker_20261211/pace.json :: warm_up_seconds_once ~ 0.5
0.11 = research/one_read_checker_20261211/pace.json :: target_seconds_an_answer ~ 0.005
0.023 = research/one_read_checker_20261211/pace.json :: drafter_seconds_a_place ~ 0.0005
$7.05 = research/one_read_checker_20261211/pace.json :: the_jobs_own_projection_usd_with_the_warm_up_averaged_in
-->

## The test, and what it costs

1. **Smoke test: done** on 2026-12-11, about $0.10 (above).
2. **The run** (Modal, one A100-80GB; the time limit caps it at $5.40). The 4-bit target reads saved answers of card H06
   after their questions; at 16 places in each the 4-bit drafter guesses 12 tokens ahead; four checkers are trained; each
   reads the saved 63 guesses at every position of the 80 old prompts. At the measured pace the start-up, the recording
   and the scoring take 27.5 minutes ($1.35) for 2,500 answers and 47.4 minutes ($2.33) for 5,000. Training four checkers
   at full size was not timed; my guess is 10 to 20 minutes for 2,500 answers and twice that for 5,000. So about $2 to
   $2.50 with 2,500 answers, or $3.50 to $4.30 with 5,000. The width-1024 checker, which the kill rule reads, is always
   trained; if training runs long the job skips the later ones so that scoring keeps its time, and says so.
3. **Replay** (laptop, about ten minutes, no money). `replay.py` puts the scores into the tree picker's bench in the 1B's
   place, charged no time, and reads the kill rule of card H35.
4. Only if the kill rule is not met: **a compile of the checker** (laptop, minutes), then the open half of the fresh
   prompts, then the card's one look at the locked half.

<!-- checks
$0.10 = research/one_read_checker_20261211/spend.json :: jobs[0].estimated_usd
27.5 = research/one_read_checker_20261211/pace.json :: plans["2500"].timed_parts_minutes
$1.35 = research/one_read_checker_20261211/pace.json :: plans["2500"].timed_parts_usd
47.4 = research/one_read_checker_20261211/pace.json :: plans["5000"].timed_parts_minutes
$2.33 = research/one_read_checker_20261211/pace.json :: plans["5000"].timed_parts_usd
$5.40 = research/one_read_checker_20261211/pace.json :: time_limit_usd
-->

## Limits

- **Nothing is trained.** The table says what a share of the 1B's help would be worth, not that a small checker keeps
  any. Rows between "none" and "all" are a straight line between two replays.
- **The checker's time is not priced.** It needs its own compile, of a module like the drafter's
  (`../fig2_sphinx_calibrated_20261103/profile_dflash_drafter.py`), which is not written. The two compiled figures quoted are
  for a wider layer of another model with a full output head; they are anchors, not its price. The 2.44 ms on card H35
  before today was a formula and is withdrawn.
- **Other work a round would add is not priced either:** gathering 1,536 rows of the output head and 64 word
  embeddings, finding the drafter's top 128 and the checker's top 4, and the second tree build.
- **The tiny judge's 0.5 ms and its word-pair table are assumed**, as everywhere in the tree picker; the table has no
  place on the chip yet. The checker arms keep the tiny judge, so they inherit this.
- **Same output is assumed, not shown** (CLAIMS.md B2): no decoder that verifies a tree in one pass has matched the
  sequential 4-bit text.
- **The old 80 prompts are worn**, and the fresh figures are a second look with no interval.
- **The training text is not the test's kind of text in three ways.** The answers were written by the unquantized target
  and are read by the 4-bit one. They are read in one pass, where the saved answers of the test were written one token at
  a time, and the 4-bit rounding of attention depends on that: in the smoke test the two agreed on 86.9% and 92.4% of
  the tokens of two old prompts, so about one training label in ten is not what the test's target would write, and the
  target's state the checker reads is shifted. And there are a few thousand answers where Weaver used 300,000.
- **The checker can only add tokens from the drafter's top 128.** The 1B could add any token. In the smoke test's 32
  places the top 128 held 89% of the target's tokens; the run counts it on all of them.
- **The 4-bit checker is rounded after training,** not trained at 4 bits.
- **What ran:** `bound.py`; the model's self-test on random numbers; a dry run of the three steps on a toy target and
  drafter with random weights; and the smoke test, which took the Modal job end to end at toy size. Added after the smoke
  test and exercised only in the dry run: the comparison of saved log chances, the comparison of drafter states, the
  time guards in training and the order of the models. No checker of a size worth scoring has been trained.
- **Only 32 GB/s.**

## Reproduce

```bash
python3 research/one_read_checker_20261211/bound.py                                   # the ceiling: arithmetic, seconds
OMP_NUM_THREADS=1 python3 research/one_read_checker_20261211/checker.py --self-test   # the model on random numbers
OMP_NUM_THREADS=1 python3 research/one_read_checker_20261211/checker.py --sizes
OMP_NUM_THREADS=1 python3 research/one_read_checker_20261211/steps.py --dry           # the three steps on a toy target
MODAL_PROFILE=ryan10035869 modal run --env main research/one_read_checker_20261211/checker_modal.py --smoke   # ran 2026-12-11, about $0.10
python3 research/one_read_checker_20261211/pace.py                                    # the run's pace, from the smoke test
OMP_NUM_THREADS=1 python3 research/one_read_checker_20261211/ties.py                  # ties in the saved lists
# Each line below is a run and needs the owner's yes:
MODAL_PROFILE=ryan10035869 modal run --env main research/one_read_checker_20261211/checker_modal.py                  # 2,500 answers
MODAL_PROFILE=ryan10035869 modal run --env main research/one_read_checker_20261211/checker_modal.py --answers 5000   # or twice the text
OMP_NUM_THREADS=1 python3 research/one_read_checker_20261211/replay.py
```
