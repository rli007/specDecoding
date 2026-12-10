# Planning the four-arm accuracy test (2026-12-09, card H29)

**Question.** What would it take to learn whether 4-bit weights and loose acceptance lose quality on the same words?

**Answer.** About $0.50 for a first look and $3.50 for 200 problems; accuracy alone needs far more. At the harness's
saved speed one problem in all four arms takes 17.5 s. All 1,319 GSM8K problems would cost $18.83 and still leave 3.4
points either side on the interaction, by simulation; 200 problems leave 8.7. The 16 questions already judged in all
four arms lean against the idea: the interaction is -0.44 (-1.56 to +0.50) at 32 rows and -0.19 at 64.

<!-- checks
17.5 = research/four_way_accuracy_20261209/plan.json :: seconds_per_problem_all_arms
$18.83 = research/four_way_accuracy_20261209/plan.json :: by_problems["1319"].usd
3.4 = research/four_way_accuracy_20261209/plan.json :: by_problems["1319"].interaction_half_width_points
8.7 = research/four_way_accuracy_20261209/plan.json :: by_problems["200"].interaction_half_width_points
-0.44 = research/four_way_accuracy_20261209/plan.json :: saved_four_way.N32D7K4.interaction
-1.56 = research/four_way_accuracy_20261209/plan.json :: saved_four_way.N32D7K4.lo95
+0.50 = research/four_way_accuracy_20261209/plan.json :: saved_four_way.N32D7K4.hi95
-0.19 = research/four_way_accuracy_20261209/plan.json :: saved_four_way.N64D7K10.interaction
-->

**Basis.** Llama-3.1-8B-Instruct, BF16 and NF4/INT6 targets, EAGLE-3, A100 at $2.94 an hour; GPT-4o judge scores of
November 17.

<!-- checks
$2.94 = research/four_way_accuracy_20261209/plan.json :: usd_per_hour
-->

**Limits.** 200 tokens per answer is assumed. The simulation draws each arm's answer independently, which is cautious.
The strict arms of the judged data are plain decoding, the loose arms tree decoding.

**Reproduce.** `python research/four_way_accuracy_20261209/plan.py`
