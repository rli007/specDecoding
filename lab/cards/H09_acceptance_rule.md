---
id: H09
title: A relaxed acceptance rule that spends accuracy where it is cheap
idea: A smarter typical-acceptance rule
proposed_by: owner
so_far: Typical acceptance gives 12 to 26% more words a round, but changes the answers
cost: Not priced
thread: 2 make rows pay (lossy)
serves: lossy-curve
status: idea
rank: 9
updated: 2026-11-30
---

Typical acceptance adds 12% to 26% tokens per round at every tree size, with 7% to 10% of output tokens
differing from the target's choice, and coding answers lose quality (CLAIMS.md A9, A12). A better rule would
buy more tokens per changed token, or change tokens only where quality does not suffer. It cannot be designed
offline today: no saved run recorded the target's probability per verified node. Depends on H02.

Read beyond the abstract on 2026-12-01 (records `adaptivespec`, `approximate-sd`, `length-inflation-study`): a
probability-ratio rule and an error-budget rule are published with results on Llama-3.1-8B, and a study of
12 model pairs finds that relaxed rules lengthen completions by more than they speed up rounds. A new rule
has to beat those two and report completion length, not only tokens per round.

Recorded 2026-12-08 from the 2026-12-01 idea panel ("margin acceptance calibrated to the quantized target's own noise floor"). Both critics: wounded. The rule is published (`adaptivespec`, `approximate-sd` read; `mars` abstract), and the noise-floor criterion is weak: card H15 found the floor comes from batch-shape arithmetic that exact hardware may not have. Critics' estimate: +2.4% to +4.6% tokens per round at a gap of 0.69 logits, lossy. A free offline replay on the 32 prompts with float32 top-16 traces (run_logs/weight_sparse_verify_20261201/target_v2) would count rescuable stops.

Recorded 2026-12-09: letting the drafter break the quantized target's ties does not recover the unquantized model's
choices (at most 0.38 points of agreement, an upper bound; research/drafter_memory_20261209).

<!-- checks
0.38 = research/drafter_memory_20261209/summary.json :: best_fidelity_upper_bound_points
-->

Recorded 2026-12-09, a new angle (research/accept_then_check_20261209): 50.69% of the words a loose rule changes sit
where the 4-bit target already differs from the unquantized model, against 10.66% of all words. If the two quality
losses overlap, 4-bit weights plus loose acceptance cost less quality than the two added up. Test: four arms
(unquantized or 4-bit, strict or loose) on problems with checkable answers, reporting accuracy, answer length and time
to a finished answer. Not run. Loose acceptance also replaces rows instead of making them pay (6.78% more tokens from
24 to 64 rows, against 7.22% strict).

<!-- checks
50.69% = research/accept_then_check_20261209/rows.json :: changed_where_targets_already_differ_pct
10.66% = research/accept_then_check_20261209/rows.json :: all_words_where_targets_differ_pct
6.78% = research/accept_then_check_20261209/rows.json :: loose_24_to_64_pct
7.22% = research/accept_then_check_20261209/rows.json :: strict_24_to_64_pct
-->

Recorded 2026-12-09, the strongest use of a loose rule so far (card H32, exploratory): let the 4-bit model write and the
unquantized model check, passing words within half a logit of its own choice. The replay gives +26.43% tokens/s over an
unquantized DFlash decoder allowed the same leniency, at 32 GB/s. Quality unmeasured. Later the same day it tied simpler rivals at the same share of differing words, and H32 closed.

<!-- checks
+26.43% = research/flip_rate_20261209/tolerant.json :: ["0.5"]["32"].against_lenient_rival.gain_pct
-->
