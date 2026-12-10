---
id: H39
title: Let the 1B chooser add its own guesses as well as rank the drafter's
idea: The 1B model already works out its own best guesses. Use them, and stop throwing them away
proposed_by: claude
so_far: Untested. Aimed at 88% acceptance per token, where 83.7% is the best now
cost: About $0.10
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: idea
rank: 1
updated: 2026-12-09
---

From the owner's question of 2026-12-09, how to reach 88% acceptance per token. Perfect picking from the drafter's top 16 gives
87.7%, so a picker alone cannot get there; the list has to improve. The squeezed 1B (card H37) reads every guess and computes
its own favourite next tokens at no extra time, and only its scores of the drafter's 16 are kept. About 9 of every 100 tokens
it tries are outside that 16. If its favourites held half of them, acceptance would be near 88%. The run is written, not run:
research/tree_picker_20261209/helper_modal.py (about $0.10, owner's yes). Frame it with a prediction first.

<!-- checks
87.7% = research/branch_judge_20261209/breakdown.json :: funnel["perfect, top 16"].of_tries_pct.chosen
-->
