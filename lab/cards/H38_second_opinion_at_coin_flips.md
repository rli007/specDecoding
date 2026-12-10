---
id: H38
title: Where the 4-bit target nearly ties, let a small second model break the tie
idea: When 4-bit Llama is nearly tied between two words, let a small model decide
proposed_by: claude
so_far: 22% of rounds end at such a near tie; quality untested
cost: Not priced
kind: hypothesis
thread: 2 make rows pay (lossy)
serves: lossy-curve
status: idea
rank: 8
updated: 2026-12-09
---

From the 2026-12-09 brainstorm. Lossy. A round ends at a word where the 4-bit target's own top two were within half a logit
22.3% of the time, against 11.3% of words overall (48 prompts, the three-evidence judge). Four-bit weights blur exactly those
calls (card H30), so the target's choice there is close to a coin flip. Accept the draft's word at a near tie when a small
second model prefers it too. Different from typical acceptance (card H09), which asks only the target. The target stays the judge
everywhere else. Needs graded answers, and card H29's finding that loose acceptance may cost quality still stands.

<!-- checks
22.3% = research/branch_judge_20261209/offshoots.json :: near_tie.round_ends_pct["0.5"]
11.3% = research/branch_judge_20261209/offshoots.json :: near_tie.all_words_pct["0.5"]
-->
