---
id: H36
title: One model suggests, another chooses: shrink DFlash once something else picks the branches
idea: Shrink DFlash, because it only has to list the right word, not rank it first
proposed_by: claude
so_far: Promising on paper: up to about +20 to 26% if the smaller DFlash keeps 97% of its words
cost: About $5 to $10
kind: hypothesis
thread: 2 make rows pay
serves: lossless-gain
status: idea
rank: 2
updated: 2026-12-09
---

From the 2026-12-09 brainstorm. DFlash lists the right word far more often than it ranks it first: given a branch right so
far, its first choice is right 47.3% of the time and its top 32 hold it 91.5%. Once a picker chooses the branches (cards
H34, H35), DFlash's ranking is spare work, and its layers are most of its 31.48 ms. So train a one- or two-layer DFlash to
list, not to rank, and a checker to choose, each sized by what it costs to read. Priced (nothing trained): two layers and a
checker with a third of the 1B's help, keeping 97% of the words, +19.6% tokens/s; with half, +23.3%; one layer and half, +26.2%.
With the tiny judge alone, two layers, +13.7%. At 90% of the words the two-layer version with a third falls to +11.0%.

Contains cards H33 (thin DFlash) and H35 (checker). Nearby: `dspark` (read), two layers beat five with a small head; a
drafter trained for the whole tree (arXiv 2509.22134) and one with a co-trained ranking head (2605.07243), abstracts seen
2026-12-09. Not found: a drafter sized and trained to list while another model chooses, by reading cost.

<!-- checks
47.3% = research/branch_judge_20261209/offshoots.json :: listed_pct["1"]
91.5% = research/branch_judge_20261209/offshoots.json :: listed_pct["32"]
+19.6% = research/branch_judge_20261209/offshoots.json :: split["2"].checker_third["97"]
+23.3% = research/branch_judge_20261209/offshoots.json :: split["2"].checker_half["97"]
+26.2% = research/branch_judge_20261209/offshoots.json :: split["1"].checker_half["97"]
+13.7% = research/branch_judge_20261209/offshoots.json :: split["2"].tiny_judge["97"]
+11.0% = research/branch_judge_20261209/offshoots.json :: split["2"].checker_third["90"]
-->
