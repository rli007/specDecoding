---
id: H22
title: Two trees per weight stream: a second request, or a second answer frontier, in the idle rows
idea: Use the idle rows for a second answer
proposed_by: claude
so_far: Untested
cost: Free to start
thread: 2 make rows pay
serves: lossy-curve
status: idea
rank: 14
updated: 2026-12-08
---

At the best tree size 40 of the 64 rows are idle. From the idea panel of 2026-12-01 (seven lenses, two critics per idea; raw output in the session's workflow journal, not in the repo): fill them with a second tree, either from a
second request (batching) or from a second, independent part of the same answer (a skeleton-style split).
Both critics: wounded. Their arithmetic, not a result file: a second request's own key and value cache costs
about 15 to 17 ms per pass, so each request gets about 17% slower while aggregate throughput rises about
+60%; that is batching, not a per-request gain. The split-answer form is lossy and needs a judged quality
score (tools/judge_typical_turn1.py). Free first step: a table of 1 to 4 streams at 16 to 32 rows each
through lab/price.py; then, with the owner's approval, one judged GPU run of a skeleton prompt on the 80
MT-Bench first turns.
