---
id: H09
title: A relaxed acceptance rule that spends accuracy where it is cheap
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
