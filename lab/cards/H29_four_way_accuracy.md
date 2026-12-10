---
id: H29
title: Does loose acceptance cost less quality once the target is already quantized?
idea: Test whether loose acceptance hurts less on a 4-bit model
proposed_by: both
so_far: Planned; you said not now
cost: About $0.50
kind: hypothesis
thread: 2 make rows pay (lossy)
serves: lossy-curve
status: framed
rank: 6
updated: 2026-12-09
owner:
ceiling: Not a speed ceiling. If the two losses overlapped fully, loose acceptance would be free on a 4-bit target and its +21.2% to +22.6% tokens per round (NF4 EAGLE-3 trees, CLAIMS.md A12) would come at no extra quality cost. The only saved four-arm data lean the other way: an interaction of -0.44 judge points on 16 questions (-1.56 to +0.50).
prediction: Written before any run. Stage A: I give 25% that loose acceptance adds at least 20% less surprise on the 4-bit target than on the original. Stage B, 200 GSM8K problems: loose acceptance on the 4-bit target changes accuracy by -5 to 0 points, lengthens answers by 0% to 10%, and shortens the time to a finished answer by 5% to 15% on the Sphinx projection.
kill_if: Stage A: the surprise loose acceptance adds on the 4-bit target is not at least 20% below what it adds on the original (point estimate). Stage B: the 95% interval of that difference includes zero, or the time to a finished answer improves by under 5%.
next: Stage A, one short Modal A100 run, my estimate $0.50; needs the owner's yes and a small scoring script.
prior_art: revisiting-lossy-verification-in-specula, length-inflation-study, adaptivespec, approximate-sd, qspec
evidence: research/four_way_accuracy_20261209
---

## Mechanism

Half of the words a loose rule changes sit where 4-bit weights had already changed the target's choice (card H09).
If both errors hit the same words, using both costs less quality than the two losses added. No term of the speedup
moves; what moves is the quality price of the +21% to +23% tokens per round that loose acceptance already gives.

## Ceiling

Four arms: original or 4-bit target, strict or loose acceptance, same EAGLE-3 tree. The interaction is the loss from
loose acceptance on the 4-bit target minus the same loss on the original; positive means overlap. Saved judge scores
on 16 questions give -0.44 at 32 rows (-1.56 to +0.50) and -0.19 at 64 rows, both intervals including zero. That is weak evidence
against the idea.

<!-- checks
-0.44 = research/four_way_accuracy_20261209/plan.json :: saved_four_way.N32D7K4.interaction
-1.56 = research/four_way_accuracy_20261209/plan.json :: saved_four_way.N32D7K4.lo95
+0.50 = research/four_way_accuracy_20261209/plan.json :: saved_four_way.N32D7K4.hi95
-0.19 = research/four_way_accuracy_20261209/plan.json :: saved_four_way.N64D7K10.interaction
-->

## Prior art

`revisiting-lossy-verification-in-specula` and `length-inflation-study` (read) measure loose rules, the second on answer
length; `adaptivespec` and `approximate-sd` (read) are the strongest rules; none reports a quantized target in what we
read. `qspec` (read) quantizes but verifies strictly. One web search on 2026-12-09 found no study of the two errors
together; a paper titled "When Is a Draft Accepted?" gives theory for relaxed rules and should be read first.

## Plan

Accuracy alone cannot settle this. By simulation, all 1,319 GSM8K test problems give an interval of about 3.4 points
either side on the interaction. So the main measure is **surprise**: the original model's average negative
log-probability per token of each arm's answer. Accuracy, answer length and projected time to a finished answer sit beside it.

1. Stage A (about $0.50). Score the 16 questions whose answers are saved in all four arms.
2. Stage B (about $3.50). 200 GSM8K test problems in all four arms: $2.85 of decoding plus a smoke test. Tree
   `N32_D7_K4`, typical acceptance at the saved setting (0.7, 0.09, 0.3). Needs a problem-file option and an answer checker.
3. Stage C (about $16 more, a separate yes). The other 1,119 problems, only if Stage B passes.

<!-- checks
3.4 = research/four_way_accuracy_20261209/plan.json :: by_problems["1319"].interaction_half_width_points
$2.85 = research/four_way_accuracy_20261209/plan.json :: by_problems["200"].usd
-->

## Log

- 2026-12-09: framed at the owner's request ("Yes, plan it"). Cost and sample size from saved data; nothing run.
