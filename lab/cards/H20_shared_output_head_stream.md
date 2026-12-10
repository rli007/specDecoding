---
id: H20
title: Stream the output head once per round, shared by the verifier's verdict and the next draft
idea: Read the output table once a round instead of twice
proposed_by: claude
so_far: Estimated at about +4%; untested
cost: Free
thread: 1 row price
serves: lossless-gain
status: idea
rank: 10
updated: 2026-12-08
---

The 128k-entry output head is streamed twice per round, once by the target's verify pass and once by the
drafter's pass: 17.56 ms, 9.0% of a 194.80 ms round (research/attention_slots_20261201/anatomy.csv). From
the idea panel of 2026-12-01 (seven lenses, two critics per idea; raw output in the session's workflow journal, not in the repo): take a provisional verdict from a 512-direction preview of the head plus exact rows for the
preview's best tokens, run the drafter from it, and let one full head stream carry both the target's rows and
the drafter's rows. Both critics: wounded. Their arithmetic, not a result file: about +3.7% per round with a
miss rate near 0.15%, only 0.2 to 0.3 points above the drafter-side head preview of card H10 (e), and at most
about +9.9% with both heads free. Needs exact head rows fetched by index, which Sphinx lacks. First free test:
join the saved head-preview ranks (research/weight_sparse_verify_20261201) with a 24-row DDTree replay and
count misses at the stop tokens.
