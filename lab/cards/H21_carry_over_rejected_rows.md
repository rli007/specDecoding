---
id: H21
title: Feed the next draft with what the verifier computed on rejected tree rows
idea: Reuse rejected guesses in the next draft
proposed_by: claude
so_far: Published elsewhere at about 9% longer accepted runs; untested here
cost: One GPU run, not priced
thread: 2 make rows pay
serves: lossless-gain
status: idea
rank: 13
updated: 2026-12-08
---

Every verify pass computes target states and logits for all 24 rows, but only the committed path's are
used; the rest are thrown away. From the idea panel of 2026-12-01 (seven lenses, two critics per idea; raw output in the session's workflow journal, not in the repo): give the next DFlash pass the rejected rows' target taps as extra
context (published as `carryover-drafting`, read: +9.4% accepted length and +7.9% speed with DFlash on
Qwen3-4B, after fine-tuning the drafter on 500K prompts). The extra drafter context rows ride the drafter's
existing weight stream, so the charge is small. Both critics: wounded, because it needs drafter fine-tuning
(beyond the small-training budget unless an adapter suffices) and because rejected rows carry less than a
fresh draft. Critics' estimate, not a result: +4% to +10% tokens/s with a fine-tuned drafter. First test: one
GPU recording run that saves, for every tree row, its target top-16 and taps, then an offline replay.
Overlaps with card H19 (both adapt the drafter) and stacks with card H06.
