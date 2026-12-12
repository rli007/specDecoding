---
id: H17
title: Are tree rows computed with arithmetic that does not depend on the other rows, and can a row scale its own tail of keys?
idea: Make each tree row's arithmetic independent of the others
proposed_by: claude
so_far: Needs an answer from the mentors
cost: Free (a question)
kind: question
thread: exactness
serves: exactness
status: parked
rank: 9
updated: 2026-12-01
blocked_on: The compiler's author and the mentors (Jeffrey, Priyanka). (1) In the attention value multiply, are value scales taken per block of 64 keys across everything in the pass, as the compiler's fake quantizer does? (2) Could the open tail of the key list (the keys after the last full block, at most 63 committed plus this round's rows) be scaled per row over that row's own ancestors? (3) Is each row of the array a separate integer datapath, so that a row's result is bit-identical whatever else is in the pass? (4) Does a row computed in the Matrix Unit give the same logits as the plain one-row step on the MVU for the same prefix?
changes: CLAIMS.md B2 and, through it, the DFlash + DDTree NF4 "lossless" numbers in A3 to A5. With yes to (2), (3) and (4) the oracle replays describe a one-pass decoder whose output equals sequential decoding. With no to any of them, live output differs from sequential decoding at a rate not yet measured for a packed tree pass (twelve consecutive tokens in one float32 pass change 11.51% of choices on 4 prompts), and "lossless" has to be restated as equal quality.
next: Ask. A cheaper simulated control exists meanwhile: a batch-invariant (fixed-shape) kernel, run depth by depth with row-local keys (llm-42, abstract only, claims determinism this way). If the answer to (2) is yes, price the per-row tail with one compile: each row's own requantization of the open value block (up to 63 committed keys plus this round's rows), a per-row value multiply over it and a gather to sequential slots, for 24 rows in every layer.
---

## Why this is a question and not an experiment

`research/exact_tree_verify_20261201` settled what a simulation can. A live tree decoder that gives each row
exactly the keys sequential decoding would give it, one row per call, wrote the sequential answer token for
token on 5 of 5 prompts, so the row-local decode loop is exact (at one call per row). Twelve consecutive
tokens in one float32 pass change 11.51% of choices on 4 prompts, likely because attention values are scaled
in blocks of 64 keys and a row's ancestors share a block with rows it cannot see. And a bfloat16 GPU batch
changes results at the last bit, which the 16-level rounding of linear inputs amplifies, so with the kernels
used there the GPU cannot certify a packed pass. The same shape dependence has been published on a
floating-point NPU (`in-call-kv-repair`, read), so question (3) cannot be assumed by construction.

What remains is how the chip computes: the four questions above. They decide whether "lossless" in the
paper means "equal to sequential decoding" or "equal quality".

<!-- checks
5 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_row_local_one_at_a_time.same_as_sequential
11.51% = research/exact_tree_verify_20261201/summary.json :: repeated_steps.fp32_windows.changed_choice_pct ~ 0.005
-->
- 2026-12-08: the owner brought an outside write-up ("Scale-isolated tree packing and axis-aligned INT6
  microscaling", numbered H15 there), predicting that per-row activation scales restore exact agreement. Already
  tested and refuted by H01 (research/exact_tree_verify_20261201): row-local scales matched sequential text on 1
  of 5 prompts in bfloat16, and 32 identical rows still change 6.10% of choices, so batch shape alone moves the
  GPU simulation. The write-up's own pivot rule ("padded rows already diverge: fix the numerics first") points
  here. Only one row per call matched 5 of 5. What is left is a question about the chip, not the simulation:
  the three questions on this card.

<!-- checks
6.10% = research/exact_tree_verify_20261201/summary.json :: repeated_steps.bf16_batched.changed_choice_pct ~ 0.005
-->

