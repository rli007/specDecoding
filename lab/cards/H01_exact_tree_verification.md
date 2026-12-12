---
id: H01
title: Make quantized tree verification reproduce the sequential output (branch-local scales)
idea: Make tree checking give exactly the same words as one-at-a-time decoding
proposed_by: claude
so_far: Found both causes of the mismatch; the only exact version is slow
cost: None left
thread: exactness
serves: exactness
status: closed
rank: 1
updated: 2026-12-01
owner:
ceiling: No speedup. It turns every NF4 "lossless" number from an oracle projection into a property of a working decoder (CLAIMS.md B2).
prediction: With activation scales computed per row, live 24-row tree verification matches sequential NF4 greedy text on 2 to 4 of 5 prompts (1 of 5 today), and every remaining first divergence has a top-two logit margin under 0.1. My estimate, revised on 2026-12-01 before any run (see Log).
kill_if: With per-row scales, two or more of the five prompts still first diverge at a token whose top-two logit margin is 0.5 or more. Then neither shared scales nor ties explain it; close this and open a card on the numerics.
next: Nothing to run. The hardware half is card H17 (a question for the mentors).
prior_art: dforktree, dominotree, koziev, llm-42, deepseek-v4-tree-adaptation
outcome: answered
result: Row-local keys with the rows of a tree depth evaluated together matched sequential text on 1 of 5 prompts in bfloat16 (2 to 4 predicted) and 2 of 5 in float32; the first differences moved later (tokens 12, 44, 27, 23 against 3, 15, 27, 23 for the packed decoder) and their margins fell to 0.149 at most (all under 0.1 predicted: two of four were above). The kill rule (two or more first differences at a margin of 0.5 or more) is not met, but the packed decoder has one such difference too, so on these prompts the rule does not test per-row scales. With one row per call the same decoder matched on 5 of 5, committing 633 tokens in 138 rounds, the oracle replay's count. The float32 rows were a second look (validation tier).
learned: There are two causes, each shown by its own control, and a float32 residual. Scaling attention values in blocks of 64 keys is the likely real cause (twelve consecutive tokens in one float32 pass change 11.51% of choices on 4 prompts; the rate for a packed tree pass was not measured); and bfloat16 results depend on the call's shape, which the 16-level rounding of linear inputs amplifies, so 32 identical rows already change 6.10% of choices. The row-local decode loop is exact and reaches the replay's acceptance, but at one target call per row; no one-pass decoder has been shown exact. I had expected per-row scales alone to restore most prompts in this simulation; they cannot while rows are batched on a GPU with these kernels.
evidence: research/exact_tree_verify_20261201, research/weight_sparse_verify_20261201
claims: CLAIMS.md B2
---

## Mechanism

A packed tree can place siblings in the same quantization group along the **key-position** axis. In
`tools/eagle3_quantization.py` the linear input quantizer already groups the last feature axis within
each row. In the attention probability–value multiply, however, the right operand is grouped along
its reduction axis (key positions). A masked sibling's value can influence the scale of a visible ancestor.
This is a candidate cause. Kernel shape, accumulation order and cache/position handling also need controls.
Keep committed prefix groups shareable and test ancestor-local values and sequential group boundaries
for the open tail. This card establishes fidelity; any extra work must eventually be priced.

## Ceiling

Not a speed lever. What it buys: the owner's "lossless headline" needs a decoder whose output equals the
sequential quantized target. Today the live full verifier matched sequential text on 1 of 5 prompts while
passing the same 4 of 5 task checks (CLAIMS.md A14), and all six earlier live checks diverged (CLAIMS.md B2,
[report](../../deliverables/eagle_acceptance_20261013/report.md) lines 157-170).

## Prior art

Read on 2026-12-01. The field does not meet token-for-token equality even without quantization:

- `dforktree` (read): about a third of outputs match autoregressive decoding token by token, for every
  speculative method it ran including the plain DFlash chain; the authors blame BF16 reduction order.
- `dominotree` (read): states its claim as "lossless up to floating-point tie-breaking".
- `koziev` (abstract only): reports that exact trajectory match is the minority case under BF16 and holds
  on every prompt under FP32.
- `llm-42` (abstract only): gets determinism by re-verifying under a fixed-shape schedule and rolling back.

So part of our divergence is ordinary numerics at near-ties, and per-row scales can only remove the part
that quantization adds. The claim to aim for is "equal up to ties below a stated margin", with the margin
measured. Two repo notes on this topic were wrong about what their papers say (see the records).



## Plan

1. Completed the saved-data join below. Use the unmodified live tree group `modes.live_original`.
   The first differing token index equals the length of the common prefix.
2. For a proposed live diagnostic, freeze the Q89 prefix and KV. Compare the committed row alone, in a
   padded single path, and with siblings. Hold token positions and ancestor visibility fixed. Record the
   first differing operation, V-group scales and both winners' logits. Repeat on Q127 as the tie control.
   If the effect localizes to key-position grouping, try the branch-local tail and evaluate the five prompts
   in `research/sphinx_quality_20261130/live.py`. Check the original prediction and kill rule above.
3. If it matches, price the per-row scale work with `lab/price.py` and edit CLAIMS.md B2.

## Log

- 2026-11-30: framed from CLAIMS.md B2 and A14. Nothing run. First prediction: at least 4 of 5 prompts match.
- 2026-12-01: prior art read. Prediction lowered before any run: published BF16 decoders already diverge
  from autoregressive output on most prompts, so shared scales cannot be the whole cause. The kill rule was
  restated on margins the same day, also before any run, because the old one (a count of matching prompts)
  overlapped the new prediction; a cold-start reviewer caught that.
- 2026-12-01: joined saved outputs on this development set. The sequential top-two margins at the first
  mismatch were 0.625 (Q89), 0.250 (Q97), 0.125 (Q119) and 0.000 (Q127). Q107 matched to EOS.
  The zero margin describes the sequential leaders; the live token need not be the tied runner-up.
  The positive margins justify tracing the actual operation. This reads the original baseline, before the intervention.
  [Checked log entry](../LOG_1_current.md#first-divergence-margins-in-saved-quantized-verification-traces-2026-12-01-mixed)
- 2026-12-01 (later session): a control changed the plan before any run on this card. In the run for card H13
  one decode step was repeated on the same exact state, alone and as 32 identical rows. Alone it reproduced
  the sequential logits bit for bit. As 32 identical rows, where no token shares a quantization block with
  another, it changed the choice on a tenth of the steps. So batch shape alone moves the output in this
  simulation, before any sibling is involved, and the key-position grouping in this card's Mechanism
  cannot be the whole cause. Running now (approved in this conversation, about $0.75):
  `research/exact_tree_verify_20261201`, the five prompts of CLAIMS.md A14, bfloat16 as before, four decoders:
  sequential, packed, row-local with the rows of a depth evaluated together, and row-local with one row
  per call. The prediction and kill rule above are judged on the row-local decoder with rows evaluated
  together, which is the reading of "scales computed per row" that a single hardware pass would implement.
- 2026-12-01: ran. Five prompts, 160 tokens. Packed decoder: same text as sequential on 1 of 5, first
  differences at margins up to 0.568. Row-local, rows of a depth together: 1 of 5 in bfloat16, largest margin
  at a first difference 0.149; 2 of 5 in float32. Row-local, one row per call: 5 of 5. Controls: in float32 a
  step repeated as 32 identical rows never changed (160 steps), while 12 tokens in one pass changed 11.51%
  of choices; in bfloat16 the 32 identical rows changed 6.10% of 1,148 choices. Closed as answered: the loop
  is exact, key-block sharing is a real cause, and the rest is the simulation's arithmetic. What the chip
  does is card H17.

<!-- checks
0.568 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_packed.largest_margin_at_a_first_difference ~ 0.0005
0.149 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_row_local.largest_margin_at_a_first_difference ~ 0.0005
2 = research/exact_tree_verify_20261201/summary.json :: free_running.fp32_row_local.same_as_sequential
5 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_row_local_one_at_a_time.same_as_sequential
160 = research/exact_tree_verify_20261201/summary.json :: repeated_steps.fp32_batched.steps
11.51% = research/exact_tree_verify_20261201/summary.json :: repeated_steps.fp32_windows.changed_choice_pct ~ 0.005
6.10% = research/exact_tree_verify_20261201/summary.json :: repeated_steps.bf16_batched.changed_choice_pct ~ 0.005
1,148 = research/exact_tree_verify_20261201/summary.json :: repeated_steps.bf16_batched.steps
-->
- 2026-12-01: independent audit of `research/exact_tree_verify_20261201` (six lenses; 27 objections upheld,
  about scope). Fixed in the README, the result and learned lines, CLAIMS.md B2, card H17 and the log: the
  decoder shown exact makes one call per row, so the projections' one-pass cost is not backed by an exact
  decoder; 11.51% is a chain-window rate on 4 prompts; the float32 runs were a second look; the margins are
  float32 recomputations; a third requirement (an array row equals the one-row step on the MVU) was added.
  Prediction and kill rule unchanged.
