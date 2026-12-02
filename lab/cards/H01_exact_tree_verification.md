---
id: H01
title: Make quantized tree verification reproduce the sequential output (branch-local scales)
thread: exactness
serves: exactness
status: framed
rank: 1
updated: 2026-12-01
owner:
ceiling: No speedup. It turns every NF4 "lossless" number from an oracle projection into a property of a working decoder (CLAIMS.md B2).
prediction: With activation scales computed per row, live 24-row tree verification matches sequential NF4 greedy text on 2 to 4 of 5 prompts (1 of 5 today), and every remaining first divergence has a top-two logit margin under 0.1. My estimate, revised on 2026-12-01 before any run (see Log).
kill_if: With per-row scales, two or more of the five prompts still first diverge at a token whose top-two logit margin is 0.5 or more. Then neither shared scales nor ties explain it; close this and open a card on the numerics.
next: Isolate the first differing attention operation on the saved Q89 and Q127 prefixes. Compare one-row, padded one-branch and sibling-packed inputs at the same logical positions before trying branch-local quantization.
prior_art: dforktree, dominotree, koziev, llm-42, deepseek-v4-tree-adaptation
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
