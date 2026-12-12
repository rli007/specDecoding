# Why does live tree decoding differ from sequential decoding, and can it be made equal?

Card: [H01](../../lab/cards/H01_exact_tree_verification.md). The hardware half of the answer is a question
for the mentors: card [H17](../../lab/cards/H17_row_independent_arithmetic.md). An independent audit on
2026-12-01 changed the wording of this page.

## Question

Every "lossless" NF4 number in CLAIMS.md is an oracle replay: it assumes a tree verifier that accepts
exactly the tokens sequential decoding would produce. The live decoder built so far does not: it matched
sequential text on 1 of 5 prompts (CLAIMS.md B2). Is that the decode loop, the way tree rows share a
quantization block, or the simulation's arithmetic?

## Answer

Mostly the last two, each shown by its own control; a float32 residual remains unexplained. The row-local
decode loop is exact, and it reaches the oracle replay's acceptance.

| Decoder, 5 prompts, 160 tokens | Intermediates | Same text as sequential | First difference at token | Sequential top-two margin there (float32 recompute) |
|---|---|---:|---|---|
| Packed: all 24 rows in one pass (today's decoder) | bfloat16 | 1 of 5 | 3, 15, 27, 23 | 0.568, 0.225, 0.037, 0.055 |
| Row-local, rows of one tree depth together | bfloat16 | 1 of 5 | 12, 44, 27, 23 | 0.149, 0.107, 0.037, 0.055 |
| Row-local, one row per call | bfloat16 | **5 of 5** | none | |
| Packed (second look, added after the bfloat16 results) | float32 | 1 of 5 | 17, 7, 5, 11 | 0.256, 0.358, 0.050, 0.358 |
| Row-local, rows of one tree depth together (second look) | float32 | 2 of 5 | 90, 77, 39 | 0.157, 0.138, 0.767 |

"Row-local" gives every tree row exactly the keys sequential decoding would have given it: the committed
prefix, its own ancestors and itself, at their sequential positions, so that no row shares a quantization
block with a token it cannot see.

At prompt 127 sequential decoding chose its float32 runner-up (a near-tie on its own bfloat16 logits), and
both tree decoders chose a third token. The margins are float32 recomputations of decisions made on the
model's own bfloat16 logits, which differ from them by a few hundredths of a logit.

1. **The row-local decode loop is exact.** With real drafts, a real 24-row tree, the verifier's own choices
   and real commits, the row-local decoder with one row per call wrote the sequential answer token for token
   on all 5 prompts, committing 633 tokens in 138 rounds, exactly the oracle replay's count on these prompts
   (CLAIMS.md A15). Drafting and acceptance are exact, and so are the row-local decoder's own cache and
   positions. The packed decoder's tree mask, position ids and cache compaction are not tested by this.
2. **Sharing a pass changes the result for a real reason.** With float32 intermediates a step repeated as
   32 identical rows reproduced the single step on 160 of 160 steps, so for identical rows batch shape is out
   of the picture. Twelve consecutive tokens in one pass (a chain; float32; 4 validation prompts) still
   changed 11.51% of the choices, from 5.03% to 15.09% by prompt. The likely cause is the quantizer scaling
   attention values in blocks of 64 keys, so a row's ancestors share a block with later rows; no run
   quantizes the value operand per row to confirm it. The rate for a packed 24-row tree pass was not measured.
3. **The call's shape adds a cause of its own.** In bfloat16 the same step as 32 identical rows changed
   6.10% of 1,148 choices, although no row shares anything with another. It never changed a choice whose
   top-two margin was above 2 logits (0 of 740) and changed 5 of 171 between 1 and 2. Shape-dependent greedy
   output has also been published on a floating-point NPU (`in-call-kv-repair`, read: Table 2, Sections 6
   and 7). When the rows of a tree depth are evaluated together the streams still part (bfloat16 4 of 5
   prompts, float32 3 of 5), later than for the packed decoder. In bfloat16 this fits the batch-shape effect,
   which the 16-level rounding of every linear input except the head's amplifies (CLAIMS.md A17). In float32
   the cause was not isolated, and no float32 one-row-per-call run was made.

So exactness needs three things. The open tail of each row's key list has to be scaled for that row alone;
each row's arithmetic must not depend on which other rows are in the pass; and a row computed in the matrix
array must give the same logits as the plain one-row step, which on Sphinx runs on a different unit (the
MVU). Whether the chip has the last two is an open question (card H17). With the kernels used here a GPU
batch does not have the second; a batch-invariant kernel run depth by depth with row-local keys would be a
cheaper simulated control (`llm-42`, abstract only, claims determinism with a fixed-shape reduction
schedule). The oracle replays in CLAIMS.md remain projections. Their acceptance is reached by a working
decoder, the row-local one, but it makes one target call per tree row (24 per round). No decoder that
verifies a round in one pass, the cost the projections charge, has been shown exact; today's packed decoder
matched on 1 of 5 prompts.

Against the card's prediction (bfloat16, rows of a depth together): 2 to 4 of 5 prompts predicted to match,
1 observed; every remaining first difference predicted under a margin of 0.1, two of four were above (0.149
and 0.107). The kill rule (two or more first differences at a margin of 0.5 or more) is not met: none. The
packed decoder, without per-row scales, has one such difference (0.568), so the rule would not have fired
without the change either; on these prompts it does not test per-row scales.

<!-- checks
633 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_row_local_one_at_a_time.emitted_tokens
138 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_row_local_one_at_a_time.rounds
5.03% = research/exact_tree_verify_20261201/summary.json :: repeated_steps.fp32_windows.changed_choice_pct_by_prompt["115"] ~ 0.005
15.09% = research/exact_tree_verify_20261201/summary.json :: repeated_steps.fp32_windows.changed_choice_pct_by_prompt["85"] ~ 0.005
1 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_packed.same_as_sequential
0.568 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_packed.largest_margin_at_a_first_difference ~ 0.0005
0.149 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_row_local.largest_margin_at_a_first_difference ~ 0.0005
5 = research/exact_tree_verify_20261201/summary.json :: free_running.bf16_row_local_one_at_a_time.same_as_sequential
2 = research/exact_tree_verify_20261201/summary.json :: free_running.fp32_row_local.same_as_sequential
0.767 = research/exact_tree_verify_20261201/summary.json :: free_running.fp32_row_local.largest_margin_at_a_first_difference ~ 0.0005
0.358 = research/exact_tree_verify_20261201/summary.json :: free_running.fp32_packed.largest_margin_at_a_first_difference ~ 0.0005
160 = research/exact_tree_verify_20261201/summary.json :: repeated_steps.fp32_batched.steps
11.51% = research/exact_tree_verify_20261201/summary.json :: repeated_steps.fp32_windows.changed_choice_pct ~ 0.005
6.10% = research/exact_tree_verify_20261201/summary.json :: repeated_steps.bf16_batched.changed_choice_pct ~ 0.005
1,148 = research/exact_tree_verify_20261201/summary.json :: repeated_steps.bf16_batched.steps
740 = research/exact_tree_verify_20261201/summary.json :: repeated_steps.bf16_batched.by_margin[5].steps
171 = research/exact_tree_verify_20261201/summary.json :: repeated_steps.bf16_batched.by_margin[4].steps
-->

The per-prompt rows of the table are in [decoders.csv](decoders.csv).

## Basis

Llama-3.1-8B-Instruct with NF4 weights, 16-level (NF4-table) linear inputs, INT6 attention operands and head
input and FP8 E5M3 scales (the repo's `sphinx_mixed` fake quantization, floating-point cache), with the
frozen DFlash drafter, on one A100 through Modal. Free-running decoders: the
five MT-Bench first turns of CLAIMS.md A14 (89, 97, 107, 119, 127), up to 160 tokens, 24-row DDTree, greedy.
The reference in each precision is that precision's own sequential output. Repeated steps and windows:
teacher-forced on saved answers; bfloat16 on 32 prompts (from the
[target study](../weight_sparse_verify_20261201/README.md), same quantized target), float32 on 4 validation
prompts. "Float32" keeps the same quantized weights and the same quantizer and changes only the precision
of intermediate results. Margins are float32 logits recomputed from the output head's quantized input.
Evidence tier: measured.

## Limits

- Five prompts, 160 tokens, one benchmark. The counts are small; the mechanism does not rest on them.
- The one-row-per-call decoder uses the call shape of sequential decoding, so its agreement shows that the
  loop is right. It does not show that one packed pass with per-row tails gives the same numbers; that is
  the claim a chip, or an integer-exact simulator, has to confirm (card H17).
- The float32 repeated-step control used identical rows. A tree depth holds different rows in batches of 1
  to 23, and there float32 results still differ; which operation differs was not isolated.
- The float32 target is a different rounding of the same model: its sequential choices equal the bfloat16
  archive on 86.4% of tokens.
- The row-local rule is simulated depth by depth. Its cost on hardware is not priced: each row needs its own
  requantization of the open value block (up to 63 committed keys plus this round's rows), a per-row value
  multiply over it, and a gather to sequential slots, for 24 rows in every layer (card H17).
- The float32 decoders were a second look at the five prompts, added after the bfloat16 results (validation
  tier under lab/PROTOCOL.md section 3).
- A margin cut does not separate the causes: in float32 windows the block-sharing effect also changes
  choices only at small margins, so counting only high-margin tokens removes the real cause with the noise.

<!-- checks
86.4% = research/exact_tree_verify_20261201/summary.json :: repeated_steps.fp32_choices_equal_to_bf16_archive_pct ~ 0.05
-->

## Reproduce

```bash
MODAL_PROFILE=ryan10035869 modal run --env main research/exact_tree_verify_20261201/modal_exact.py
python research/exact_tree_verify_20261201/summarize.py
```

Two invocations took 625 and 319 seconds of one A100-80GB (the second added the float32 decoders; finished
prompts are reused). Results: `runs/*.json`. Spend: [spend.json](spend.json).
