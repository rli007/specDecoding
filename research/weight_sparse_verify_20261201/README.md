# Which target work does a token's decision need?

Cards: [H13](../../lab/cards/H13_weight_sparse_provisional_verification.md) (provisional rounds that stream part
of the FFN, confirmed later) and [H15](../../lab/cards/H15_thin_within_packing_noise.md) (thin the target by no more
than its own evaluation noise). Both close with no gain. The measurements behind them are the useful part.
An independent audit on 2026-12-01 changed the wording of this page.

## Question

On the reference system the feed-forward network (FFN) is 96.96 ms of a 194.80 ms round, 49.8%. Before
cutting anything, measure it: for each token, how much of each layer's FFN does the decision use, can that
part be known before the weights are fetched, and does a pass that carries many tree rows still have
something to skip?

<!-- checks
96.96 = research/weight_sparse_verify_20261201/anatomy.json :: ffn_ms_per_round
194.80 = research/weight_sparse_verify_20261201/anatomy.json :: baseline_round_ms
49.8% = research/weight_sparse_verify_20261201/anatomy.json :: ffn_share_of_round_pct
-->

## Answer

**1. Under a per-token oracle, half of each FFN keeps a token close to its decision; twelve tokens' best
halves cover nearly all of it.** Keeping, for each token, the half of every layer's neurons that contribute
most (an oracle: it needs the whole FFN to choose) moves the output about as far as re-evaluating the
unchanged model does (finding 2): 1.15 times that divergence on test and 1.21 times on validation, with
7.56% of choices differing from the same-batch full model; teacher-forced, no quality score. But the
halves differ from token to token almost as if drawn at random. On the 8 validation prompts, with rows that
are 12 consecutive answer tokens, two rows need 71.04% of the neurons between them, four 88.69%, eight 97.67%
and twelve 99.36%. On the divergence criterion one oracle-chosen set shared by the twelve stays at 1.31
times with three quarters kept and 2.35 times with half. The exact zeros that activation quantization
creates behave the same way: one row lets 16.9% of the layer weights go unfetched with no error at all, four
rows 1.2%, twelve 0.26%.

So the intuition that the model's work is unevenly spread is right for a token and much weaker for a pass.
**For this target, per-token neuron sparsity and speculation compete for the same weight stream.** On the
balanced reference (NF4, 32 GB/s) a stream shared by 24 rows buys 3.36x; no compile prices a thinned
one-row step. The two have been combined on other hardware: `llm-in-a-flash` (read) runs speculative
decoding with 4 draft tokens on its sparse OPT 6.7B and reports 1.4x against 1.58x for the original method
(Section 5.2, which it calls preliminary).

**2. The quantized target is bit-reproducible or it is not reproducible at all.** Repeating one decode step
on the same exact state reproduced the sequential logits bit for bit, 828 times out of 828. Repeating it as
32 identical rows, where no token shares anything with another, changed the choice on 6.16% of steps and
moved some logit by 3.05 at the median. A 12-token window changed 7.03%. Removing the least useful 10% of
neurons, or one whole FFN, or the attention output of four late layers, each landed on the same level
(0.91, 1.10 and 1.13 times the window's divergence). Removing the least useful 1% changed nothing at all,
because those activations were already zero.

Every linear input is rounded to 16 levels with a scale snapped to a coarse grid. A last-bit difference in
a bfloat16 result therefore re-rounds values downstream; after a few layers two evaluations differ by 0.0481
nats on average, a little under half the 0.1120 nats that separate the quantized target from the unquantized
one. The 12-token window mixes two causes: rows of one pass share quantization blocks of 64 keys (a property
of the quantizer), and bfloat16 results depend on batch shape (a property of the GPU; 6.16% of choices change
even for identical rows). The disagreements sit where the target is nearly indifferent:
none of 1,091 tokens with a top-two margin between 2 and 4 logits changed, and 1 of 3,164 above 4.

Two consequences. Token-for-token agreement in this GPU simulation cannot tell an approximation from a
re-evaluation, and the earlier "live tree decoding matched on 1 of 5 prompts" reflects both causes; the
[exactness study](../exact_tree_verify_20261201/README.md) separates them. And an exact decoder needs each
row's arithmetic to be identical to the sequential one; whether the chip's arithmetic is row-independent is
an open question (card H17). A bfloat16 GPU batch is not.

**3. None of the training-free rules tried can be chosen before the fetch and be both safe and worth it.**

| Rule for choosing neurons (half kept unless stated) | FFN weights streamed | Divergence, as a multiple of re-evaluation |
|---|---:|---:|
| Per-token oracle (needs the whole FFN to choose) | 50% | 1.15 |
| Gate projection streamed in full, per token, 75% kept | 83% | 1.25 |
| Gate in full, up projection previewed through 256 directions, per token | 69% | 3.68 |
| Gate projection streamed in full, per token | 67% | 5.26 |
| One set from all earlier tokens of the answer | 50% | 8.43 |
| Gate and up both previewed, per token | 55% | 11.80 |
| One set from the prompt | 50% | 12.22 |
| One fixed set ranked on other prompts | 50% | 12.43 |

The provisional schedule of card H13 loses under every rule: the best one chosen on validation is -17.24% on
the test prompts (-20.16 to -14.42), because every provisional token that a later full pass disagrees with
discards the rest, and even the unchanged model disagrees with itself on 7% of tokens here.

For card H15 the largest saving inside 1.5 times the re-evaluation divergence is the gate-chosen 75%
(validation): +8.84% at unchanged acceptance if each row had its own set. That is a price ratio for a lossy
change, with no quality score, on a per-neuron fetch Sphinx does not have. The other deployable variants
inside the budget save +1.58% (one FFN removed) to +4.23% (the gate-chosen 87.5%). Fractions between 50% and
75% were not run, and the card's +10% bar was written after the 2-prompt smoke run had already priced the 75%
point at about +8.8%, so the closure rests on the union result: a pass of twelve rows needs 99.93% of the
neurons between them. One set shared by the twelve rows, chosen by an oracle, is inside the budget at 75% kept
(1.31 times) and would price at +13.87% if a selector could find it before the fetch; the deployable
version of it is not inside (1.99 times).

**Small things that did fall inside the re-evaluation noise**: the attention output of the two or four least
useful late layers (0.62 and 1.13 times), and one whole FFN (1.10 times). Removing the attention side of
four layers would be worth at most +3.83%. The output head can also be previewed: through 512 directions
fitted on other prompts, the target's chosen token is among the preview's best 1,024 on 99.85% of 3,311
test decisions and among its best 4,096 on all of them. None of this was tested on generated text.

<!-- checks
1.15 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=oracle@0.5 -> kl_over_packing_kl ~ 0.005
1.21 = research/weight_sparse_verify_20261201/budget.csv :: where split=validation, variant=oracle@0.5 -> kl_over_packing_kl ~ 0.005
7.56% = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=oracle@0.5 -> disagreement_pct ~ 0.005
2.35 = research/weight_sparse_verify_20261201/shared_set.csv :: where rows_in_pass=12, variant=oracle_win@0.5 -> kl_over_packing_kl ~ 0.005
3.36x = research/sphinx_vllm_methods_20261113/sphinx_numbers.csv :: where basis="NF4, 32 GB/s", method=DFlash + DDTree, chosen=True -> speedup
1.4x = lab/papers/llm-in-a-flash.md :: "1.4x (speculative decoding with the method) vs 1.58x (original speculative decoding)"
1.58x = lab/papers/llm-in-a-flash.md :: "1.4x (speculative decoding with the method) vs 1.58x (original speculative decoding)"
71.04% = research/weight_sparse_verify_20261201/union.csv :: where variant=oracle@0.5 -> neurons_needed_by_2_rows_pct
88.69% = research/weight_sparse_verify_20261201/union.csv :: where variant=oracle@0.5 -> neurons_needed_by_4_rows_pct
97.67% = research/weight_sparse_verify_20261201/union.csv :: where variant=oracle@0.5 -> neurons_needed_by_8_rows_pct
99.36% = research/weight_sparse_verify_20261201/union.csv :: where variant=oracle@0.5 -> neurons_needed_by_12_rows_pct
16.9% = research/weight_sparse_verify_20261201/summary.json :: skippable_weight_share.test["1"] * 100 ~ 0.05
1.2% = research/weight_sparse_verify_20261201/summary.json :: skippable_weight_share.test["4"] * 100 ~ 0.05
0.26% = research/weight_sparse_verify_20261201/summary.json :: skippable_weight_share.test["12"] * 100 ~ 0.005
828 = research/weight_sparse_verify_20261201/noise.json :: test.same_step_again.alone.steps
same: _ = research/weight_sparse_verify_20261201/noise.json :: test.same_step_again.batched.same_choice_as_sequential
6.16% = calc :: 100 * (1 - same) ~ 0.005
3.05 = research/weight_sparse_verify_20261201/noise.json :: test.same_step_again.batched.median_largest_logit_change ~ 0.005
7.03% = research/weight_sparse_verify_20261201/noise.json :: test.packing_flips_pct
0.91 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=oracle@0.9 -> kl_over_packing_kl ~ 0.005
1.10 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=skipffn@1 -> kl_over_packing_kl ~ 0.005
1.13 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=skipattn@4 -> kl_over_packing_kl ~ 0.005
0.0481 = research/weight_sparse_verify_20261201/noise.json :: test.packing_mean_kl_nats ~ 0.00005
0.1120 = research/weight_sparse_verify_20261201/noise.json :: test.bf16_mean_kl_nats ~ 0.00005
1,091 = research/weight_sparse_verify_20261201/noise.json :: test.packing_flips_by_sequential_margin[4].positions
3,164 = research/weight_sparse_verify_20261201/noise.json :: test.packing_flips_by_sequential_margin[5].positions
1.25 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=gate_tok@0.75 -> kl_over_packing_kl ~ 0.005
3.68 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=lr_u@0.5 -> kl_over_packing_kl ~ 0.005
5.26 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=gate_tok@0.5 -> kl_over_packing_kl ~ 0.005
8.43 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=prefix_all@0.5 -> kl_over_packing_kl ~ 0.005
11.80 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=lr_gu@0.5 -> kl_over_packing_kl ~ 0.005
12.22 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=prompt@0.5 -> kl_over_packing_kl ~ 0.005
12.43 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=static@0.5 -> kl_over_packing_kl ~ 0.005
-17.24% = research/weight_sparse_verify_20261201/summary.json :: h13_best_schedule_scored_on_test.gain_pct
-20.16 = research/weight_sparse_verify_20261201/summary.json :: h13_best_schedule_scored_on_test.gain_lo95
-14.42 = research/weight_sparse_verify_20261201/summary.json :: h13_best_schedule_scored_on_test.gain_hi95
+8.84% = research/weight_sparse_verify_20261201/summary.json :: h15_chosen_on_validation.gain_pct_if_acceptance_unchanged
+1.58% = research/weight_sparse_verify_20261201/budget.csv :: where split=validation, variant=skipffn@1 -> gain_pct_if_acceptance_unchanged
+4.23% = research/weight_sparse_verify_20261201/budget.csv :: where split=validation, variant=gate_tok@0.875 -> gain_pct_if_acceptance_unchanged
+13.87% = research/weight_sparse_verify_20261201/budget.csv :: where split=validation, variant=oracle@0.75 -> gain_pct_if_acceptance_unchanged
99.93% = research/weight_sparse_verify_20261201/union.csv :: where variant=gate_tok@0.75 -> neurons_needed_by_12_rows_pct
1.31 = research/weight_sparse_verify_20261201/shared_set.csv :: where rows_in_pass=12, variant=oracle_win@0.75 -> kl_over_packing_kl ~ 0.005
1.99 = research/weight_sparse_verify_20261201/shared_set.csv :: where rows_in_pass=12, variant=lr_u_win@0.75 -> kl_over_packing_kl ~ 0.005
0.62 = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=skipattn@2 -> kl_over_packing_kl ~ 0.005
+3.83% = research/weight_sparse_verify_20261201/budget.csv :: where split=test, variant=skipattn@4 -> gain_pct_if_acceptance_unchanged
99.85% = research/weight_sparse_verify_20261201/head_preview.csv :: where split=test, basis=inputs, directions=512 -> winner_in_preview_top_1024_pct ~ 0.005
3,311 = research/weight_sparse_verify_20261201/head_preview.csv :: where split=test, basis=inputs, directions=512 -> decisions
-->

The FFN-weight column for the table comes from `curves.csv` (`ffn_weight_fraction`); the 3.36x is the baseline
of CLAIMS.md A3 (16 prompts, oracle replay, projection).

## Basis

Llama-3.1-8B-Instruct with NF4 weights, 16-level (NF4-table) linear inputs and INT6 attention operands and
head input (the repo's `sphinx_mixed` fake quantization, floating-point cache), on one A100 through Modal. MT-Bench first turns, the target's own saved 160-token
answers, user-only prompt, teacher-forced: 8 validation prompts (ids ending 5) and 24 test prompts (ids
ending 0, 2, 6). Rankings and preview directions were fitted on 8 other prompts (ids ending 1). Validation
and test traces came from one GPU run, whose log printed test agreement for a few variants while it ran;
`analyze.py` chooses every setting by rule on validation rows only and was run several times after the
traces arrived, with edits in between. The test numbers are development results. Evidence tier: measured
model outputs for divergence and agreement; projection (Voyager `db08440`, NF4, 32 GB/s, 64x64 array,
1,024-token prefix) for the compiled pieces (the FFN's share, the half-width FFN, removed blocks), through
`lab/price.py` and three saved compiles of one layer (full, attention-only, half-width FFN); hypothetical
(a per-neuron fetch, a set per row) for every saving that thins a subset of neurons, including -17.24% and
+8.84%.

How a comparison is made. The full target re-decodes the saved answer one token at a time, which gives the
exact state. Then 12-token windows restart from that state with a batch that holds the unchanged model and
every thinned variant, so each variant is compared with a control of the same shape. "Divergence" is the
mean KL from the control to the variant in nats; the yardstick is the mean KL from the sequential pass to
that windowed control (0.0481 nats on test). Logits are recomputed in float32 from the head's quantized
input, so near-ties are not rounded to bfloat16 steps.

Union and shared-set numbers come from a second run on the 8 validation prompts only.

## Limits

- **Hypothetical hardware.** Every saving assumes a controller that can fetch an arbitrary subset of FFN
  neurons, which Sphinx does not have. A static half-width FFN is compiled and costs 51.1% of the full one;
  the other fractions are straight lines through three compiled points.
- **Chain windows, not trees.** The rows of a window are 12 consecutive tokens of the true answer. Real tree
  rows are siblings and alternatives, which are more varied, so a tree needs at least as much of the FFN
  as these unions say.
- **No generated text.** Everything is teacher-forced on the saved answer. Whether a thinned target writes
  acceptable answers was not tested, because no deployable rule passed the screen.
- **The noise yardstick mixes two causes** that this run does not separate: rows of one pass share
  quantization blocks of 64 keys (a property of the quantizer, and of any chip that scales value blocks
  across a pass, card H17), and bfloat16 results depend on batch shape (a property of the GPU). If the chip
  computes each row exactly as sequential decoding does, any approximation is a real change with no noise to
  hide in, and card H15's premise does not hold.
- Not priced at NF4, 64 GB/s: no attention-only or half-width FFN compile exists there.
- Only training-free selectors were tried. Trained neuron predictors (`deja-vu-contextual-sparsity`
  Section 4.1, `llm-in-a-flash` Section 3.1) were not; the per-token oracle's union (99.36% for twelve rows)
  bounds any per-token selector, and the oracle shared set (1.31 times at 75%) bounds a shared one.
- The schedule of card H13 was simulated with the saved draft lists unchanged; a drafter fed features from a
  thinned pass was not measured.
- Attention removal is priced as the whole attention side of a layer, an upper bound on the saving, and the
  removed layers' cache entries were still produced.
- **Known measurement flaws, found by a code review after the run.** (1) The whole-answer pass recomputes the
  prompt in the same forward, so a thinned answer row can move the quantization scale of a prompt key that
  shares its block of 64; and its first position is a prompt row that agrees by construction. The two biases
  point in opposite directions and their size was not measured; card H13's lossy rule (84.27% against 85%, 8
  prompts, no interval) is therefore not decided. That arm is closed by decision on the union result, which
  does not depend on the whole-answer pass and is not the rule written before the run. (2) The low-rank selectors preview unquantized float32 inputs,
  so they are a little better than a preview computed on the array would be. (3) The union run loaded the
  selector directions as float16 and the main run used them as float32. (4) The unquantized-model yardstick
  uses that model's own bfloat16 logits; the two differ on under 1% of positions. (5) The run log printed four
  variants' agreement on test prompts while it ran; the choices in `summary.json` are made by rule on
  validation only. (6) Windows are 12 tokens, so the three-round schedule reuses the last measured offset
  beyond that; every schedule loses, so this does not change the verdict.
- 32 prompts, one benchmark, first turns, all used for tuning somewhere before (lab/PROTOCOL.md section 3).

<!-- checks
51.1% = research/weight_sparse_verify_20261201/anatomy.json :: half_width_ffn_cost_ratio * 100
84.27% = research/weight_sparse_verify_20261201/summary.json :: h13_best_whole_answer_at_half_or_fewer_neurons_validation.whole_answer_agreement * 100 ~ 0.005
-->

## Reproduce

```bash
python research/weight_sparse_verify_20261201/bound.py
MODAL_PROFILE=ryan10035869 modal run --env main research/weight_sparse_verify_20261201/modal_run.py
MODAL_PROFILE=ryan10035869 modal run --env main research/weight_sparse_verify_20261201/modal_run.py --phase union --limit 8
python research/weight_sparse_verify_20261201/analyze.py --test
```

The two Modal runs took 1,092 and 439 seconds of one A100-80GB; the raw per-prompt traces are in
`run_logs/weight_sparse_verify_20261201/target_v2/` (this machine and the Modal volume). A first 2-prompt
version with bfloat16 logits is kept under `smoke/`. Spend: [spend.json](spend.json).
