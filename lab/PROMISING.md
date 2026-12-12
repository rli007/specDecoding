# Promising research ideas

The short list of what is worth doing next, kept by hand at the owner's request (2026-12-08). Each entry
points to its card in `lab/cards/`, which holds the prediction, kill rule and log; this page holds only
why the idea is on the list and the next step. When a card closes, moves or changes rank, update this page
in the same change. The full ranked list of every card is `lab/QUEUE.md` (generated).

Basis unless stated: Llama-3.1-8B-Instruct, DFlash + DDTree with 24 rows, NF4 weights (16-level linear
inputs), 32 GB/s, 64x64 array, Voyager `db08440`, 1,024-token prefix. Bar: +20% tokens/s, lossless.

## The list, in order

1. **A tiny judge that picks tree branches ([H34](cards/H34_branch_judge.md)).** Home: [research/tree_picker_20261209](../research/tree_picker_20261209/README.md). The owner's idea. The judge and the
   small checker are published (GRAFT, Weaver), and so is the 1B helper adding its own guesses to the tree (TreeGraft, found by
   `/survey` on 2026-12-11); what suits a memory-bound chip with a 4-bit target is not. Bottleneck: tokens per
   round. 85.5% of the tree's guesses are wasted, and word pairs help tell which. A judge of 1,665 weights that
   weighs the drafter's confidence against how often the words go together, in general and in this conversation, gives
   **+9.49% tokens/s** at 24 rows (oracle replay, out of fold); item 3's word-pattern table alone gives +6.20%. A 1B
   model picks far better (+31.44% tokens per round); at 4 bits and looking back 128 words it gives **+12.57%** tokens/s
   by estimate ([H37](cards/H37_how_small_can_a_chooser_be.md)). When the 1B's own top 4 tokens join the candidates and
   branches it has not read keep growing, **+19.99%** tokens/s (+18.26 to +21.70) with the tree size set out of fold: the best
   so far and at the bar, on prompts that every choice has used ([H39](cards/H39_the_chooser_also_suggests.md)). **On 80 fresh
   locked prompts, one look: +20.78%** (+17.89 to +23.51), with +23.45% on chat questions and +5.19% on summaries
   ([H02](cards/H02_locked_evaluation_set.md)). **Audited and re-priced on 2026-12-10: with the 1B's 64-row pass compiled at a short cache (33.2 ms, where a formula
   had charged 28.1) and its log-softmax charged, the locked half reads +17.54% (+14.72 to +20.21) on a second look under
   corrected scoring. The tiny judge alone gives +12.91%** (+11.55 to +14.40). On summaries the 1B does worse than the judge. With the usual 2,048-slot cache the 1B does not pay (+8.70%). Scored again on the old 80 with compiled
   prices and a fixed last-round charge: +16.79% (+15.10 to +18.46); the tiny judge alone, +10.98%; a 1B that only ranks,
   +10.14%, no better than the judge. Giving today's tree the same size rule makes it 0.58% slower, so the baseline is fair. Next: a small
   checker that reads every guess at once, in the 1B's place ([H35](cards/H35_one_read_checker.md)). Re-framed on 2026-12-11 and the code is written; nothing is trained. A
   checker as good as the 1B and free would read +36.49% on the old 80, and reaching +20% takes 35.5% of the 1B's help if it
   is free; its own time needs a compile. Its smoke test passed on 2026-12-11. Waiting for the owner's yes to the run ($2 to $4.30 by how much text is read).
2. **A thinner DFlash plus a small add-on that sees the previous word
   ([H33](cards/H33_thin_drafter_with_previous_word_add_on.md)).** Bottleneck: draft ms and tokens per round together.
   Two layers instead of five, plus a 0.58 ms add-on that keeps tree branches coherent: +6.77% tokens/s at DFlash's
   acceptance, +17.45% with 10% more tokens (bound, nothing trained). The parts are published (TreeFlash, DSpark); the
   question that is ours is how many bytes a drafter should be. Next: write the training script and a smoke test under
   $1, then two stages, $10 cap in all (owner's yes for each). Replaces the purely recurrent drafter (H27, parked).
3. **Path-aware tree scoring ([H06](cards/H06_fork_aware_scoring.md)).** Bottleneck: tokens per round.
   DDTree scores draft positions independently; at 24 rows 84.0% of rounds end with the right token in the
   drafter's list but on no kept path. Perfect selection from the saved top-10 lists commits 6.282 tokens
   per round against 4.705 for a 64-row DDTree (oracle replay, 80 prompts). **Pilot measured 2026-12-08:**
   DForkTree's training-free n-gram path prior, counted over 10,000 BF16 target answers (about $0.60), gives
   +6.20% tokens/s over DDTree at 24 rows (oracle replay on a projection, 0.5 ms scorer charged) and +9.24%
   tokens per round at 64 rows, with the paper's constants and nothing fitted. Next: the 100,000-answer
   corpus (about $6, owner's yes), then where the 1.6M-entry table lives on Sphinx and what a lookup costs.
   It also makes wide trees worth more, which raises the prize of mid-pass row pruning
   ([H24](cards/H24_midpass_row_pruning.md), parked behind this card).
4. **Drafter adapted to the quantized target ([H19](cards/H19_drafter_adapted_to_quantized_target.md)).**
   Bottleneck: tokens per round. The NF4 target departs from the unquantized model at 10.37% of decisions,
   where the drafter's first choice is right 39.45% of the time against 86.41% elsewhere. Ceiling +6.75%
   tokens per round (validation tier). Next: owner's decision on a small LoRA run; stacks with H06.
5. **Schedule fixes that need the compiler author's answers ([H16](cards/H16_attention_over_empty_cache_slots.md),
   [H07](cards/H07_row_price_softmax.md), [H20](cards/H20_shared_output_head_stream.md)).** Bottleneck: the
   cost of every pass and of each extra row. Attention compiled at 1,152 cache slots instead of 2,048 gives
   +7.05% tokens/s (compiled); the softmax is charged at the DRAM rate even on chip (H07); the output head
   is streamed twice per round (H20). Next: send the questions on H07, H16 and H17. Cost: none.
6. **Reuse rejected tree rows in the next draft ([H21](cards/H21_carry_over_rejected_rows.md)).**
   Bottleneck: tokens per round. Published as Carryover Drafting: +9.4% accepted length with DFlash on a
   4B target, after drafter fine-tuning. Next: one GPU recording run of every tree row's target outputs.
7. **Relaxed acceptance, the lossy curve ([H09](cards/H09_acceptance_rule.md)).** Bottleneck: tokens per
   round. Typical acceptance commits +22.6% and +21.2% tokens per round over greedy on the two NF4 EAGLE-3
   trees (measured on saved trees), with 9.1% to 9.7% of output tokens not the target's top choice. New angle:
   50.69% of the words a loose rule changes sit where 4-bit weights already changed the choice, so the two quality
   losses may overlap. Next: the staged test on
   card [H29](cards/H29_four_way_accuracy.md), first stage about $0.50 (owner's yes); 16 saved questions lean against it.

Item 1 holds on fresh prompts in replay: +12.91% with the tiny judge alone and +17.54% with a 1B helper built with a short cache. Neither reaches +20%, so the case for a method still rests on stacking 1 to 4 with the fixes in 5; item 2 could reach it only by
drafting better as well as cheaper. Items 1 and 3 are the only ones with a measured gain so far, and they overlap.

<!-- checks
+36.49% = research/one_read_checker_20261211/bound.json :: old_80.arms.keeps_all.gain_pct_at_checker_ms["0"].gain_pct
35.5% = research/one_read_checker_20261211/bound.json :: old_80.by_share_of_the_1bs_help.share_pct_needed_for_20_pct["0"]
84.0 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=ddtree_24 -> cut_by_rows_pct
6.282 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=perfect_top10 -> tokens_per_round
4.705 = research/make_rows_pay_20261130/dflash_bound.csv :: where precision=nf4, split=all80, selection=ddtree_64 -> tokens_per_round
+6.20% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=24, arm=paper -> tok_s_gain_vs_ddtree24_pct
+9.24% = research/path_prior_20261208/replay_answers_10000.csv :: where rows=64, arm=paper -> gain_vs_ddtree_same_rows_pct
+6.77% = research/onchip_drafter_20261209/hybrid.json :: layers["2"].gain_pct_by_acceptance["1"]
+17.45% = research/onchip_drafter_20261209/hybrid.json :: layers["2"].gain_pct_by_acceptance["1.1"]
0.58 = research/onchip_drafter_20261209/addon.json :: add_ons.gated.ms
85.5% = research/branch_judge_20261209/look.json :: rows_24.wasted_pct
+9.49% = research/branch_judge_20261209/context.json :: arms.all_24.tokens_per_s_gain_vs_ddtree24_pct
+31.44% = research/branch_judge_20261209/small_lm_judge.json :: arms.llama32_1b_24.gain_vs_ddtree_pct
+12.57% = research/branch_judge_20261209/chooser_judge.json :: versions.b4_m128.best.tokens_per_s_gain_pct
+19.99% = research/tree_picker_20261209/h39_stop.json :: out_of_fold.gain_pct
+18.26 = research/tree_picker_20261209/h39_stop.json :: out_of_fold.lo95
+21.70 = research/tree_picker_20261209/h39_stop.json :: out_of_fold.hi95
+20.78% = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.suggest_1b_grow.gain_pct
+17.89 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.suggest_1b_grow.lo95
+23.51 = research/tree_picker_20261209/fresh_look_H39.json :: groups.locked.suggest_1b_grow.hi95
+23.45% = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, vicuna_bench"].suggest_1b_grow.gain_pct
+5.19% = research/tree_picker_20261209/fresh_look_H39.json :: groups["locked, cnn_dailymail"].suggest_1b_grow.gain_pct
28.1 = research/tree_picker_20261209/h39_price.json :: helper_ms_charged_128_slots
33.2 = research/tree_picker_20261209/h39_price.json :: helper_ms_compiled_64_rows_256_slots
+17.54% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.gain_pct
+14.72 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.lo95
+20.21 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.suggest_1b_grow.hi95
+12.91% = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.judge_look.gain_pct
+11.55 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.judge_look.lo95
+14.40 = research/tree_picker_20261209/fresh_look_H39_look2.json :: groups.locked.judge_look.hi95
+8.70% = research/tree_picker_20261209/h39_price.json :: groups["fresh locked, champion"].gain_pct_compiled_2048_slots
+16.79% = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.gain_pct
+15.10 = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.lo95
+18.46 = research/tree_picker_20261209/rescore.json :: pickers.suggest_1b_grow.hi95
+10.98% = research/tree_picker_20261209/rescore.json :: pickers.judge_look.gain_pct
+10.14% = research/tree_picker_20261209/rescore.json :: pickers.squeezed_1b.gain_pct
-0.58% = research/tree_picker_20261209/rescore.json :: pickers.today.gain_pct
10.37% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> targets_differ_pct
39.45% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> first_slot_hit_where_targets_differ_pct
86.41% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> first_slot_hit_where_targets_agree_pct
+6.75% = research/target_input_bits_20261201/disagreement.csv :: where prompt_set=test40, target=T0 -> adapted_gain_pct_24
+7.05% = research/attention_slots_20261201/summary.json :: by_cache["1152"].tokens_per_s_gain_pct
+9.4% = lab/papers/carryover-drafting.md :: "τ 3.78 → 4.14 (+9.4%)"
+22.6% = research/make_rows_pay_20261130/typical_gain.csv :: where run=typval_nf4_typical, tree=N32_D7_K4 -> gain_pct
+21.2% = research/make_rows_pay_20261130/typical_gain.csv :: where run=typval_nf4_typical, tree=N64_D7_K10 -> gain_pct
50.69% = research/accept_then_check_20261209/rows.json :: changed_where_targets_already_differ_pct
9.1% = research/make_rows_pay_20261130/typical_gain.csv :: where run=typval_nf4_typical, tree=N32_D7_K4 -> relaxed_pct_of_output
9.7% = research/make_rows_pay_20261130/typical_gain.csv :: where run=typval_nf4_typical, tree=N64_D7_K10 -> relaxed_pct_of_output
-->

## Ruled out (do not re-propose without a new fact)

Doing less work per pass (H13, H15, layer and FFN removal in CLAIMS.md A14) and skipping or reusing drafts
(H10, H14) lose on this hardware, because one weight stream is shared by every tree row. Details: CLAIMS.md
section C.


Outside write-ups brought by the owner on 2026-12-08, checked against saved evidence:

- A second drafter pass on unsure rounds, conditioned on fork tokens ([H23](cards/H23_triggered_fork_redraft.md)):
  closed at its upper bound, +1.16% tokens/s at 24 rows; the gain is spread over almost every round, so the
  serial second pass is paid almost every round.
- Skipping a middle band of target layers with a periodic catch-up: card [H04](cards/H04_deferred_deep_verification.md)'s
  bound covers it and needs 97.5% agreement; the catch-up must re-run every layer above the band.
- Per-row activation scales to make packed tree verification exact: already refuted by
  [H01](cards/H01_exact_tree_verification.md); the open part is a question about the chip
  ([H17](cards/H17_row_independent_arithmetic.md)).
- Long-context tree verification ([H25](cards/H25_long_context_tree_verification.md), parked): the method already
  exists in the compiler, and the ceilings were withdrawn. What is left is a baseline check.
- Coupling the drafter's slots by optimal transport ([H26](cards/H26_coupled_draft_trees.md)): a tie with the published
  prior.
- Accepting a rejected word now and checking it next round ([H28](cards/H28_accept_now_check_later.md)): under the kill
  line even with perfect luck.
- 4-bit writes, the original model checks ([H32](cards/H32_flip_rate_as_speed.md)): the exact form is published
  (ML-SpecQD); letting near ties stand is -2.03% against TriSpec's rule with a 4-bit proxy and no better than using
  4-bit for part of the text.
- Letting the drafter undo the target's quantization ([H09](cards/H09_acceptance_rule.md)): it follows the quantized target.

<!-- checks
-2.03% = research/flip_rate_20261209/trispec_rule.json :: main.our_gain_pct["0.5"].trispec_at_equal_changed.gain
+1.16% = research/fork_redraft_20261208/out_of_fold.csv :: where rows=24 -> gain_vs_ddtree24_pct
-->
