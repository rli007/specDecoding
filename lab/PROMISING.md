# Promising research ideas

The short list of what is worth doing next, kept by hand at the owner's request (2026-12-08). Each entry
points to its card in `lab/cards/`, which holds the prediction, kill rule and log; this page holds only
why the idea is on the list and the next step. When a card closes, moves or changes rank, update this page
in the same change. The full ranked list of every card is `lab/QUEUE.md` (generated).

Basis unless stated: Llama-3.1-8B-Instruct, DFlash + DDTree with 24 rows, NF4 weights (16-level linear
inputs), 32 GB/s, 64x64 array, Voyager `db08440`, 1,024-token prefix. Bar: +20% tokens/s, lossless.

## The list, in order

1. **A tiny judge that picks tree branches ([H34](cards/H34_branch_judge.md)).** Home: [research/tree_picker_20261209](../research/tree_picker_20261209/README.md). The owner's idea. The judge and the
   small checker are published (GRAFT, Weaver); what suits a memory-bound chip with a 4-bit target is not. Bottleneck: tokens per
   round. 85.5% of the tree's guesses are wasted, and word pairs help tell which. A judge of 1,665 weights that
   weighs the drafter's confidence against how often the words go together, in general and in this conversation, gives
   **+9.49% tokens/s** at 24 rows (oracle replay, out of fold); item 3's word-pattern table alone gives +6.20%. A 1B
   model picks far better (+31.44% tokens per round); at 4 bits and looking back 128 words it gives **+12.57%** tokens/s
   by estimate ([H37](cards/H37_how_small_can_a_chooser_be.md)). Next: a small
   checker that reads every guess at once ([H35](cards/H35_one_read_checker.md)), planned: a smoke test under $1, then about
   $5 (owner's yes for each).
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

No single lever reaches +20%; the case for a method rests on stacking 1 to 4 with the fixes in 5; item 2 could reach it only by
drafting better as well as cheaper. Items 1 and 3 are the only ones with a measured gain so far, and they overlap.

<!-- checks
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
