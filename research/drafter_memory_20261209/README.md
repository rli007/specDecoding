# Does the drafter remember what quantization forgot? (2026-12-09, card H09)

**Question.** The drafter was trained against the unquantized model. If it wins the quantized target's close calls,
does the output move back toward the unquantized model?

**Answer.** No. Where the two targets differ, the drafter's first choice is the quantized target's 38.96% of the time
and its runner-up 28.69%. Over seven thresholds, letting the drafter's preference decide close calls raises agreement
with the unquantized model by at most 0.38 points, and that assumes every possible rescue is a real one.

<!-- checks
38.96% = research/drafter_memory_20261209/summary.json :: drafter_is_quantized_choice_at_departures_pct
28.69% = research/drafter_memory_20261209/summary.json :: drafter_is_runner_up_at_departures_pct
0.38 = research/drafter_memory_20261209/summary.json :: best_fidelity_upper_bound_points
-->

**Basis.** Saved traces of research/target_input_bits_20261201 (NF4 target T0, 48 MT-Bench prompts, teacher-forced).

**Limits.** An exploratory upper bound with no prediction written first; the threshold is chosen on the scored data. The
unquantized model's own token was not saved, so a rescue is any swap at a decision where the targets differ.

**Reproduce.** `OMP_NUM_THREADS=1 python research/drafter_memory_20261209/memory.py`
