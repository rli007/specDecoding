# Coupling DFlash's slots by optimal transport (2026-12-09, card H26)

**Question.** Does a path prior work better if it keeps DFlash's slot probabilities exact (Sinkhorn coupling)?

**Answer.** No. At 24 rows the transport arm commits 4.6131 tokens per round against 4.6242 for the published prior:
-0.24% paired (-1.16% to +0.72%). At 64 rows it is -0.75%. It does remove the need for separate spine and off-spine
weights (one weight for all parents with the plain prior gives -0.71%), but that buys no tokens. Dividing by the
spine's prior instead is worse, -3.96%.

<!-- checks
4.6131 = research/coupled_draft_20261209/replay.csv :: where rows=24, arm=ot -> tokens_per_round
4.6242 = research/coupled_draft_20261209/replay.csv :: where rows=24, arm=paper -> tokens_per_round
-0.24% = research/coupled_draft_20261209/replay.csv :: where rows=24, arm=ot -> gain_vs_paper_pct
-1.16% = research/coupled_draft_20261209/replay.csv :: where rows=24, arm=ot -> vs_paper_lo95
+0.72% = research/coupled_draft_20261209/replay.csv :: where rows=24, arm=ot -> vs_paper_hi95
-0.75% = research/coupled_draft_20261209/replay.csv :: where rows=64, arm=ot -> gain_vs_paper_pct
-0.71% = research/coupled_draft_20261209/replay.csv :: where rows=24, arm=flat -> gain_vs_paper_pct
-3.96% = research/coupled_draft_20261209/replay.csv :: where rows=24, arm=contrast -> gain_vs_paper_pct
-->

**Basis.** Saved NF4 DFlash lists, 80 MT-Bench first turns, oracle replay; counts from the 10,000 BF16 answers of
card H06; weight chosen on four folds, scored on the fifth.

**Limits.** Bigram kernel for the coupling, one tail class, 12 Sinkhorn steps; replay only, no price needed.

**Reproduce.** `OMP_NUM_THREADS=1 python research/coupled_draft_20261209/replay.py` (about a minute).
