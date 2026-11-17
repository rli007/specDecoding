# Research outline: quantization × speculative decoding on Sphinx

2026-11-16 · built from the repo as of `bf05e0b` (branch `dflash-tree-sphinx`)

Every latency here is a **Voyager cost-model estimate** unless it says "measured". Nothing
is silicon timing. Acceptance (tokens per step) is measured on GPUs or by replay.

## 1. The question and the answer so far

**Research question** (from `deliverables/dse_framing_20261027/`, scoped on Nov 3):

> How do accelerator architecture, numerical precision, and workload determine the most
> efficient decoding configuration on Sphinx, and can we explain and recommend that
> configuration from a small set of measurements?

**The answer the repo supports today, in three sentences:**

1. On Sphinx's 4-bit (NF4/INT6) basis at 64 GB/s, quantization and speculative decoding
   do **not** multiply: quantization gives 3.4x, speculation gives 3.9x at BF16, and
   together they give 7.0x, not 13x.
2. The cause is one hardware rate. The 64×64 array takes in weights at 64 weights per
   cycle. Once DRAM delivers faster than that (4-bit weights at 64 GB/s), any pass that
   checks 2 or more rows waits on the array's own weight fill, so verification stops
   being free.
3. Change that rate ratio (INT8 weights, 32 GB/s DRAM, or a 2x array feed) and the
   multiplier comes back: speculation is worth 3.0–3.7x again instead of 2.1x, with the
   same models and the same drafter.

Terms used below:

| term | meaning |
|---|---|
| **row** (N) | one token position checked in a target pass. Plain decoding is N=1. |
| **step / round** | one draft + one target verification pass. |
| **tokens per step** | tokens committed per step, including the target's own free token. |
| **basis** | one full hardware + precision setting (e.g. NF4, 64 GB/s). |
| **NF4/INT6** | Sphinx's scheme: 4-bit codebook weights, 6-bit activations. |
| **oracle replay** | acceptance scored against a saved sequential reference, not a live tree pass. |

Speedup is always `tokens per step ÷ (step time ÷ plain-decode time)`. The repo measures
the numerator on GPUs and gets the denominator from Voyager.

## 2. The story, in six steps

### Step 1. Premise: plain decoding wastes the chip (Jul–Aug)

One decoded token streams every weight from DRAM but uses ~3% of the matrix unit.
Speculative decoding checks N tokens against one weight load, so the idle arithmetic
should buy tokens for free up to a ridge point N\* (`CLAUDE.md` §6).

- Built: from-scratch decoders with no `generate()` call, so every tensor op is visible
  (`decoders/`), and a run-count pipeline that logs each model forward.
- First compiler sweep agreed: cost was flat to N≈64 (`voyager_out/milestone1_64gbs/`).
- **What changed later:** that sweep priced plain decoding on a 64-lane fallback. With
  the 128-lane vector unit from the Sphinx deck, plain decoding got faster and the
  "free" region turned into a step. That step is the rest of the story.

### Step 2. Measured every major method on the same cost model (Aug–Nov)

Six methods now have acceptance + compiled cost: Medusa-1/2, standard draft-model SD,
EAGLE-1, EAGLE-3, DFlash chain, and DFlash + DDTree (ten rows across two bases).

![Project arc](figA_project_arc.png)

**Figure A (new).** Each method at its fastest shape, BF16 target (gray) vs Sphinx
NF4/INT6 target (blue). Better drafters keep moving the gray dot right (1.97x → 3.85x).
The blue dot barely moves (1.19x → 2.06x). Compare within a group, not across.

### Step 3. The surprise: the two speedups do not multiply (Sep–Nov)

![Speedups do not multiply](figC_speedups_do_not_multiply.png)

**Figure C (new).** Solid = quantization alone. Hatched = added by DFlash + DDTree. Black
line = what you would get if the two multiplied.

| basis | quantization | speculation | total | if multiplied |
|---|---:|---:|---:|---:|
| NF4, 64 GB/s | 3.37x | 2.06x | **7.0x** | 13.0x |
| INT8, 64 GB/s | 1.86x | 3.59x | 6.7x | 7.2x |
| NF4, 64 GB/s, 2x feed (hypothetical) | 3.37x | 3.00x | 10.1x | 13.0x |
| NF4, 32 GB/s | 3.51x | 3.36x | 11.8x | 13.7x |

Two things to notice. INT8 nearly ties NF4 in total throughput at 64 GB/s (6.7x vs 7.0x)
despite twice the weight bytes (its acceptance is borrowed from BF16, see §4 item 4). And
the same NF4 model at *half* the bandwidth keeps most of the product (11.8x of 13.7x).

The original SpecMQuant-style view of the same result, for EAGLE-3:

![Quantization alone vs quantization + EAGLE-3](../fig2_sphinx_calibrated_20261103/fig1_clean.png)

### Step 4. The mechanism: the array's weight-ingest rate (Sep 23 → Nov 3)

![Ingest law](figB_ingest_law.png)

**Figure B (new).** Left: an NF4 target pass costs 78 ms for 1 row and 132 ms for 2 rows,
then only +21 ms more out to 64 rows. At 32 GB/s, or with a 2x array feed, the step is
gone. Right: the size of that step for every precision and bandwidth compiled, plotted
against how many weights DRAM delivers per cycle. All eleven points fall on one rule:
**no step at or below 64 weights/cycle, a step above it.**

Why: a 1-row pass runs on the vector unit, which the compiler feeds at the DRAM rate. A
2+ row pass runs on the 64×64 array, which shifts in one row of 64 weights per cycle
regardless of precision. BF16 at 64 GB/s delivers 32 weights/cycle, so DRAM is the limit
either way and extra rows are free. NF4 at 64 GB/s delivers 128, so the array waits on
its own fill.

Supporting figures that already exist:

![Verify cost vs rows](../method_comparison_20261112/fig3_verify_cost_vs_rows.png)

![Verify/decode ratio by bandwidth](../fig2_sphinx_calibrated_20261103/bandwidth.png)

![Iso-area arrays](../fig2_sphinx_calibrated_20261103/out_isoarea/isoarea_plain.png)

The iso-area figure asks the design question: spend the area saved by narrower
multipliers on a wider array (64×128 for NF4) and the total rises from ~6.5x to ~9x.

**The one assumption this rests on.** The 1-row price assumes the vector unit really is
fed at the DRAM rate. The HLS source reads as one 256-bit weight channel, which would be
64 weights/cycle, the same as the array. If that is the real chip, plain NF4 decoding is
slower than modeled, the step disappears, and the 7.0x total is split as roughly
"2x from quantization × 3.5x from speculation" instead (my estimate, pricing a 1-row
pass at the 2-row cost; not compiled). **The total survives either way;
the split does not.** This is the first question for the mentor.

### Step 5. Which configuration wins, per basis (Nov 10–13)

![Speedup by basis](../sphinx_vllm_methods_20261113/fig3_speedup_by_basis.png)

![Cost per step by part](../sphinx_vllm_methods_20261113/fig2_cost_per_step_by_part.png)

![Accepted tokens per step](../sphinx_vllm_methods_20261113/fig1_accepted_tokens_per_step.png)

Findings (`research/dflash_ddtree_opt_20261112/README.md`):

- **DFlash + DDTree leads EAGLE-3 on every basis:** +2–6% at BF16, +5–10% at NF4, on
  identical prompts under both prompt templates.
- **The reason is cost, not acceptance.** At equal tree size EAGLE-3 accepts slightly
  more. DFlash drafts in one pass (27.9 ms at NF4) where EAGLE-3 needs 5–7 sequential
  passes plus a carry (38.6 ms at depth 5).
- **DFlash is more robust to quantization:** NF4/INT6 costs it 2–4% of acceptance,
  against 5.5–8% for EAGLE-3.
- **The hardware basis moves the best tree.** 40–48 rows at NF4/64 GB/s. 20–28 rows at
  32 GB/s or with a 2x feed.
- **Software tuning is exhausted** on today's basis: the first config tried is within
  0.5% of the best of 125. What remains is the hardware rate from step 4.
- Typical (lossy) acceptance lifts EAGLE-3 by ~25% over its greedy result. A first judge
  pass (2026-11-17, `../typical_quality_20261117/`) finds no quality loss within ±0.5
  points on 64 questions, with a possible drop on coding. Its NF4 values are estimates.

### Step 6. Is this a Sphinx effect or a general one? (Nov 13)

![Retention, GPU vs Sphinx](figD_retention_gpu_vs_sphinx.png)

**Figure D (new).** Share of the BF16 speculative speedup that survives a 4-bit target.
A measured GPU keeps about three quarters. Sphinx at 64 GB/s keeps half. Sphinx at
32 GB/s or with the 2x feed looks like the GPU again. So the general effect (a faster
baseline leaves speculation less to win) is real everywhere, and the ingest step is an
extra, Sphinx-specific penalty on top.

![vLLM GPU sweep](../sphinx_vllm_methods_20261113/fig4_vllm_throughput_speedup.png)

Also from the GPU run: draft-model SD falls *below* 1x once the target is quantized
(1.41x → 0.58x), which matches the Sphinx model's ranking of standard SD last.

## 3. What is solid and what is not

| claim | evidence | status |
|---|---|---|
| Greedy tree decoding matches plain greedy at BF16 | Medusa char-identical on the test prompt; official EAGLE-3 matches on 27/40 turns | measured; the mismatched turns are not yet debugged |
| Acceptance curves per method and tree size | 80 MT-Bench first turns (DFlash), 16 held-out for matched pairs | measured by oracle replay; ≤160 tokens; shapes picked in-sample |
| NF4/INT6 acceptance loss (2–8%) | fake-quant targets on Modal, both methods | measured, but fake-quant and no KIVI |
| Target-pass cost vs N, 5 precisions, 4 bandwidths | Voyager `db08440` (RTL-calibrated array path) | modeled; one layer ×32; random weights |
| The 1→2 row step at NF4/64 GB/s | survives the calibrated compiler (77.6 → 132.1 ms) | modeled; **depends on the unconfirmed vector-unit feed rate** |
| 2x feed result (10.1x) | env-gated compiler patch | hypothetical; not RTL-calibrated |
| Quantized tree verification is lossless | 6/6 live runs diverged (shared INT6 scale groups) | **not established**; rankings use oracle replay |
| NF4 target answer quality | 0/80 answers identical to BF16, "coherent" by eye | **not measured** |
| Energy, peak memory | none | **not started** |
| Controller, tree build, KV gather, KIVI costs | excluded from every number | **not modeled** |
| GPU cross-check | vLLM, 5 questions, chains only, BF16 drafters | measured, small and not matched to Sphinx |

## 4. Next steps, in order

Each item says what "done" looks like. Items 1–3 can each change the headline; do them
before adding more methods.

1. **Settle the vector-unit weight feed with the mentor / Jeffrey.**
   Ask for the filled-in `Calibration` rows for an NF4 linear at N=1 (vector unit) and
   N≥2 (array). *Done when* the 1-row price is confirmed or re-priced, and Figures B and C
   are regenerated on the answer.
2. **Freeze one manifest** (roadmap milestone 1): hardware, model revisions, precision
   presets, prompt splits. Pilot cells: {BF16, NF4/INT6} × {plain, chain SD k=4, EAGLE-3,
   DFlash + DDTree}. Compile the missing N=5 target. *Done when* every cell has a cost
   source, an acceptance source, and a stated uncertainty.
3. **Close the exactness gap.** Quantized tree verification diverges because sibling rows
   share INT6 scale groups. Try per-row scales, timeboxed to a week; otherwise label
   quantized rows "oracle" in the paper. *Done when* each cell is marked lossless or not.
4. **Measure what the fast configs cost in quality.** Judge the NF4/INT6 and INT8 targets
   on MT-Bench against BF16. Measure INT8 acceptance (now borrowed from BF16), since
   INT8 may beat NF4 outright at 64 GB/s. *Done when* Figure C has a quality column.
5. **Add the excluded costs:** controller and tree build, KV gather, KIVI, peak memory
   (the DFlash drafter streams 841 MB at NF4), and whatever energy coverage exists.
   *Done when* the comparison table has no silent zeros.
6. **Scale the acceptance evidence:** 80 questions × 2 turns with confidence intervals,
   tree shapes chosen on a selection split and scored on a held-out split.
7. **Build the frontier and test recommendations** (roadmap milestones 4–5): the
   non-dominated configs for latency, memory and quality, checked on held-out questions.
8. **Only then, extensions:** PARD-2 acceptance, precision by execution unit (INT8
   target for verification), drafting during verification on the idle DRAM window.

**Framing decision still open.** The repo holds two paper framings: a mechanism paper
("Counts versus Bytes", Oct 28) and a configuration-selection framework (Nov 3). The
evidence now favors leading with the mechanism (Figures B and C) and presenting the
framework as how it was found. Worth raising with Prof. Raina alongside item 1.

## 5. Figure index

New, in this folder (`python research/outline_20261116/make_figures.py`, numbers in
`figure_numbers.csv`):

| file | point |
|---|---|
| `figA_project_arc.png` | every method loses a third to a half of its speedup at NF4/INT6 |
| `figB_ingest_law.png` | the verify step, and the 64 weights/cycle rule behind it |
| `figC_speedups_do_not_multiply.png` | quantization × speculation vs the naive product, 7 bases |
| `figD_retention_gpu_vs_sphinx.png` | 4-bit retention of the speculative speedup, GPU vs Sphinx |
| `figE_bf16_premise.png` | at BF16, 64 rows cost 9% more than one and commit five tokens (used in `SLIDES.md`) |
| `figF_drafter_cost_vs_yield.png` | the drafter design space: drafting ms vs tokens per step, with equal-speedup lines (used in `SLIDES.md`) |

Existing, used above:

| file | point |
|---|---|
| `../fig2_sphinx_calibrated_20261103/fig1_clean.png` | quantization-only vs + EAGLE-3 |
| `../fig2_sphinx_calibrated_20261103/fig2_clean.png` | accepted length, verify/decode ratio, speedup vs tree size |
| `../fig2_sphinx_calibrated_20261103/bandwidth.png` | verify/decode ratio per precision and bandwidth |
| `../fig2_sphinx_calibrated_20261103/out_isoarea/isoarea_plain.png` | precision-scaled arrays at equal area |
| `../method_comparison_20261112/fig3_verify_cost_vs_rows.png` | target pass ms vs rows, BF16 and NF4 |
| `../sphinx_vllm_methods_20261113/fig1_accepted_tokens_per_step.png` | acceptance vs rows, BF16 and NF4 |
| `../sphinx_vllm_methods_20261113/fig2_cost_per_step_by_part.png` | step cost split into verify and drafting |
| `../sphinx_vllm_methods_20261113/fig3_speedup_by_basis.png` | speedup and tokens/s, 4 methods × 7 bases |
| `../sphinx_vllm_methods_20261113/fig4_vllm_throughput_speedup.png` | measured GPU sweep |

Existing, supporting detail (not embedded):

| folder | what is there |
|---|---|
| `../dflash_ddtree_opt_20261112/` | `figA`–`figE`: acceptance by block, speedup by basis, config ladder, BF16 vs NF4 acceptance, prompt templates |
| `../dflash_cost_sweep_20261112/` | drafter cost vs block size; DFlash speedup at 32 vs 64 GB/s |
| `../dflash_tree_replay_20261112/` | first DFlash tree replay and matched EAGLE-3 comparison |
| `../fig2_sphinx_calibrated_20261103/out_acceptance_figs/` | `A`–`G`: tokens vs nodes and depth, accepted-length shares, why rounds end, by category |
| `../fig2_sphinx_calibrated_20261103/out_typical/` | `H`–`J`: typical acceptance vs depth |
| `../fig2_sphinx_calibrated_20261103/out_checkpoints*/` | the same Figure 1/2 out to N=160, and at 32 GB/s |
| `../../deliverables/eagle_acceptance_20261013/figures/` | EAGLE-3 acceptance anatomy (8 figures) |
| `../../deliverables/eagle_branch_analysis_20261014/figures/` | which branches earn tokens; budget what-ifs |
| `../../deliverables/sd_acceptance_20261013/figures/` | standard SD acceptance anatomy (8 figures) |
| `../specmquant_20260929/`, `../../research2/specmquant_20260929/briefing/` | Sept 29 operator and phase breakdowns (pre-calibration compiler) |
| `../../docs/plots/quant_sd_interaction_fig1_style.png` | Sept 23 first interaction plot (pre-calibration) |

## 6. Caveats that travel with every number

Seeded random weights for cost. One decoder layer compiled and extrapolated ×32. Dense
attention over a 2048-slot cache. No KIVI, prefill, sampling, tree construction, KV
gather or host overhead. Quantized acceptance is fake-quant oracle replay. Batch 1,
greedy. Figure A's August group predates the calibrated compiler and reuses BF16
acceptance for its quantized rows; its EAGLE-1 row uses the Oct 14 correction
(2.74x / 1.63x), which `docs/eagle1_sphinx_results.md` does not yet reflect.
