# Slide deck outline: quantization × speculative decoding on Sphinx

2026-11-16 · companion to [OUTLINE.md](OUTLINE.md) · 22 slides + 8 backup, about 20 minutes

Each slide has one message (its title), one figure, at most three bullets, and a note
for what to say. Every latency is a Voyager cost-model estimate, not silicon.

Arc: **premise → instrument → surprise → mechanism → what to run → what is still open.**

---

## Part 1. Setup (slides 1–6)

### 1. Title

**Quantization and speculative decoding on Sphinx: why 3.4x × 3.9x is 7x, not 13x**

- Name, lab, date. One line: "work in progress; cost-model estimates".

### 2. The question, and the answer in one line

- **Question:** which decoding configuration is fastest on Sphinx at each precision, and
  what hardware mechanism decides it?
- **Answer so far:** at 4 bits and 64 GB/s, speculation is worth 2.1x instead of 3.9x,
  because the array takes in weights slower than DRAM delivers them.
- **Why it matters:** INT8, 32 GB/s, or a 2x array feed each bring the multiplier back.

*Say:* this slide is the whole talk; the rest is evidence.

### 3. Sphinx, and why plain decoding wastes it

- 2 mm², 7 nm, 64×64 matrix unit, 128-lane vector unit, 8.192 TOPS, 2 MB scratchpad.
- One decoded token streams every weight from DRAM but uses ~3% of the matrix unit.
  Prefill, which shares one weight load across many tokens, uses ~97%.
- So decode is limited by memory traffic, and the arithmetic sits idle.

*Figure:* reuse the Sphinx deck's utilization slide (slide 15). *Say:* define "row" here:
one token position in a target pass. Plain decoding is one row.

### 4. Speculative decoding in one picture

- A cheap drafter proposes several tokens. The target checks them all in **one** pass.
  The longest correct prefix is committed.
- `speedup = tokens committed per step ÷ (step time ÷ plain-decode time)`
- Greedy acceptance is lossless: the output equals plain greedy decoding.

*Figure to draw:* three boxes, draft → verify (N rows, one weight load) → commit.
*Say:* the numerator is measured on GPUs; the denominator comes from the compiler.

### 5. At BF16 the premise holds

![BF16 premise](figE_bf16_premise.png)

- A 64-row BF16 pass costs 286 ms against 262 ms for one row (+9%).
- That pass commits 5.1 tokens instead of 1.
- With drafting included, EAGLE-3 reaches 3.7x.

*Say:* this is the result we expected everywhere. Keep it in mind for slide 9.

### 6. What I built to measure this

- **From-scratch decoders with no `generate()` call** (Medusa, draft-model SD, EAGLE-1),
  so every tensor op is visible and can be priced. Acceptance for EAGLE-1/3 and DFlash
  comes from the official code.
- **Acceptance:** MT-Bench on Modal GPUs, or replay from saved features on a CPU.
- **Cost:** each piece (target pass at N rows, drafter pass, carry) compiled with
  Voyager for Sphinx, at BF16 / INT8 / NF4 and at 64 / 32 GB/s.

*Figure to draw:* two-lane diagram, "GPU: tokens per step" and "Voyager: ms per step",
joined into speedup. *Say:* 200+ compiled shapes on the RTL-calibrated compiler.

---

## Part 2. The surprise (slides 7–10)

### 7. Acceptance: how many tokens each step commits

![Accepted length distributions](../method_comparison_20261112/fig2_accept_length_distribution.png)

- Tokens per step: standard SD 3.8, DFlash chain 3.6, DFlash + DDTree 5.0,
  EAGLE-3 5.7, EAGLE-3 typical (lossy) 6.8.
- Trees move the mass away from "1 token" rounds.

*Say:* acceptance is where the algorithms differ. Cost is where the hardware decides.

### 8. Every method loses a third to a half of its speedup at NF4/INT6

![Project arc](figA_project_arc.png)

- Better drafters keep moving the BF16 result: 1.97x → 3.85x.
- The quantized result barely moves: 1.19x → 2.06x.
- All six methods show a similar gap, so it is not a property of any one drafter.

*Say:* two groups, two bases; compare within a group.

### 9. The two speedups do not multiply

![Speedups do not multiply](figC_speedups_do_not_multiply.png)

- NF4 at 64 GB/s: 3.37x × 2.06x = **7.0x**, against 13.0x if they multiplied.
- INT8 nearly ties it (6.7x) with twice the weight bytes.
- The same NF4 model at 32 GB/s keeps most of the product (11.8x of 13.7x).

*Say:* this is the headline figure. The next three slides explain the middle bar.

### 10. Where the time goes in one step

![Cost per step by part](../sphinx_vllm_methods_20261113/fig2_cost_per_step_by_part.png)

- NF4 at 64 GB/s: plain decoding is 78 ms. A DFlash tree step is 173 ms, of which
  145 ms is the target pass.
- Drafting is 16–21% of a step. Verification is the cost.

*Say:* crop to the "NF4, 64 GB/s" panel for the slide; the full grid goes in backup.

---

## Part 3. The mechanism (slides 11–14)

### 11. The cost is a step, not a slope

![Verify cost vs rows](../method_comparison_20261112/fig3_verify_cost_vs_rows.png)

- NF4: 1 row is 78 ms. 2 rows is 132 ms. 64 rows is 153 ms.
- BF16 has no step: 262 ms → 254 ms.
- After the step, 62 more rows cost 21 ms.

*Say:* a slope would mean compute. A step means the pass switched to a different limit.

### 12. One rule explains every point: 64 weights per cycle

![Ingest law](figB_ingest_law.png)

- One row runs on the vector unit, fed at the DRAM rate. Two or more rows run on the
  64×64 array, which shifts in one row of 64 weights per cycle, at any precision.
- BF16 at 64 GB/s delivers 32 weights/cycle: DRAM is the limit, rows are free.
  NF4 at 64 GB/s delivers 128: the array waits on its own fill.
- All eleven compiled precision/bandwidth points obey it.

*Say:* three different bases land exactly on 64 and all show no step. That is the test.

### 13. Three ways to get the multiplier back

![Iso-area arrays](../fig2_sphinx_calibrated_20261103/out_isoarea/isoarea_plain.png)

| change | speculation is worth | total vs BF16 plain |
|---|---:|---:|
| today: NF4, 64 GB/s | 2.06x | 7.0x |
| INT8 weights | 3.59x | 6.7x |
| 2x array weight feed (hypothetical) | 3.00x | 10.1x |
| 32 GB/s DRAM | 3.36x | 11.8x (vs a slower BF16 baseline) |

- Design version: spend the area that 4-bit multipliers save on a wider array
  (64×128): ~6.5x → ~9x with EAGLE-3.

*Say:* 32 GB/s is not "better hardware"; absolute tokens/s is lower there (22.7 vs 26.6).
It only shows the mechanism.

### 14. The open hardware question

- The whole split depends on the 1-row price: is the vector unit really fed at the DRAM
  rate?
- The HLS source reads as one 256-bit weight channel, i.e. 64 weights/cycle, the same as
  the array.
- If so: plain NF4 decoding is slower than modeled, the step disappears, and the 7.0x
  total becomes roughly 2x × 3.5x (estimate, not compiled). **The total holds; the split
  moves.**

*No figure.* *Say:* this is the ask for Jeffrey / the mentor: the calibration rows for an
NF4 linear at N=1 and N≥2.

---

## Part 4. What to run (slides 15–19)

### 15. Best configuration on each basis

![Speedup by basis](../sphinx_vllm_methods_20261113/fig3_speedup_by_basis.png)

- DFlash + DDTree leads greedy EAGLE-3 on all seven bases: +2–6% at BF16, +4–5% at
  INT8, +5–10% at NF4.
- Today's Sphinx basis: 2.06x, 26.6 tokens/s.
- Typical acceptance is higher but lossy and unjudged.

### 16. Why DFlash wins: one drafter pass instead of five to seven

![DFlash drafter cost](../dflash_cost_sweep_20261112/figA_drafter_cost_vs_block.png)

- One DFlash pass costs 27.9 ms at NF4, flat in block size.
- EAGLE-3 at depth 5 costs 38.6 ms (five frontier passes + a carry).
- At equal tree size EAGLE-3 accepts slightly more. DFlash wins on cost.

### 17. Quantization costs little acceptance

![Acceptance by precision](../fig2_sphinx_calibrated_20261103/out_acceptance_figs/A_tokens_vs_nodes.png)

- INT8 and FP8 track BF16. NF4/INT6 loses about 7% for EAGLE-3 at 64 nodes
  (5.15 → 4.80). Plain FP4 collapses.
- DFlash loses less: 2–4% on the matched prompts.
- So the lost speedup on slide 8 is a cost effect, not an acceptance effect.

*Backup pair:* `../dflash_ddtree_opt_20261112/figD_acceptance_bf16_vs_nf4.png`.

### 18. Tree size is a hardware parameter

![DFlash speedup vs rows by basis](../dflash_ddtree_opt_20261112/figB_speedup_by_basis.png)

- Best tree: 40–48 rows at NF4/64 GB/s, about 56 at BF16.
- Remove the step (32 GB/s or 2x feed) and the best tree shrinks to 20–28 rows.
- Software tuning is exhausted: the first config tried is within 0.5% of the best of 125.

*Say:* published tree sizes were tuned on GPUs. The right size comes from the step-cost
curve of the chip. *Fix before presenting:* the figure's footnote says the NF4 rows
borrow BF16 acceptance, but its README says the NF4 panels now use measured NF4/INT6
acceptance.

### 19. Is this only Sphinx? A measured GPU check

![Retention GPU vs Sphinx](figD_retention_gpu_vs_sphinx.png)

- A GPU keeps about three quarters of its speculative speedup at 4 bits.
  Sphinx at 64 GB/s keeps half.
- Sphinx at 32 GB/s or with the 2x feed looks like the GPU again.
- So: a general effect (faster baseline, less to win) plus a Sphinx-specific step.

*Say:* small GPU sample (5 questions, chains only, BF16 drafters). Direction, not a
controlled comparison.

---

## Part 5. Status and plan (slides 20–22)

### 20. What is solid and what is not

| | status |
|---|---|
| Acceptance curves, BF16 and NF4/INT6 | measured (oracle replay, ≤160 tokens, 16–80 prompts) |
| Target-pass cost vs rows | modeled on the RTL-calibrated array path |
| The 1 → 2 row step | modeled; depends on the vector-unit feed rate |
| 2x feed, iso-area arrays | hypothetical design points |
| Lossless quantized tree verification | not established (6/6 live runs diverged) |
| Quality of the NF4 target, energy, KV / controller costs | not measured |

*No figure.* *Say:* state these before someone asks.

### 21. Next steps

1. Confirm the vector-unit feed rate; regenerate slides 9 and 12 on the answer.
2. Freeze one manifest: {BF16, NF4/INT6} × {plain, chain SD, EAGLE-3, DFlash + DDTree}.
3. Close the exactness gap in quantized tree verification (per-row INT6 scales).
4. Judge NF4 and INT8 target quality; measure INT8 acceptance.
5. Add the excluded costs: controller, KV gather, KIVI, peak memory, energy.
6. Scale to 80 questions × 2 turns with held-out tree selection.

*Say:* items 1–3 can each change the headline, so they come before any new method.

### 22. Summary and asks

- **Finding:** on a quantized systolic accelerator, the speculative speedup is set by
  DRAM weight delivery versus array weight ingest. At NF4/64 GB/s that costs half of it.
- **Recommendation today:** DFlash + DDTree, ~40 rows, 2.06x (26.6 tokens/s).
- **Asks:** the vector-unit feed rate; a decision on framing (mechanism paper vs
  configuration-selection framework); the real DRAM bandwidth target.

---

## Backup slides

| # | figure | use it when asked |
|---|---|---|
| B1 | `../fig2_sphinx_calibrated_20261103/bandwidth.png` | "show the step per precision and bandwidth" |
| B2 | `../fig2_sphinx_calibrated_20261103/fig1_clean.png`, `fig2_clean.png` | the SpecMQuant-style Figure 1 / Figure 2 for EAGLE-3 |
| B3 | `../fig2_sphinx_calibrated_20261103/out_acceptance_figs/E_why_rounds_end_by_depth.png` | "why not deeper trees?" (deeper trades the depth cap for misses) |
| B4 | `../dflash_ddtree_opt_20261112/figC_ladder.png` | chain → tree → best config → EAGLE-3 on the same prompts |
| B5 | `../dflash_ddtree_opt_20261112/figE_templates.png` | "does the prompt template change the ranking?" |
| B6 | `../sphinx_vllm_methods_20261113/fig4_vllm_throughput_speedup.png`, `fig5_vllm_acceptance.png` | the raw GPU sweep |
| B7 | `../sphinx_vllm_methods_20261113/fig1_accepted_tokens_per_step.png` | acceptance vs rows, both methods, both precisions |
| B8 | `../fig2_sphinx_calibrated_20261103/out_typical/` (`H`–`J`) | typical (lossy) acceptance vs depth |

## Figures used

New in this folder (rebuild with `python research/outline_20261116/make_figures.py`):
`figA_project_arc.png` (slide 8), `figB_ingest_law.png` (12),
`figC_speedups_do_not_multiply.png` (9), `figD_retention_gpu_vs_sphinx.png` (19),
`figE_bf16_premise.png` (5).

Existing, main deck: accept-length distribution (7), cost per step (10), verify cost vs
rows (11), iso-area (13), speedup by basis (15), drafter cost (16), acceptance by
precision (17), DFlash speedup vs rows (18).

Slides 3, 4 and 6 need a drawn diagram or a slide from the Sphinx deck; 14, 20–22 are text.
