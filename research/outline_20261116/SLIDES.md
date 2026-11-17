# Slide deck outline: quantization × speculative decoding on Sphinx

2026-11-16 · companion to [OUTLINE.md](OUTLINE.md) · 43 slides + 10 backup, 45 minutes

Each slide has one message (its title), at most one figure, at most three bullets, and a
note for what to say. Every latency is a Voyager cost-model estimate, not silicon.

| part | slides | minutes | what it does |
|---|---|---:|---|
| 1. Setup | 1–6 | 5 | the question, Sphinx, speculative decoding in one picture |
| 2. Speculation methods | 7–18 | 12 | how each method drafts, and what it costs on Sphinx |
| 3. Results | 19–25 | 8 | how it was measured; the speedups do not multiply |
| 4. Mechanism | 26–29 | 6 | the 64 weights/cycle rule |
| 5. Design space | 30–39 | 9 | the axes, what is explored, and the ideas |
| 6. Status and plan | 40–43 | 5 | what is solid, next steps, asks |

---

## Part 1. Setup (slides 1–6, 5 min)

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

### 3. Roadmap

- Methods: six ways to guess tokens ahead.
- Results and mechanism: what happens to them on a 4-bit systolic accelerator.
- Design space: which knobs exist, which I have turned, and which look worth turning.

*No figure.* Reuse the part table above.

### 4. Sphinx, and why plain decoding wastes it

- 2 mm², 7 nm, 64×64 matrix unit, 128-lane vector unit, 8.192 TOPS, 2 MB scratchpad.
- One decoded token streams every weight from DRAM but uses ~3% of the matrix unit.
  Prefill, which shares one weight load across many tokens, uses ~97%.
- So decode is limited by memory traffic, and the arithmetic sits idle.

*Figure:* the Sphinx deck's utilization slide (slide 15). *Say:* define "row" here: one
token position in a target pass. Plain decoding is one row.

### 5. Speculative decoding in one picture

- A cheap drafter proposes several tokens. The target checks them all in **one** pass.
  The longest correct prefix is committed, plus the target's own next token.
- `speedup = tokens committed per step ÷ (step time ÷ plain-decode time)`
- Greedy acceptance is lossless: the output equals plain greedy decoding.

*Figure to draw:* draft → verify (N rows, one weight load) → commit. *Say:* every method
in part 2 only changes the first box.

### 6. At BF16 the premise holds

![BF16 premise](figE_bf16_premise.png)

- A 64-row BF16 pass costs 286 ms against 262 ms for one row (+9%).
- That pass commits 5.1 tokens instead of 1.

*Say:* this is what we expected everywhere. Keep it in mind for slide 22.

---

## Part 2. Speculation methods (slides 7–18, 12 min)

### 7. Two choices define a method

| choice | options |
|---|---|
| **Who drafts?** | nothing (lookup) · a small LM · extra heads on the target · a small net fed target features |
| **How many drafter passes per step?** | k sequential · a few (one per tree level) · one |
| **What shape is verified?** | a chain (one guess per position) · a tree (several guesses per position) |

- More guesses per step raise acceptance. More drafter passes raise cost.
- On Sphinx each drafter pass is its own weight stream from DRAM, so passes are expensive.

*No figure.* *Say:* watch the "passes per step" column as we go; it decides the ranking.

### 8. Standard speculative decoding: a small model drafts a chain

- A draft LM runs k single-token steps. The target verifies k+1 rows in one pass.
- Pairs measured: Vicuna-7B + Llama-160M, Llama-3.1-8B + Llama-3.2-1B.
- k=7 with the 1B draft: 3.8 tokens/step, but 7 draft passes cost 110 ms next to a
  134 ms verify pass. **1.72x at BF16, 1.20x at NF4.**

*Figure:* left panel of `../method_comparison_20261112/fig2_accept_length_distribution.png`
(about a third of steps commit only 1 token; about a quarter commit all 8).
*Say:* the drafter is memory-bound too, and its passes cannot be parallelized.

### 9. Prompt lookup: draft without a model

- Copy the continuation of a matching n-gram from the prompt. No weights, no pass.
- Implemented (`decoders/ngram_speculative_decoder.py`); not yet priced on Sphinx.
- Why it stays on the list: it fills spare verify rows for free. Prior art (Graft, Token
  Recycling) reports small gains on 8B models.

*No figure.* Keep to 30 seconds.

### 10. Medusa: extra heads on the target

- Five heads read the target's last hidden state. Head *i* guesses token *t+i+2*.
  One extra pass drafts all five positions.
- Top-10 guesses per head are arranged into a fixed 63-path tree.
- Positions are guessed independently, so acceptance is low: 2.4 tokens/step.
  **1.97x at BF16, 1.19x at NF4** (Vicuna-7B, August basis).

*No figure.* *Say:* Medusa-2 also retrains the backbone (2.9 tokens/step, 2.36x / 1.39x),
so its target is no longer the original model.

### 11. How a tree is verified in one pass

![Draft tree](../../voyager_out/standard_sd_tree_search_20260907/tree_llama1b.png)

- All nodes go through the target together. An attention mask lets each node see the
  prefix and its own ancestors only.
- Verify rows = tree nodes. The mask costs nothing extra, because attention is dense.
- After acceptance, the winning path's KV entries are gathered into place.

*Say:* that gather has a data-dependent index list, which is an open DMA question for
the chip (backup B9).

### 12. EAGLE-1: draft from the target's features

- The drafter is one decoder layer that continues the target's **hidden states**, not
  its tokens, and reuses the target's output head. 367M parameters.
- Static 26-node tree, four drafter passes per step.
- 3.6 tokens/step. **2.74x at BF16, 1.63x at NF4** (Vicuna-7B, August basis, corrected).

*No figure.* *Say:* features carry more than tokens, so a tiny drafter guesses well.

### 13. EAGLE-3: a dynamic tree

![Rank attribution](../../deliverables/eagle_branch_analysis_20261014/figures/01_rank_attribution.png)

- Same drafter idea, fed features from several target layers. Shape = (nodes, depth,
  top-K): each of `depth` passes expands the K best nodes, then the best N are verified.
- Over a third of accepted tokens sit on a side branch. That is what the tree buys.
- 4.6–5.1 tokens/step at 40–60 nodes. **3.68x at BF16, 1.93x at NF4.**

*Say:* depth is paid serially: each level is another drafter pass (6.5 ms at NF4).

### 14. EAGLE-3 tree shape: wider is cheap, deeper is not

![Why rounds end](../fig2_sphinx_calibrated_20261103/out_acceptance_figs/E_why_rounds_end_by_depth.png)

- Acceptance is concave in tree size: most of the gain arrives by ~24 nodes.
- At depth 5, 42% of steps accept everything the tree had. Deeper trees remove that cap
  but mostly add misses.
- Width is free rows in one verify pass. Depth is extra drafter passes.

*Backup:* `../../deliverables/eagle_acceptance_20261013/figures/08_topology_and_depth_tradeoff.png`.

### 15. DFlash: draft a whole block in one pass

![DFlash drafter cost](../dflash_cost_sweep_20261112/figA_drafter_cost_vs_block.png)

- A 5-layer drafter (1.05B parameters) reads hidden states from five target layers and
  fills in a block of 10–16 future tokens at once. No token-by-token loop.
- One pass costs 27.9 ms at NF4 and is flat in block size.
- Official decoding verifies the block as a chain: 3.6 tokens/step.
  **2.98x at BF16, 1.59x at NF4.**

### 16. DDTree: a tree from that one pass

![Acceptance by block](../dflash_ddtree_opt_20261112/figA_acceptance_by_block.png)

- Take the top-k guesses at every block position, treat positions as independent, and
  pick the best N nodes. Still one drafter pass.
- +26–30% over the chain on every basis. Hollow markers are the chain.
- 4.6–4.9 tokens/step. **3.85x at BF16, 2.06x at NF4.** Best method so far.

*Say:* DDTree is published on Qwen. New here: Llama, ≤64 rows, and a quantized target.

### 17. Typical acceptance: trade exactness for tokens

- Accept a guess if the target gives it enough probability, even when it is not the top
  token. Output is no longer identical to plain greedy.
- EAGLE-3 typical (T=0.7): 6.8 tokens/step against 5.7 for greedy at the same tree shape.
- First judge pass (GPT-4o, 64 first-turn questions): no quality loss within ±0.5 points,
  with a possible drop on coding. Too small a test to put typical in the headline yet.

*Figure:* `../sphinx_vllm_methods_20261113/fig1_accepted_tokens_per_step.png` (dashed line).

### 18. The methods side by side

![Accepted length distributions](../method_comparison_20261112/fig2_accept_length_distribution.png)

| method | drafts with | drafter passes / step | verifies | tokens / step | speedup BF16 → NF4 |
|---|---|---:|---|---:|---|
| Standard SD, k=7 | 1B draft LM | 7 | chain, 8 rows | 3.8 | 1.72x → 1.20x |
| Medusa-1 † | 5 heads, 739M | 1 | tree, 32–64 | 2.3–2.4 | 1.97x → 1.19x |
| EAGLE-1 † | 1 layer, 367M | 4 | tree, 26 | 3.6 | 2.74x → 1.63x |
| EAGLE-3 | 1 layer, ~425M | 5 + carry | tree, 40–60 | 4.6–5.1 | 3.68x → 1.93x |
| DFlash chain | 5 layers, 1.05B | 1 | chain, 13 | 3.4–3.6 | 2.98x → 1.59x |
| DFlash + DDTree | 5 layers, 1.05B | 1 | tree, 40–56 | 4.6–4.9 | 3.85x → 2.06x |

† Vicuna-7B on the August basis; the rest are Llama-3.1-8B-Instruct on the November basis.

*Say:* the winner drafts once and verifies a tree. Now look at the last column.

---

## Part 3. Results (slides 19–25, 8 min)

### 19. How the numbers are made

- **Acceptance (numerator):** MT-Bench on Modal GPUs, or replay from saved target
  features on a CPU. From-scratch decoders with no `generate()` call for Medusa, standard
  SD and EAGLE-1; official code for EAGLE-1/3 and DFlash acceptance.
- **Cost (denominator):** each piece (target pass at N rows, drafter pass, carry)
  compiled with Voyager for Sphinx. 200+ compiled shapes on the RTL-calibrated compiler.
- **Bases:** BF16, INT8, NF4/INT6 at 64 and 32 GB/s, plus a hypothetical 2x array feed.

*Figure to draw:* two lanes, "GPU: tokens per step" and "Voyager: ms per step", joined.

### 20. Every method loses a third to a half of its speedup at NF4/INT6

![Project arc](figA_project_arc.png)

- Better drafters keep moving the BF16 result: 1.97x → 3.85x.
- The quantized result barely moves: 1.19x → 2.06x.
- All six methods show a similar gap, so it is not a property of any one drafter.

### 21. It is not acceptance: quantization costs few tokens

![Acceptance by precision](../fig2_sphinx_calibrated_20261103/out_acceptance_figs/A_tokens_vs_nodes.png)

- INT8 and FP8 track BF16. NF4/INT6 loses about 7% for EAGLE-3 at 64 nodes
  (5.15 → 4.80). Plain FP4 collapses.
- DFlash loses less: 2–4% on the matched prompts.
- So the lost speedup must come from the cost side.

### 22. The two speedups do not multiply

![Speedups do not multiply](figC_speedups_do_not_multiply.png)

- NF4 at 64 GB/s: 3.37x × 2.06x = **7.0x**, against 13.0x if they multiplied.
- INT8 nearly ties it (6.7x) with twice the weight bytes.
- The same NF4 model at 32 GB/s keeps most of the product (11.8x of 13.7x).

*Say:* this is the headline figure.

### 23. Where the time goes in one step

![Cost per step by part](../sphinx_vllm_methods_20261113/fig2_cost_per_step_by_part.png)

- NF4 at 64 GB/s: plain decoding is 78 ms. A DFlash tree step is 173 ms, of which
  145 ms is the target pass.
- Drafting is 16–21% of a step. Verification is the cost.

*Say:* crop to the "NF4, 64 GB/s" panel; the full grid is backup.

### 24. Best configuration on each basis

![Speedup by basis](../sphinx_vllm_methods_20261113/fig3_speedup_by_basis.png)

- DFlash + DDTree leads greedy EAGLE-3 on all seven bases: +2–6% at BF16, +4–5% at
  INT8, +5–10% at NF4.
- Today's Sphinx basis: 2.06x, 26.6 tokens/s.

### 25. A measured GPU shows the mild version of the same effect

![Retention GPU vs Sphinx](figD_retention_gpu_vs_sphinx.png)

- A GPU keeps about three quarters of its speculative speedup at 4 bits.
  Sphinx at 64 GB/s keeps half.
- Standard SD on the GPU drops below 1x once the target is quantized (1.41x → 0.58x).
- So: a general effect (faster baseline, less to win) plus something Sphinx-specific.

*Say:* small GPU sample (5 questions, chains only, BF16 drafters). Direction only.

---

## Part 4. Mechanism (slides 26–29, 6 min)

### 26. The cost is a step, not a slope

![Verify cost vs rows](../method_comparison_20261112/fig3_verify_cost_vs_rows.png)

- NF4: 1 row is 78 ms. 2 rows is 132 ms. 64 rows is 153 ms.
- BF16 has no step: 262 ms → 254 ms.
- After the step, 62 more rows cost 21 ms.

*Say:* a slope would mean compute. A step means the pass switched to a different limit.

### 27. One rule explains every point: 64 weights per cycle

![Ingest law](figB_ingest_law.png)

- One row runs on the vector unit, fed at the DRAM rate. Two or more rows run on the
  64×64 array, which shifts in one row of 64 weights per cycle, at any precision.
- BF16 at 64 GB/s delivers 32 weights/cycle: DRAM is the limit, rows are free.
  NF4 at 64 GB/s delivers 128: the array waits on its own fill.
- All eleven compiled precision/bandwidth points obey it.

*Say:* three different bases land exactly on 64 and all show no step. That is the test.

### 28. During verification, DRAM is idle over 40% of the time

![Resource busy](../../research2/specmquant_20260929/briefing/c_resource_busy.png)

- NF4, one row: DRAM is busy nearly the whole pass.
- NF4, 60 rows: the matrix unit is busy ~130 ms while DRAM is busy ~90 of 154 ms.
- Quantization shrank the DRAM time. It did not shrink the array's fill time.

*Say:* September compiler, same shape as today. This idle DRAM window comes back as an
idea on slide 37.

### 29. The open hardware question

- The whole split depends on the 1-row price: is the vector unit really fed at the DRAM
  rate?
- The HLS source reads as one 256-bit weight channel, i.e. 64 weights/cycle, the same as
  the array.
- If so: plain NF4 decoding is slower than modeled, the step disappears, and the 7.0x
  total becomes roughly 2x × 3.5x (estimate, not compiled). **The total holds; the split
  moves.**

*No figure.* *Say:* the ask for Jeffrey / the mentor is the calibration rows for an NF4
linear at N=1 and N≥2.

---

## Part 5. Design space (slides 30–39, 9 min)

### 30. The design space, and how much of it is explored

| axis | values tried | status |
|---|---|---|
| Decoding method | plain, standard SD, Medusa, EAGLE-1/3, DFlash chain, DDTree | explored |
| Tree shape | 4–160 rows, depth 3–13, top-K 1–10; 125 DFlash configs | explored |
| Target precision | BF16, INT8, NF4/INT6 end to end; FP8, NVFP4, FP4, W4A16 in part | mostly explored |
| Drafter precision | BF16 vs quantized with the target | settled: quantize it |
| DRAM bandwidth | 32, 64, 128, 256 GB/s | explored for cost |
| Array size and feed | 64×64; iso-area 64×128 / 64×256; 2x feed | modeled design points |
| Acceptance rule | greedy; typical | typical judged once, small sample |
| Context length, KV precision, batch size | one setting each | not explored |

*No figure.* *Say:* the next slides walk the axes that moved the answer.

### 31. The drafter axis: where a new drafter has to land

![Drafter cost vs yield](figF_drafter_cost_vs_yield.png)

- Up is more tokens per step. Left is cheaper drafting. Gray lines are equal speedup.
- Today verification is 145 ms, so 10 ms of drafting moves a step by only ~6%.
  Tokens per step is the lever.
- With cheap verification, drafting becomes a larger share, and one-pass drafters pull
  further ahead.

*Say:* any new method can be placed on this plane before it is run on Sphinx.

### 32. The tree axis: tree size is a hardware parameter

![DFlash speedup vs rows by basis](../dflash_ddtree_opt_20261112/figB_speedup_by_basis.png)

- Best tree: 40–48 rows at NF4/64 GB/s, about 56 at BF16.
- Remove the step (32 GB/s or 2x feed) and the best tree shrinks to 20–28 rows.
- Software tuning is exhausted: the first config tried is within 0.5% of the best of 125.

*Say:* published tree sizes were tuned on GPUs. *Fix before presenting:* the figure's
footnote says NF4 rows borrow BF16 acceptance; its README says they now use measured
NF4/INT6 acceptance.

### 33. The precision axis: quantize the drafter, reconsider the target

![Drafter precision](../../deliverables/eagle_acceptance_20261013/figures/07_drafter_precision.png)

- **Drafter:** a BF16 drafter accepts about the same but costs far more. Quantizing it
  won every pair tested (September basis).
- **Target:** INT8 has no verify step and keeps BF16-level acceptance for EAGLE-3, so it
  nearly ties NF4 at 64 GB/s (25.5 vs 26.6 tokens/s).
- A wrong guess costs acceptance, never correctness, so the drafter can go lower still.

*Say:* one attempt at 2-bit Medusa heads came out slower, because of explicit
dequantization. Precision by role is still open.

### 34. The bandwidth axis

![Verify/decode ratio by bandwidth](../fig2_sphinx_calibrated_20261103/bandwidth.png)

- BF16 shows the same step once DRAM reaches 256 GB/s. NF4 shows it from 64 GB/s.
- So the step is not about 4 bits. It is about DRAM outrunning the array.
- 32 GB/s restores the multiplier but lowers absolute speed (22.7 vs 26.6 tokens/s).

### 35. The array axis: spend the saved area on a wider array

![Iso-area arrays](../fig2_sphinx_calibrated_20261103/out_isoarea/isoarea_plain.png)

- 4-bit multipliers are smaller. At equal area NF4 could have a 64×128 array.
- That lifts EAGLE-3 from ~6.5x to ~9x over BF16 plain decoding.
- A wider array also raises the fill rate, which is why it helps.

### 36. Hardware ideas: fix the ingest path

| idea | what it changes | evidence |
|---|---|---|
| 2x array weight feed (2 rows/cycle + wider bank port) | removes the step | modeled: 2.06x → 3.00x, 38.7 tokens/s |
| Vector unit that reuses one weight load for several rows | makes small N cheap without the array | idea; needs a cost law in the compiler |
| INT8 target on the array | weights arrive at exactly the fill rate | modeled: no step; DFlash acceptance at INT8 not yet measured |

*No figure.* *Say:* faster fill alone or a wider port alone does nothing; both are needed.

### 37. Schedule ideas: use what sits idle

- **Draft during verification.** DRAM is idle ~45% of an NF4 verify pass (slide 28).
  The next draft could stream then. Prior art drafts during verify (PEARL, Speculative
  Speculative Decoding, Mirror-SD); none models two units sharing one DRAM.
- **Several streams per pass.** Acceptance is concave, so 4 trees of 16 nodes commit far
  more than one tree of 60. Needs parallel generation to supply the streams.
- Both go away if the ingest path is fixed, and both hit the exactness problem below.

*No figure.* *Say:* these are ideas, not results.

### 38. Algorithm ideas: more tokens per pass

- **One-pass drafters with higher acceptance.** PARD-2 has a Llama-3.1-8B checkpoint and
  reports large gains over EAGLE-3 on GPUs. Only acceptance transfers, so it needs our
  own run. Top untested lever.
- **Fill spare rows without a drafter pass:** prompt lookup, retrieved candidates.
- **Tried and dropped:** a 32k drafting vocabulary (−11–14% acceptance); calibrated or
  per-step tree sizes (±0.5%); a fixed Medusa-style tree for DFlash (−8%).

*No figure.*

### 39. What prior work already covers, and what is new here

| prior work | covers |
|---|---|
| Sequoia | tree sizing from a measured cost curve t(N) |
| SpecMQuant ("Speculative Decoding Meets Quantization") | the quantization × speculation conflict on GPUs |
| PEARL, Speculative Speculative Decoding | drafting during verification |
| DDTree | trees from one DFlash pass |

- **New here:** the *step-shaped* cost curve on a systolic array, the 64 weights/cycle
  rule that predicts it across precision and bandwidth, and the remedies it implies.

*No figure.* *Say:* position against these first; none of them models weight ingest.

---

## Part 6. Status and plan (slides 40–43, 5 min)

### 40. What is solid and what is not

| | status |
|---|---|
| Acceptance curves, BF16 and NF4/INT6 | measured (oracle replay, ≤160 tokens, 16–80 prompts) |
| Target-pass cost vs rows | modeled on the RTL-calibrated array path |
| The 1 → 2 row step | modeled; depends on the vector-unit feed rate |
| 2x feed, iso-area arrays | hypothetical design points |
| Lossless quantized tree verification | not established (6/6 live runs diverged) |
| Quality of the NF4 target, energy, KV / controller costs | not measured |

*Say:* the exactness gap: sibling rows share INT6 scale groups, so a masked sibling can
change a committed value. Rankings use oracle replay until that is fixed.

### 41. Next steps

1. Confirm the vector-unit feed rate; regenerate slides 22 and 27 on the answer.
2. Freeze one manifest: {BF16, NF4/INT6} × {plain, chain SD, EAGLE-3, DFlash + DDTree}.
3. Close the exactness gap in quantized tree verification (per-row INT6 scales).
4. Judge NF4 and INT8 target quality; measure INT8 acceptance.
5. Add the excluded costs: controller, KV gather, KIVI, peak memory, energy.
6. Scale to 80 questions × 2 turns with held-out tree selection.
7. Then one extension at a time: PARD-2 acceptance, INT8 target, draft during verify.

*Say:* items 1–3 can each change the headline, so they come before any new method.

### 42. Summary

- **Methods:** one-pass drafting plus a tree wins (DFlash + DDTree), because drafter
  passes are expensive on a memory-bound chip.
- **Finding:** on a quantized systolic accelerator the speculative speedup is set by
  DRAM weight delivery versus array weight ingest. At NF4/64 GB/s that costs half of it.
- **Design space:** tree size, target precision and the ingest path are the knobs that
  move the answer; drafter tuning is nearly exhausted.

### 43. Asks

- The vector-unit weight feed rate, and the real DRAM bandwidth target.
- A decision on framing: mechanism paper vs configuration-selection framework.
- Whether the DMA engine supports a runtime-indexed gather for the KV cache.

---

## Backup slides

| # | figure | use it when asked |
|---|---|---|
| B1 | `../fig2_sphinx_calibrated_20261103/fig1_clean.png`, `fig2_clean.png` | the SpecMQuant-style Figure 1 / Figure 2 for EAGLE-3 |
| B2 | `../../deliverables/eagle_acceptance_20261013/figures/08_topology_and_depth_tradeoff.png` | "how did you pick the EAGLE-3 shape?" (September basis) |
| B3 | `../dflash_ddtree_opt_20261112/figC_ladder.png` | chain → tree → best config → EAGLE-3 on the same prompts |
| B4 | `../dflash_ddtree_opt_20261112/figD_acceptance_bf16_vs_nf4.png` | DFlash acceptance, BF16 vs NF4/INT6 |
| B5 | `../dflash_ddtree_opt_20261112/figE_templates.png` | "does the prompt template change the ranking?" |
| B6 | `../sphinx_vllm_methods_20261113/fig4_vllm_throughput_speedup.png`, `fig5_vllm_acceptance.png` | the raw GPU sweep |
| B7 | `../../deliverables/sd_acceptance_20261013/figures/07_horizon_and_diverse_workload.png` | "does the workload matter?" (standard SD, September basis) |
| B8 | `../fig2_sphinx_calibrated_20261103/out_typical/` (`H`–`J`) | typical (lossy) acceptance vs depth |
| B9 | text | KV cache after acceptance: a gather with a data-dependent index list; KIVI's residual buffer changes when 1–5 tokens are appended per step |
| B10 | text | Medusa heads on one position instead of all tree nodes: same output, heads cost almost the same either way on Sphinx |

## Figures used

New in this folder (rebuild with `python research/outline_20261116/make_figures.py`):

| file | slide |
|---|---:|
| `figE_bf16_premise.png` | 6 |
| `figA_project_arc.png` | 20 |
| `figC_speedups_do_not_multiply.png` | 22 |
| `figD_retention_gpu_vs_sphinx.png` | 25 |
| `figB_ingest_law.png` | 27 |
| `figF_drafter_cost_vs_yield.png` | 31 |

Existing figures in the main deck: draft tree (11), rank attribution (13), why rounds end
(14), drafter cost (15), acceptance by block (16), accept-length distribution (18),
acceptance by precision (21), cost per step (23), speedup by basis (24), verify cost vs
rows (26), resource busy (28), DFlash speedup vs rows (32), drafter precision (33),
bandwidth (34), iso-area (35).

Slides 4, 5 and 19 need a drawn diagram or a slide from the Sphinx deck. Slides 8 and 17
reuse a panel of a figure shown elsewhere. The rest are text or tables.
