# Roofline findings: progress summary and options

Last updated 2026-10-05. This is the short entry point. It records what the
compute/memory roofline analysis has established, in the order we learned it,
with pointers to the data and code behind each step. The full source-level
walk-through is [briefing.md](briefing.md).

**All timings are Voyager cost-model estimates, not silicon or GPU
measurements.** Model: Llama-3.1-8B unless a stage says otherwise.

**October 4 experimental follow-up:** [spare-row search results](../experiments/spare_rows/README.md)
now cover deeper/reserved-path EAGLE, lookup augmentation, a small frozen-backbone
forecasting pilot, and persistent Jacobi. None established the requested 2×
gain; the original 24-node EAGLE remains best on the matched comparison.

**October 5 DPara/future-feature follow-up:** [implementation and results](../experiments/future_features/README.md)
cover five training campaigns and 26 trained configurations. On a new BF16
sequential-reference evaluation, ordinary DFlash reaches 3.567 useful tokens per
round, the best all-endpoint grid 2.200, and the broader shared-target forecast
bank 1.326. Forecast isolation works, but conditional proposal quality remains
the bottleneck. These are proposal-replay results, not live throughput or a
matched replacement for the older NF4 EAGLE comparison.

**Research directions:** [useful compute beyond larger EAGLE trees](useful_compute_directions.md)
connects recent conditional parallel drafting, rejected-state reuse, and endpoint
forecasting to concrete Sphinx row budgets and the measured requirements for 2×.

Vocabulary: **MU** = the 64×64 matrix array (`mma` in the compiler).
**MVU** = the vector unit (`vector`). **N** = token rows processed in one
forward pass (N=1 is plain decoding; N>1 is verification of a draft).
**NF4** = the 4-bit Sphinx weight format; **BF16** = the 16-bit reference.

---

## 1. Where we are now

Each layer is processed in chunks of weights. Three things happen at once per
chunk, and the chunk takes as long as the slowest:

| Stage | Priced in | Cycles per 4,096 weights |
|---|---|---|
| DRAM delivery | bytes | BF16: 128. NF4: 33 at 64 GB/s, 66 at 32 GB/s |
| Unit intake | MU: rows of weights. MVU: bytes | MU: 66 per 64×64 tile, always. MVU: ~32 at NF4 |
| Multiplies | token rows | about N on the MU |

One row (N=1) is sent to the MVU; anything more goes to the MU. Quantization
only shrinks what is priced in bytes, so it speeds up DRAM and the MVU but not
the MU's tile fill.

Headline, 64 GB/s basis:

| | BF16 | NF4 | Gain from quantization |
|---|---:|---:|---:|
| Plain decode, N=1 | 261.0 ms | 77.4 ms | 3.37× |
| Verify 60 positions | 283.8 ms | 154.4 ms | 1.84× |
| Verify ÷ decode | 1.09 | 1.99 | |

So at NF4 a verification pass costs about two decode passes, and speculative
decoding needs roughly twice the accepted tokens to break even. At 32 GB/s the
effect nearly disappears (verify ÷ decode = 1.30), because DRAM and the tile
fill are then matched.

---

## 2. How we got here

| # | When | Question | What we learned |
|---|---|---|---|
| 0 | Jul 28 | How big a tree is free on a memory-bound chip? | Paper roofline: about 30 nodes at NF4 |
| 1 | Jul 30 – Aug 5 | Does the compiler agree? | No step and a knee near 65 rows, not 30 |
| 2 | Aug 12–16 | What do real methods project to? | Quantization doubles speed but halves SD's relative gain |
| 3 | Sep 7 | What is the best EAGLE-3 tree on this chip? | 24–28 nodes ties 60; acceptance flattens fast; quantized trees are not exact |
| 4 | Sep 23 | Why does N>1 cost about 2× N=1 at NF4? | The MU's tile fill is slower than DRAM |
| 5 | Sep 29 | Does a matched campaign confirm it? | Yes: 3.37× vs 1.84×, with controls |
| 6 | Sep 29–30 | Which lines of the cost model produce it? | Source walk-through; four earlier beliefs corrected |
| 7 | Oct 1–4 | What is the general rule, and what can be done? | Bytes vs counts; basis dependence; single-stream ceiling; options |

### Stage 0. Paper roofline (Jul 28)

Step time = max(weight bytes ÷ bandwidth, N × multiplies ÷ compute rate).
Predicted about 30 free tree nodes at NF4 and that a 64-node tree would be a
net slowdown. Kept as intuition only.
Evidence: project notes, `CLAUDE.md` §6 (repo root).

### Stage 1. First compiler sweeps (Jul 30 – Aug 5)

Vicuna-7B, one layer plus head. Cost was flat to N≈64 (1.13–1.15× of N=1) and
the knee sat near N≈65, twice the sketch. At the time this was put down to
about 3 ms of unexplained N-independent overhead.

Current reading (not re-run): those sweeps used the compiler's 64-lane vector
fallback, so the N=1 path was itself limited to about 64 weights per cycle,
the same rate as the MU's tile fill. That hid the step that appears once the
MVU is set to 128 lanes.

Evidence: [milestone1/decode_sweep.csv](../../../voyager_out/milestone1/decode_sweep.csv),
[milestone1_64gbs/decode_sweep.csv](../../../voyager_out/milestone1_64gbs/decode_sweep.csv),
[m1_probe/](../../../voyager_out/m1_probe/). Scripts:
[voyager_milestone1_decode_sweep.py](../../../tools/voyager_milestone1_decode_sweep.py).

### Stage 2. Method projections (Aug 12–16)

Medusa with compiled heads peaked at 1.87× (N=32). EAGLE-3 projected 15.0
tok/s at BF16 (3.74× over plain decode) and 28.2 tok/s quantized (1.94×).
First sign that the two speedups do not multiply.

Evidence: [voyager_medusa_results_2026-08-12.md](../../../docs/voyager_medusa_results_2026-08-12.md),
[followups summary](../../../voyager_out/followups_steps1_3_ctx512_20260816/summary.md),
[eagle1_sphinx_results.md](../../../docs/eagle1_sphinx_results.md).

### Stage 3. EAGLE-3 tree search at 32 GB/s (Sep 7)

- A 24-node tree projects 20.24 tok/s against 19.53 for the default 60 nodes.
- Acceptance is strongly concave in tree size (tokens per round):
  8-node chain 2.92; 12 nodes 3.63; 16 nodes 3.96; 24 nodes 4.30; 60 nodes 4.8.
- Drafter passes cost about 7 ms each regardless of width (1 to 10 nodes).
- **Correctness problem:** quantized tree verification failed exact agreement
  with sequential greedy in 6 of 6 runs. Shared INT6 scales let a masked
  position change a committed value.

Evidence: [eagle3_search_results_2026-09-07.md](../../../docs/eagle3_search_results_2026-09-07.md),
[quant_screen_summary.json](../../../voyager_out/eagle3_search_20260907/quant_screen_summary.json),
[quant_final_summary.json](../../../voyager_out/eagle3_search_20260907/quant_final_summary.json),
[mask_isolation_diagnostic.json](../../../voyager_out/eagle3_search_20260907/mask_isolation_diagnostic.json).
Cost sweeps: `voyager_out/eagle3_search_20260907/{target_mixed,target_bf16,draft_int6,draft_bf16}/`.

### Stage 4. Ingest-bound diagnosis (Sep 23)

Traced the N=1 → N>1 jump to one line of the tiler: a 64×64 weight tile takes
`rows + 2 = 66` cycles to load, independent of precision. A patched compiler
copy with two rows per cycle and a wider bank port brought N=2 back level with
N=1 (76.7 vs 76.9 ms).

Evidence: recorded in session notes only. **The patched compiler and probe CSV
were not committed.** The patch is two knobs (rows per cycle, bank width) and
can be redone on the pinned snapshot.

### Stage 5. Matched campaign (Sep 29)

Eighteen profiles on one hardware configuration (64 GB/s, 128 lanes, 2 MiB
scratchpad). Results in section 1. Supporting details:

- N=1 → N=7 adds 59.8 ms; 96% of it is in the weight projections and head.
- DRAM idle time rises from 8 ms to 65 ms; MU busy time is about 133 ms at
  both precisions.
- N=7 costs 137.2 ms, N=24 142.7 ms, N=60 154.4 ms: rows are nearly free.
- Controls: chain vs tree identical; 2-layer check matches 1 layer × 32;
  4× DRAM bandwidth gives only −11.5%; an 8×64 array is 20% slower.
- Round costs: standard SD (k=6) 231.2 ms, EAGLE-3 (N=60) 193.9 ms at NF4.

Evidence: [profile_report.md](../../../research/specmquant_20260929/profile_report.md),
[components.csv](../../../research/specmquant_20260929/components.csv),
[rounds.json](../../../research/specmquant_20260929/rounds.json),
`research/specmquant_20260929/runs/<run>/operations.json`.
Code: [run_profile.py](../../../research/specmquant_20260929/run_profile.py)
(hardware pinned at lines 82–87),
[analyze.py](../../../research/specmquant_20260929/analyze.py).

### Stage 6. Source-level briefing (Sep 29–30)

Read the cost model line by line and tied every number to a field. It
corrected four things we had believed:

| Earlier belief | Correction |
|---|---|
| KV traffic is reported as zero | It is not, in these runs (5.8 MB NF4, 8.4 MB BF16 per probe) |
| The MVU is busy for 112 of 137 ms during verification | That is a reservation rule: any fused kernel books both units for its whole duration |
| BF16 on the MVU at 24.8% utilization is unexplained | The MVU is priced as fed at the DRAM byte rate, so a BF16 lane group takes 4 cycles |
| A 256-lane MVU is slower for unknown reasons | Padding: the V-cache quantizer's last dimension is rounded 128 → 256 |

It also found that K is cached as packed INT6 while V is cached as BF16 and
re-quantized in full every layer, every pass (3.1 ms).

Evidence: [briefing.md](briefing.md),
[decisions_hidden_in_code.md](decisions_hidden_in_code.md),
[part2_all_kernels.md](part2_all_kernels.md),
[trace_viewer.html](trace_viewer.html).

### Stage 7. Synthesis (Oct 1–4)

- **Bytes versus counts.** The table in section 1. This is the general form of
  "quantization and speculation compete for the same slack."
- **The result depends on DRAM speed.** It reconciles stage 1 with stage 5:

  | Basis | Verify 60 ÷ decode | NF4 EAGLE-3 break-even | BF16 break-even |
  |---|---:|---:|---:|
  | 64 GB/s | 1.99 | 2.50 tokens | 1.38 |
  | 32 GB/s | 1.30 | 1.59 tokens | about 1.48 |

- **MU utilization is about N ÷ 66.** Rows are free to roughly 60–66, then
  cost grows linearly.
- **Single-stream improvements are capped.** On the Sep 7 accounting an
  EAGLE-3 round is 246.5 ms (196 verify, 44 draft, 6 control) for 4.8 tokens.
  Free drafting gives +22%; paper-level acceptance gives +27%; both give +55%.
- **At 32 GB/s, most of verification's extra cost is tree-sized data going
  through DRAM** (attention scores, activations): DRAM busy grows 135 → 173 ms
  from N=1 to N=60.

Evidence: derived from the stage 3 and stage 5 data. The per-chunk and
per-round tables were produced interactively and are not saved as files.

---

## 3. Bottlenecks, in order of size

1. **MU tile fill** (NF4, 64 GB/s): 66 cycles per tile against 33 for DRAM.
   Doubles every weight layer and the head when N>1.
2. **Sequential passes.** Every drafter pass and every verification pass
   streams its weights once. Depth costs time; width does not.
3. **Tree-sized DRAM traffic.** Scores written by QKᵀ and read back by
   softmax; outputs; activations. Dominant at 32 GB/s.
4. **Stages quantization does not touch.** Softmax (12.2 ms at N=60), the
   V-cache re-quantization (3.1 ms), norms and rotary (about 5 ms at N=60).
5. **Acceptance saturates.** The last 48 of 60 rows add about 1.2 tokens.

## 4. Assumptions not yet confirmed

| Assumption | Where it lives | If wrong |
|---|---|---|
| The array loads one weight row per cycle (66 per tile) | [tiler.py:1107](../../../scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py#L1107) | The NF4 verification penalty shrinks or vanishes |
| The next tile loads while the current one computes | [tiler.py:1120](../../../scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py#L1120) | Wide trees stop being free (cost becomes 66 + N per tile) |
| A fused MU kernel occupies the MVU throughout | [reporting/cost.py:149](../../../scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/cost.py#L149) | Decides whether the MVU can do other work during verification |
| The MVU is fed at the DRAM byte rate | [tiling/cost.py:127](../../../scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/cost.py#L127) | Changes the BF16 baseline and the 3.37× |
| DRAM bandwidth is 32 or 64 GB/s | [sphinx_hardware_parameters.md](../../../docs/sphinx_hardware_parameters.md) | Selects which column of the stage 7 table applies |
| Quantized tree verification is exact | Stage 3 | Currently false; needs per-row scales |

Other cost-model rules referenced above: one-row dispatch at
[node_info.py:212](../../../scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/node_info.py#L212)
and [tiler.py:2198](../../../scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/transform/tiling/tiler.py#L2198);
DRAM cycles at [reporting/cost.py:85](../../../scratch/standard_sd_search_20260907/voyager-compiler/src/voyager_compiler/codegen/reporting/cost.py#L85).

## 5. Potential solutions

Status key: **estimated** = arithmetic from existing runs, not compiled;
**reported** = GPU result from a paper on other models; **untested** = no
number yet.

| Direction | Idea | Expected effect | Status | Needs |
|---|---|---|---|---|
| Hardware | Load two weight rows per cycle into the array | Verify ≈ decode at 64 GB/s | Probe in stage 4, not committed | The real fill rate from the designers |
| Scheduling | Split each weight layer across MU and MVU | −20% at N=7, −3% at N=60 | Estimated | Compiler change; MVU actually free |
| Scheduling | Draft during verification using idle DRAM | Standard SD round 231 → about 169 ms at best | Estimated | 64 GB/s only; prior work: PEARL, Speculative Speculative Decoding |
| Scheduling | Send attention scores to softmax without a DRAM round trip | Up to about 8 ms at 64 GB/s | Estimated | Compiler change |
| Scheduling | Attend only to the live cache; keep V quantized | Part of 12 ms; 3 ms | Estimated | Compiler change; scale-group checks |
| Algorithm | Size the tree to the array, never verify small trees | Uses free rows | Stage 3 search done at 32 GB/s | Sequoia's optimizer with our cost curve |
| Algorithm | Fill rows with retrieved candidates (Graft, Token Recycling) | +6% over EAGLE-3 on Llama-3.1-8B | Reported | Acceptance run |
| Algorithm | Parallel drafter (PARD), one pass for K tokens | Removes most of standard SD's 94 ms of drafting | Reported 3.67× on GPU; untested here | Acceptance run and one compiled K-row draft pass |
| Algorithm | Split the rows across independent streams, each with a small tree | About 3.3× aggregate for 4 streams × 16 nodes | Estimated from the stage 3 acceptance table | Parallel workloads; per-row scales; a compiled multi-stream pass |
| Precision | 8-bit weights where the fill is the limit | Same verify time, better accuracy | Blocked | MXINT8 fails in the compiler (`dtype is not a valid dtype: None`) |

Prior work that overlaps these and must be cited: Sequoia (hardware-aware tree
sizing), PEARL and Speculative Speculative Decoding (drafting during
verification), SmartSpec and MagicDec (batch size versus speculation length).

## 6. Next steps

1. Ask the hardware designers three questions: the real array fill rate,
   whether fill overlaps compute, and the target DRAM bandwidth.
2. Redo and commit the stage 4 patched-compiler probe so the fill-rate
   sensitivity is reproducible.
3. Fix row isolation under quantization (per-row scales) before any exactness
   claim for trees or streams.
4. Cheap acceptance runs: retrieval rows on EAGLE-3; PARD with the
   Llama-3.2-1B draft; Skeleton-of-Thought prompts to measure how much of an
   answer is parallel.
5. Compile one multi-stream pass (S caches, S × n rows) to replace the
   per-stream cost estimate.

## 7. Reproducing the core data

```sh
# Stage 5 campaign and report (reuses existing successful runs)
/opt/anaconda3/bin/python -B research/specmquant_20260929/run_campaign.py
/opt/anaconda3/bin/python -B research/specmquant_20260929/make_report.py

# One extra profile, e.g. target at N=2 (use a new output folder)
/opt/anaconda3/bin/python -B research/specmquant_20260929/run_profile.py \
  --kind target --tokens 2 --precision nf4 \
  --output research/specmquant_20260929/runs/target_nf4_n2
```

`run_profile.py` checks the compiler snapshot against commit `67a0e90` and
refuses to run if any file differs, so patch a copy, not the snapshot.
