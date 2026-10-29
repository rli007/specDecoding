# Research-question diagnosis — 2026-10-28

Working document for iterating with Ryan. Produced from a full read of the repo, the Oct 27
framing drafts, the Sept 29 profile campaign, the Voyager hardware generator at
`~/Desktop/voyager`, and upstream `voyager-compiler` history, plus a 29-agent review
(6 readers, 3 literature checks, 4 competing framings, 2 judges, 12 adversarial refuters,
1 completeness critic). Every latency below is a **Voyager cost-model estimate** unless it
says "RTL" or "measured". Nothing here is silicon or GPU timing.

Glossary (first use): **MU** = 64x64 systolic matrix unit; **MVU** = 128-lane matrix-vector
unit (the N=1 decode path); **N** = token rows in one target pass; **tile fill** = cycles to
shift a 64x64 weight tile into the array; **port / beat** = the 32-byte memory response word
a unit receives per cycle; **weight-stationary** = weights sit in the PEs while activations
stream past; **ridge point** = N at which compute time equals memory time; **basis** = one
full hardware-parameter set (DRAM GB/s, scratchpad, lanes, bank width, context);
**oracle replay** = acceptance replayed against a sequential quantized target instead of a
live packed tree verifier; **II=1** = HLS directive for one loop iteration per cycle.

---

## 1. Why Sphinx fails (the notes' first deliverable), cost model, 64 GB/s basis

Llama-3.1-8B-Instruct, pinned compiler 67a0e907, 64x64 MU, 128-lane MVU, 2 MiB scratchpad,
16 x 128 B banks, ctx 1024 / 2048 cache slots, one layer + head extrapolated x32
(`research/specmquant_20260929/profile_report.md`).

1. **N=1 decode runs on the MVU and is DRAM-bound**: 77.4 ms, 1.23x the 62.7 ms weight-stream
   floor. Quantization helps it fully: BF16 261.0 ms -> NF4 77.4 ms (3.37x).
2. **Any N>=2 is dispatched to the MU** (`node_info.py:211-224`, `is_fully_connected`), where a
   64x64 weight tile enters at one decoded row per cycle (64, charged 66 in the snapshot)
   regardless of precision, while NF4 DRAM delivers a tile in ~33 cycles. The array waits on
   its own shift-in: N=7 costs 137.2 ms; DRAM is idle 63.5 of 154.4 ms at N=60; MU utilization
   is about N/66. Quantization helps verify only 1.84x (283.8 -> 154.4 ms at N=60).
3. **Verify/decode ratio rises 1.09 (BF16) -> 1.99 (NF4)**: the same shape as SpecMQuant's W4A16
   panel, but the step is at the MVU->MU dispatch switch, not a smooth roll-off.
4. **Rows 7 -> 60 cost only +17 ms**, almost all dense attention over the allocated 2048-slot
   cache (10.8 -> 22.8 ms); FFN stays 91.8 -> 92.0 ms. Rows are nearly free after the switch.
5. **Depth is paid serially**: each EAGLE-3 frontier call costs ~7.2 ms regardless of width;
   V is re-quantized every pass (3.1 ms); the only N-growing term is attention over the
   allocated extent, so "context sensitivity" in the model is a cache-extent artifact until
   the extent is varied.
6. **Break-even committed tokens**: 2.50 (EAGLE-3 N=60), 2.99 (chain k=6). Single-stream
   software ceilings: 1.26x (free drafting), 1.31x (halve FFN)
   (`research2/specmquant_20260929/briefing/batch1_efficiency_analysis.md`).
7. **Acceptance is concave and flat past ~24 nodes**: 8-chain 2.92, 12 nodes 3.63, 16 3.96,
   24 4.30, 60 4.8 tokens/round; 24 ties 60 in projected tok/s (20.24 vs 19.53, held-out
   CI -3.1..+9.7%).
8. **Quantized tree verification is not lossless**: 6/6 live runs diverged from sequential
   greedy because shared INT6 microscaling groups let a masked sibling change a committed
   value's scale. All quantized-target acceptance used for ranking is oracle replay.
9. **Basis dependence**: on the Sept 7 basis (32 GB/s, 64-lane fallback, 32 B bank, 1.75 MiB,
   1024-element buffers) the ratio is 1.18 -> 1.30. Five parameters differ, so this is not a
   controlled bandwidth result. No 32 GB/s control exists on the Sept 29 configuration.

## 2. What the Oct 27 research question gets right and wrong

**Right**: naming the three coupled effects (operand delivery vs nominal roofline; precision
affects cost and yield; batching/context move the amortized resource) and the three
sub-questions. The notes add real clarity: three representative points instead of sweeps,
Sphinx first and explain its failure, read the controllers and pipelines in the HLS C,
separate "new scheduling vs new algorithm".

**Wrong / overbroad**: it is three papers stapled together (characterization; a DSE-framework
contribution whose "without exhaustive evaluation" evaluation would score Voyager against
Voyager; architectural guidance), over three scales x three methods x NVFP4/KV4-8 x batching x
context, most of which has zero rows in the 49-family ledger (no GPU latency, no TPU/Trainium
model, no B>1 export, no NVFP4, no KV4/8 in the EAGLE path, no HLS read). Sub-question 1 is
load-bearing, and in this repo it collapses to how two ingest terms are priced.

**Three places the notes conflate layers**:
- "bigger trees, free compute in systolic array" is stated as an algorithm lever; it is a
  schedule-plus-datapath result (rows are free only after the dispatch switch, and acceptance
  saturates at ~24 nodes anyway).
- "Voyager compiler doesn't know about GEMV" is wrong as a hardware statement (one-row shapes
  do go to the MVU) and right as a cost-law statement (no multi-row weight-reuse law for the
  MVU). So "extending GEMV to multiple reuse" is first a compiler question, then a datapath one.
- "quantize more -> fewer accepted tokens" is measured only on the draft side (+-0.08
  drafts/round); the target side is unmeasured and blocked by the exactness defect. The
  testbench already says this is "a hypothesis, not a law".

**Why "everything has different bottlenecks" argues for characterization first**: a method or
a hardware change is a bet that one resource is the limiter, and the repo has shown the limiter
moves between MU tile ingest (64 GB/s, NF4), tree-sized DRAM bytes (32 GB/s), and sequential
drafter calls. The Oct 4-5 spare-row screens (every filler worse than the 24-node control;
26 trained configs best 2.20 vs 3.57) are what betting before characterizing looks like.

## 3. New facts verified today from source (not in any repo doc)

### 3a. The hardware generator is on this laptop
`~/Desktop/voyager` (commit 23e956f, 2026-01-29) is the Voyager HLS/SystemC generator Sphinx was
built with. Reading needs no tools; building the SystemC sim needs `CATAPULT_ROOT`
(`Makefile:6,23,111`) and the sim is not cycle-accurate (`README.md:142`). No Chipyard/SoC
wrapper is in the tree.
- `src/ProcessingElement.h:58-76`: each PE pops one weight per cycle (II=1) into a 1-deep FIFO
  plus an active register, so one tile can preload while the current tile computes. This is
  the tiler's `max(load, reuse)` rule, in silicon-shaped form.
- `src/MatrixProcessor.h:242-279`: pushes one **decoded** row of `cols` weights per cycle. A
  64x64 tile = 64 cycles, priced in counts: NF4/INT4/INT2 storage is decoded to INT6 before
  the array, so storage width does not change fill time.
- `src/ArchitectureParams.h:140-143` (MXNF4 build): `OC_PORT_WIDTH = OC_DIMENSION*4` bits =
  **256 b = 32 B per beat**; `MV_UNIT_WIDTH = 2*OC` = 128 lanes.
- `src/Accelerator.h:57-73`, `src/matrix_vector_unit/main.h:530-535`, `src/Utils.h:30`: the MVU
  has **one** 32 B weight channel; `num_words = ceil(bits*width/port_width)`, so a 128-lane NF4
  pack is 2 beats (3 at INT6). The MVU ingests at most 64 NF4 weights/cycle, the same as the
  MU's row fill. The pinned compiler prices the MVU feed at `dram_bandwidth/frequency` =
  64 B/cycle (`tiling/cost.py:127-148`, `hardware_config.py:109`), i.e. 128 weights/cycle.
  **If the SoC path is 32 B/cycle, the snapshot is ~2x optimistic about N=1 decode, and the
  1.99 ratio shrinks before any hardware change.**
- `VectorMacUnit.h`: no multi-vector input. Multi-row GEMV on the MVU is a datapath change.

### 3b. Upstream compiler is already RTL-calibrated on exactly these terms
Pinned snapshot 67a0e907 is dated 2026-09-08. Upstream `jeffreyyu0602/voyager-compiler` main
(db08440, 2026-10-11) has 14 later cost-model commits; two matter directly:
- **da69927 (Jeffrey Yu, 2026-09-16)** "price the scratchpad bus per request and a GEMV at its
  unit width": "a matrix-vector GEMM was priced at the vector lane count, so a 2-bit KIVI P.V
  came out at half its RTL speed"; "the matrix unit's operand tiles were priced by their bytes,
  while the weight controller fetches one PE-array row per request in whole beats, so an int6
  attention matmul on the array cost 128 beats per 64-row block against 96 priced"; adds
  `matrix_vector_unit_width`, prices GEMV through `gemv_lanes` with bank switches; "verified
  against the Sphinx RTL: P.V 1.02, down_proj 0.97 ... reproduces the waveform's 128 / 96 / 64
  beats per block". 128/96/64 beats per 64-row block is a 32 B port with whole-beat rows
  (INT6 2 beats/row, NF4 1 beat/row): the RTL confirms the port width read in 3a.
- **34ceff2 (Jeffrey Yu, 2026-09-17)**: removes the +2 ("two cycles the array never pays"),
  fill = IC partition = 64 cycles, "verified on the Sphinx RTL ... 152 other calibration rows
  unchanged".
- e613cbe (2026-09-11): RTL calibration keyed per kernel; report workbook gains a Calibration
  sheet; `--compile_single_layer` became `--num_hidden_layers N`.

**Consequence**: the "unconfirmed fill-rate assumption" in the briefing is half confirmed
(1 row/cycle, 32 B port, by the compiler author's RTL waveforms) and the compiler has since
been corrected in both terms. Every September headline number comes from a pre-calibration
compiler. The first action is a rerun on upstream main, and the question for Jeffrey is "may I
see the calibration rows for an NF4 linear at N=1 (MVU) vs N>=2 (MU)?", not "how many rows per
cycle?".

## 4. Three-layer table (the notes' "new scheduling vs new algorithm")

| Layer | Finding | Where |
|---|---|---|
| Schedule / compiler | One-row shapes only go to the MVU; no multi-row MVU cost law | `node_info.py:211-224`, `tiler.py:2198` |
| Schedule / compiler | MVU feed priced at DRAM bytes/cycle (fixed upstream in da69927) | `tiling/cost.py:127-148` |
| Schedule / compiler | +2 fill cycles the array never pays (removed upstream in 34ceff2) | `tiler.py:1107` |
| Schedule / compiler | Fused kernels reserve MU+MVU for their whole span (a reservation rule, not a hazard) | `reporting/cost.py:149-151` |
| Schedule / compiler | Chain and tree masks cost identically (dense mask addend) | ledger E37 |
| Schedule / compiler | 256-lane MVU "slower" = padding of the V-quantizer dimension | `padding.py:602-614` |
| Datapath (HLS) | PE weight chain II=1, 1-deep FIFO; one decoded row per cycle into the array | `ProcessingElement.h:58-76`, `MatrixProcessor.h:242-279` |
| Datapath (HLS) | One 32 B memory channel per unit stream; MVU pack = 2 beats at NF4 | `ArchitectureParams.h:140-143`, `Accelerator.h:57-73`, `Utils.h:30` |
| Datapath (HLS) | Generic (non-MX) build: `OC_PORT_WIDTH = OC_DIMENSION*WEIGHT_DTYPE_WIDTH` (precision-dependent port) | `ArchitectureParams.h:296-297` |
| Algorithm | Tree shape, not size: 24 ties 60; pool re-selection N'=32 +4.3% (what-if) | `docs/eagle3_search_results_2026-09-07.md`, `deliverables/eagle_branch_analysis_20261014` |
| Algorithm | Drafter precision: +-0.08 drafts/round for -27..-35% draft cost | `deliverables/eagle_acceptance_20261013` |
| Algorithm | Per-category failure modes (depth-capped coding/math, drafter-miss roleplay) | same |

Rule already in the plan (`experiment_plan.md:96`): if rows exist but a compiler rule prevents
reuse, fix dispatch/tiling before proposing new silicon.

## 5. What EAGLE fixes that chain SD fails (from the Oct 13-14 deliverables)

- Chain SD: 23-26% zero-accept rounds; 70-89% of unused proposals are tail-invalidated after the
  first mismatch; rounds accepting >=8 are 36% of rounds but 78% of tokens (7B/160M).
- EAGLE-3: zero-accept 7-11%; 36% of accepted tokens arrive through non-top-1 branches; but
  25-33% of rounds hit the 6-draft depth cap (supplying 45-52% of accepted drafts), and
  86-94% of verified nodes are wasted (utilization 14.3% at 24 nodes, 6.5% at 60).
- Drafter top-1 accuracy is flat 66-70% per depth, so acceptance decays multiplicatively.
- BF16 selection ties at the cutoff in 21-44% of rounds: a hardware verifier port needs
  deterministic parent-first tie-breaking.

## 6. KV, context, batching, NVFP4 (the notes' other axes)

- KV: 128 KiB/token BF16 for the 8B GQA target (64/32 KiB at 8/4-bit). At ctx 1024 the NF4 pass
  streams ~4 GB of weights vs 5.8 MB of KV; KV rivals weights only near ~32k tokens (BF16 KV)
  or ~128k (KV4). K is cached as packed INT6, V as BF16 re-quantized every pass. KIVI's
  residual buffer changes when 1-5 tokens append per step. 22 of 899 8B tree rounds hit the
  KIVI pruning guard.
- Batching: no B>1 export has ever run, but a B-stream verify is a [B*N, 4096] row block with a
  block-diagonal mask, the same graph topology as the tree mask (one-layer probes avoid the
  multi-layer export bug). Multi-stream row splitting (4 x 16 nodes) is batching by another
  name; MagicDec / SmartSpec own that trade on GPUs. SpecMQuant never states its batch size.
- NVFP4 cannot run natively on any proposed point: Sphinx is NF4-in-INT6 block-64 E5M3; Trainium2
  TensorE has no FP4 (MXFP4 is Trainium3); MXINT8 already crashes the pinned tiler. Keep it as
  a format caveat or an emulated numerics-only axis.

## 7. The three avenues, judged

Both judges (a PC-reviewer lens and an advisor lens) ranked: hardware/ingest-law spine > DSE
characterization > SpecMQuant-trend reproduction > spare-compute method. One paper, not three:
- **Spine (hardware/ingest law)**: verification on a weight-stationary quantized accelerator is
  bounded by the weight-ingest path (array rows/cycle and port bytes/cycle), so quantization
  shrinks everything priced in bytes and leaves the count-priced fill alone; characterize that
  law across precision x bandwidth x scale and compare matched-resource remedies (2-row fill +
  2x port; M-vector weight-sharing MVU; INT8 target on the count-bound MU). First gate is the
  rerun on the calibrated compiler, not new silicon.
- **Front half (trend)**: reproduce SpecMQuant Fig. 2 on the systolic model and place Sphinx@32/64,
  A100, 3090, Trainium2/TPU published peaks on a bytes-per-param vs per-array-bandwidth chart.
  Note: the pure roofline N* = ridge x bytes/param / 2 (A100 W4A16 38 vs FP16 153; 3090 19 vs 76)
  already reproduces the figure's shape; the systolic-specific residual is the count-priced
  fill floor, and the GPU "Marlin roll-off" story is our inference, not the paper's claim.
- **Back half (DSE)**: a rank map of best (method, size, precision) per (point, regime, category)
  from a common-basis cost rerun joined to the saved per-category acceptance tables. Demote
  "calibrated model beats roofline at equal compile budget" to an appendix.
- **Cut**: the spare-compute method paper (screened negative; PEARL/SSD/Mirror-SD/PARD/Graft
  territory); keep only the exact per-token-V verification contract as an enabler.

Prior art the DSE claim must position against: GenZ (SD + bytes factor in a platform
roofline), DFModel (tree SD acceptance sweep on SN40L), LLMCompass (microarchitectural DSE incl.
TPUv3), SpecPIM (DSE for SD hardware, PIM), SPECTRA (per-kernel systolic/lane switching), "SD:
Performance or Illusion?" (MLSys'26 trace-driven simulator). No tool combines method x precision
x microarchitecture with measured acceptance; the delta is the count-priced ingest term plus
category-conditioned accepted-length distributions. Multi-vector GEMV weight reuse as a
verification engine was not found in any accelerator paper (closest: SPECTRA M=1 lanes, EVA
multi-request tile reuse, Marlin / llama.cpp small-M kernels in software).

## 8. Draft sharpened question (to iterate, not final)

On a weight-stationary quantized accelerator with a software-managed scratchpad, is the
speculative-verification penalty a property of the weight-ingest datapath (array rows per
cycle and port bytes per cycle, priced in counts) rather than of DRAM bandwidth or MAC count;
across which precision x bandwidth x array-scale regimes does that change which decoding
configuration wins; and which matched-resource change to the ingest path restores composition
of the quantization and speculation speedups most cheaply?

## 9. Next experiments, in order (all $0 GPU unless noted)

**E0 (new, first): rerun the Sept 29 matrix on upstream main.** Copy, never patch, the pinned
snapshot; keep both.
```bash
cd ~/Desktop/voyager/voyager-compiler && git log -1 --format='%h %ad %s' --date=short origin/main
```
```bash
git -C ~/Desktop/voyager/voyager-compiler worktree add ~/Desktop/specDecoding/scratch/voyager-compiler-db08440 db08440
```
Then adapt `research/specmquant_20260929/run_profile.py` to the new snapshot path and flags
(`--num_hidden_layers 1` replaces `--compile_single_layer`; set `matrix_vector_unit_width 128`
and the bank/port fields explicitly) and rerun target N in {1,2,7,24,60} x {NF4, BF16}. Read the
new workbook's Calibration sheet. Kill condition: if N=1 rises toward ~130 ms and N=7 stays
~137 ms, the 1.99 ratio was a pricing artifact and the paper's claim becomes "the whole weight
path, not DRAM, sets composition". Cost: 1-2 days, ~20 compiles.

**E1: HLS read + one question to Jeffrey** (reading guide steps 3-6 against `~/Desktop/voyager/src`;
ask for the NF4 N=1 vs N>=2 calibration rows, the tapeout `OC_PORT_WIDTH`/`SUPPORT_MVM`/
`DIMENSION`, and the DRAM bandwidth the group designs for). Reading is free; simulating needs
Catapult.

**E2: promote the Sept 23 ingest knobs** (`sa_weight_rows_per_cycle`, `bank_width`) to config
fields on a copy of the snapshot and commit the probe as an artifact (the original patch was
lost in a session scratchpad). Grid: fill {1,2} x port {32,64,128 B} x DRAM {32,64} x {NF4,BF16} x
N {1,2,8,24,60}. ~120 compiles at 22-86 s each.

**E3: array-doubling discriminator** on the existing profiler: `--array 128,128` at N=1 and 8,
NF4 and BF16, at 64 and 32 GB/s, plus a 64x64 bandwidth sweep {16,32,64,128,256}. The count law
predicts the 128x128 N=8/N=1 ratio drops to ~1.0; a hidden 32 B port predicts ~2.0. Under 1 hour.

**E4: common-basis rank join**: rerun costs at the acceptance-table row counts (EAGLE-3 N in
{8,12,16,24,28,60}, chain k in {4,6,8,14,16}) on ONE basis and join to
`deliverables/{eagle,sd}_acceptance_20261013/data/*.csv` per category. If EAGLE-3 N=24 wins
everywhere, write the characterization; if two of {method, size, precision} flip, the DSE
back half is live.

**E5 (optional, ~$15-30)**: self-measured GPU small-N control on Modal (Llama-3.1-8B, FP16 vs
Marlin W4A16, N in {1..64}, ctx 1024, batch 1, CUDA events) to replace the borrowed panel.

Habits: `run_logs/` is gitignored and unbacked (copy it); the pinned snapshot has no `.git`, so
`git rev-parse` inside it reports the parent repo; use `MODAL_PROFILE=ryan10035869` and download
Modal results to a fresh directory; commit every compiler patch as a diff in the repo.

## 10. Clarifying questions (only the user can answer)

1. Can you get from Jeffrey the Sphinx-RTL calibration rows for an NF4 linear at N=1 (MVU) vs
   N>=2 (MU), and confirm the tapeout build's `OC_PORT_WIDTH`, `SUPPORT_MVM`, `DIMENSION`, and
   the DRAM bandwidth the group designs for? Is `~/Desktop/voyager` at 23e956f the tapeout source?
2. Do you have `CATAPULT_ROOT`, and would the mentor run Catapult/VCS for cycle-accurate sims
   and area of a modified PE or MVU?
3. "Extending GEMV to multiple reuse": a compiler change (N=2..16 rows dispatched to the
   existing MVU), a datapath change (the MVU multicasts one weight word to several activation
   vectors), or both?
4. "Rather do it in full precision": INT8/BF16 target weights on the MU for the verify rows while
   N=1 stays NF4 on the MVU? If yes, the MXINT8 tiler crash is the first thing to fix.
5. Mentor scope: is the Trainium-anchored Large point with B>1 required or a motivation device?
   Is NVFP4 required (it cannot run natively anywhere in the plan)? Will oracle acceptance with
   the 6/6 disclosure be accepted, or is a lossless quantized tree verifier a prerequisite?
6. Venue and deadline (ISLPED 2027 ~mid-March, MICRO 2027 ~April, HPCA 2028 ~late July 2027),
   hours per week through March, remaining Modal budget.
7. Which piece do you want to iterate on first: the three-layer table, the HLS reading plan
   with line numbers, or the E0 rerun plan?
