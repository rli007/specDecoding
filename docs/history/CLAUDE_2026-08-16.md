# CLAUDE.md — specDecoding

Context for future sessions. Written 2026-07-28 after a full read of the repo,
the working diff, `run_logs/`, and the Voyager compiler source. Updated
2026-07-29: re-verified the working diff and line references; added notes on
the timing instrumentation and `NOTES_FOR_MENTOR.md`. Updated 2026-08-13:
reconciled Sphinx hardware parameters against the presentation; see
`docs/sphinx_hardware_parameters.md`.

---

## 1. Who this is for and what the project is

The owner is a first-year undergrad researcher in a Stanford hardware group
(Raina lab) working on **Sphinx**, a 2 mm² TSMC 7nm edge LLM accelerator
(64×64 systolic Matrix Unit, 128-wide Matrix-Vector Unit, SpMM unit, Vector
Unit, 2 MB general scratchpad plus dedicated 24/54/64 KB matrix buffers,
2.5 MB total on-chip SRAM, 8.192 TOPS peak, 1 GHz+, tapeout Mar 2026). Sphinx's
three published contributions are mixed-precision codebook quantization
(NF4-in-INT6 + FP8 E5M3 microscaling scales), dynamic activation outlier
filtering via a sparse unit, and 2-bit KIVI KV cache with a fused
low-precision attention path. **Speculative decoding is listed as in-progress
future work.**

The user understands the research and the math but is still learning industry
vocabulary and toolchains. Explain terms; do not assume tribal knowledge.
Prefer building understanding from low-level mechanism upward.

**How to communicate (user preference, 2026-08-05):** Be concise — no walls
of text, no jargon dumps. Teach like a tutor: start from the simple version,
confirm understanding, then prompt forward to the next level rather than
front-loading everything. Always surface the *practical* layer: exact
terminal commands, crucial decisions and the why behind them, and operational
habits (cost control, backups, code/data provenance) — the user wants these
to grow as a software/hardware engineer.

**This repo is not a product.** It is a from-scratch, deliberately inspectable
implementation of speculative decoding methods, built so their tensor
operations can be mapped onto Sphinx and cost-modeled.

**Hardware source of truth:** use
`docs/sphinx_hardware_parameters.md`. It distinguishes presentation-stated
numbers from Voyager mappings and assumptions. In particular, 2.5 MB is total
on-chip SRAM, not Voyager's general `scratchpad_size`; DRAM bandwidth/latency,
DRAM capacity, and L2 bank geometry are not specified by the presentation.

### The one-paragraph thesis

Under the historical ~68 GB/s DRAM assumption, autoregressive decode is
**memory-bound**: one token requires streaming all ~3.4 GB of 4-bit weights
from DRAM (~50 ms) but only
13.5 GOP of arithmetic (~1.6 ms at 8.192 TOPS), so the Matrix Unit sits ~3%
utilized. Prefill, which shares one weight load across many tokens, hits ~97%
utilization (presentation slide 15). Speculative decoding makes decode look
like prefill: it converts the sequential token dependency into a batch of
tokens that share a single weight load. The chip has idle MACs and idle
bandwidth headroom in exactly the dimension speculative decoding supplies.

> **Current Medusa result:** after compiling all five heads, the modeled greedy
> speedup peaks at **1.87x for N=32**; see
> `docs/voyager_medusa_results_2026-08-12.md`. The historical N*≈30 roofline in
> §6 remains useful intuition, and the quantization/speculation tension remains
> important, but neither substitutes for the current component accounting.

---

## 2. Current state

Active work: **Medusa** with pretrained public heads.

- base model: `lmsys/vicuna-7b-v1.3`
- Medusa heads: `FasterDecoding/medusa-vicuna-7b-v1.3` (5 heads, 1 residual layer each)
- **Decision (2026-07-28): stay on Vicuna-7B**, not Llama-3.1-8B. Pretrained
  Medusa heads exist for Vicuna, so measured acceptance and modeled cycles
  refer to the same system. Note the mismatch with the Sphinx slides, which
  evaluate Llama-3.1-8B.
- Vicuna-7B is **Llama-1 architecture**: MHA, no GQA, hidden 4096, vocab 32000,
  32 layers, intermediate 11008.

### Verified correctness

The Medusa implementation was checked mechanism-by-mechanism against upstream
`FasterDecoding/Medusa` and is **faithful**. Verified: candidate pool
construction (base-LM argmax as free root + top-k per head), `tree_indices`
arithmetic `path[-1] + top_k*depth + 1`, the reversed prefix-dedup path
enumeration for `retrieve_indices`, the `[:, :-1]` / `[:, 1:]` posterior
alignment, `argmax(accept_lengths)` tiebreak, `accept_length + 1` append, KV
select-and-compact, and carrying `logits[best, accept_length]` forward as
next-step state. No mechanism bugs found.

Independent confirmation: greedy Medusa and the plain Vicuna greedy baseline
produce **character-identical** output ("Careful debugging helps software
projects in several ways. First, it allows developers to"). Greedy Medusa is
lossless, as designed. **Do not re-litigate algorithm correctness** — that part
is settled. Effort belongs on metrics, tree sizing, and the Voyager mapping.

### Timing instrumentation (commit de66c17, 2026-07-29): no algorithm changes

The +460/−132 change to `medusa_speculative_decoder.py` and
`run_medusa_mtbench.py` is **pure instrumentation**. It adds a
`--verbose-timing` flag: every stage of a step (prefill forward, tree target
forward, Medusa heads, logit reorder, posterior eval, cache copy, trace
packaging, append/state update) is wrapped in a device-synchronized
`_timed_section`; per-step results land in `MedusaStepTrace.timings` and the
MT-Bench runner emits `timing_totals` per turn. Per gotcha §5.3, these numbers
are for *relative* stage breakdown only — never quote local absolute times.

---

## 3. Repo map

```
decoders/
  first_principles_speculative_decoder.py  shared utils: device/dtype, timing contexts,
                                           top-k logit summaries, EOS/stop logic.
                                           Everything imports from here.
  medusa_speculative_decoder.py            ← LIVE WORK. 1592 lines. See §4.
  stripped_down_llama_assisted_decoder.py  draft-model spec decoding, matched step-for-step
                                           against HF generate(assistant_model=...)
  ngram_speculative_decoder.py             prompt-lookup drafting, no second model
  eagle_speculative_decoder.py             EAGLE shell; needs trained drafter weights

tools/
  run_local_medusa.py                      one prompt, full human-readable trace
  run_medusa_mtbench.py                    MT-Bench loop -> answers.jsonl + traces.jsonl
  run_vicuna_mtbench_baseline.py           plain greedy, same harness (apples-to-apples)
  judge_openrouter_mtbench.py              GPT-4o judge via OpenRouter
  compare_hf_vs_stripped_assisted_steps.py HF-vs-ours differential test
  smoke_algorithm_decoders.py              tiny no-download sanity check

scripts/medusa_gpu_suite/                  CUDA wrappers: medusa -> baseline -> judge
NOTES_FOR_MENTOR.md                        1-page status: N* finding, quant/spec tension, Voyager
                                           plan, 4 open hardware questions
run_logs/                                  GITIGNORED — exists only on this machine, no backup.
                                           Current apples-to-apples set (Jul 23): greedy_rerun,
                                           tree_rerun, baseline_rerun answers + traces
  latest_three_run_analysis.txt            useful prose analysis of the Jul 23 runs
  archive/                                 superseded runs (May 12 differential-test logs,
                                           mini-file smoke run, non-lossless typical run,
                                           first baseline, one-off longer-sentence trace)
examples/mini_mtbench_questions.jsonl      1-question smoke file, NOT real MT-Bench
archive/                                   superseded experiments; also holds the May-era HF
                                           source excerpts (archive/reference/, moved from
                                           top-level reference/ 2026-07-29) and the draft-model
                                           interactive REPL (archive/tools/)
```

### Non-negotiable design rule

**No decoder calls HF `generate()`.** Decoders call the model only for raw
forwards; every intermediate is a named dataclass (`MedusaBuffers`,
`MedusaCandidates`, `MedusaVerification`, `MedusaStepTrace`). This costs lines
of code and is correct for this project: mapping to silicon requires knowing
exactly which tensor ops occur, at what shapes, in what order. Preserve this
when editing.

---

## 4. How Medusa works, mapped to this code

Medusa adds K=5 trained heads on the target's final hidden state. Head *i*
predicts token *t+i+2*. Each head is `[residual block × L, Linear(hidden→vocab)]`
(`MedusaHeadStack`, medusa_speculative_decoder.py:191-227); the residual
`Linear` is zero-init so an untrained head degrades to a copy of `lm_head`.

Per-step loop (`generate()`, medusa_speculative_decoder.py:1183-1500):

1. **Build the candidate tree.** Root = `argmax(lm_head(hidden))` — the base
   model's own next token, **already known correct, so it is free**. Children =
   top-10 tokens from each Medusa head. Pool = 1 + 5×10 = 51 tokens; 64 tree
   nodes select from it. (`generate_medusa_candidates`, :863-914)
   Therefore **`tokens_per_step = accept_length + 1`** and Medusa never does
   worse than plain decoding.

2. **One target forward over all 64 tree nodes** with a hand-built 4D
   additive attention mask: each node sees the prefix and only its own
   ancestors (`_additive_tree_attention_mask`, :761-781; boolean pattern
   built at :503-512). Position IDs encode **tree depth**, not flat index
   (:1063), so siblings share a position — correct, they are alternatives for
   the same slot. **This is the GEMV→GEMM conversion that motivates the whole
   project.**

3. **Medusa heads over the 64 output hidden states** (:1091).

4. **Reorder** flat tree logits into per-path rows via `retrieve_indices`
   (:792-811). Paths are enumerated leaf-to-root, longest-first, so
   `selected_path_index` in traces is NOT a quality rank — matches upstream.

5. **Posterior acceptance** (`evaluate_posterior`, :917-968). Greedy branch is
   `cumprod(candidate == argmax(logits)).sum()`, i.e. length of the leading
   run of matches. Exactly lossless.

6. **Append** `accept_length + 1` tokens.

7. **KV cache surgery** (`_copy_selected_tree_cache`, :971-1013). The forward
   wrote KV for all 64 nodes; copy the accepted path's entries into contiguous
   slots and truncate. Returns `False` on unfamiliar cache layouts so the
   caller falls back to full re-prefill rather than corrupting state
   (:1442-1458). Traces show `cache_updated=true` throughout.
   For hardware: this is a **gather/scatter DMA**, not a matmul — maps to
   neither Matrix Unit, MVU, nor SpMM unit. Three implications:
   - **Cheap.** fp16 KV is ~512 KB/token for Vicuna-7B
     (2 × 32 layers × 32 heads × 128 dim × 2 B); ~3 accepted tokens ≈ 1.5 MB
     read + 1.5 MB written ≈ 45 µs at 68 GB/s, i.e. <0.1% of a 50 ms step. At
     2.25-bit KV it is ~72 KB/token → ~6 µs. Not worth optimizing; worth
     *scheduling* correctly.
   - **The index list is data-dependent** (`retrieve_indices[best_path]`, known
     only after posterior evaluation), so it cannot be baked into a static
     instruction schedule. Needs either a Rocket-issued DMA with runtime
     addresses or an indexed/scatter-gather DMA descriptor. **Open question for
     the mentor: does Sphinx's DMA engine support runtime-indexed gather on the
     token axis?** If not, the static fallback is to copy the whole 64-node
     block and let the next step's mask hide dead slots — ~20× the traffic
     (still only ~1 ms) but fully static.
   - **KIVI interaction (contribution 3).** V is quantized per-token, so its
     per-token scales must be gathered by the same index list. K is quantized
     per-channel in groups, which is why KIVI keeps a small fp16 residual
     buffer of the newest tokens — a channel group cannot be finalized until
     it is full. **Medusa appends 1–5 tokens per step instead of exactly 1, so
     that residual-buffer fill/flush bookkeeping changes.** Real integration
     issue between contribution 3 and speculative decoding; flag it early.

8. **Carry forward** logits + Medusa logits at the last accepted position, so
   no re-prefill is needed.

### The choice presets

`VICUNA_7B_STAGE2_CHOICES` (:148-160) is the official 63-path set from the
Medusa paper. Paths are rank tuples: `(0,)` = head 0's top choice,
`(1,3)` = head 0's 2nd then head 1's 4th. 63 paths + root = 64 nodes.
`_validate_tree_choices` (:465-480) enforces **prefix-closure** — if `(0,1,2)`
is present so must be `(0,1)` and `(0,)` — which is what makes the set a tree
so ancestors physically exist to be attended to. The set is dense where the
model is confident (`(0,0,0,0)` exists) and shallow-wide where it isn't
(`(9,)` exists, `(9,0)` does not).

`--attn-implementation eager` is required: eager attention uses a passed 4D
mask verbatim; fused/flash kernels may assume causality and silently ignore or
reshape a custom tree mask.

---

## 5. Known gotchas — read before interpreting any run

1. **`accepted_count` is misnamed: it means "tokens appended," including the
   free root token** (:1121-1122). So `accepted_tokens_per_step ==
   appended_tokens_per_step` always. The paper's accept length τ =
   `appended - 1`. Translation for existing logs:
   greedy 1.778 appended → τ=0.778; greedy 2.000 → τ=1.000;
   typical 2.667 → τ=1.667.
   **Fixed 2026-07-31 (runner-side):** `run_medusa_mtbench.py` now emits
   per-step `accept_length` + `tokens_per_step` in traces,
   `accept_length_per_step` (= τ) in per-turn stats, and prints
   `accept_length/step` in the done line. The `MedusaStepTrace.accepted_count`
   dataclass field itself is still the misnamed appended count — old trace
   files keep the old semantics.

2. **`--acceptance typical` is a no-op unless `--temperature > 0`** — with
   `temperature <= 0` it falls through to the greedy branch (:936), and
   `--temperature` defaults to `0.0`. Once temperature is nonzero the run is
   **no longer lossless** and no longer comparable to the greedy baseline.
   This is why `latest_three_run_analysis.txt` could not reconcile the typical
   run's divergent output with its recorded settings.
   **For hardware speedup claims, use greedy only.** It is lossless, so
   speedup is apples-to-apples.

3. **Local (MPS) timings are meaningless.** ~50 s/token for 7B fp16 is ~1000×
   off — macOS is swapping a 13.5 GB weight tensor. Every timing number in
   `run_logs/` is dominated by page faults, which is why two "identical" runs
   differed by 1.44×. **Acceptance statistics ARE trustworthy** (deterministic
   and device-independent in greedy mode); timing statistics are not. Get
   acceptance locally, get cycles from Voyager. Do not quote local tok/s.

4. `examples/mini_mtbench_questions.jsonl` is a 1-question smoke file. Real
   MT-Bench = FastChat's `question.jsonl` (80 two-turn questions).

5. 16-token generations are too short for reliable τ: the first step of every
   generation is almost always τ=0 and dominates the average. Use ≥128 tokens
   and multiple questions.

---

## 6. Historical roofline sketch (superseded by current Voyager results)

> **2026-08-12 correction:** this section's ~0.9x Medusa conclusion and 0.18 ms
> P=1 head estimate are obsolete. They omitted the compiler's GEMV mapping and
> were later combined with a target-only sweep that omitted the Medusa heads.
> Current compiler-backed head and combined results are in
> `docs/voyager_medusa_results_2026-08-12.md`: the present best estimate is
> **1.87x at N=32** (current P=N implementation), not the old target-only ~2.1x.
> Keep the equations below as intuition, not as the paper result.

Cost model: Vicuna-7B, 6.74B params at ~0.5 bytes/param (Sphinx mixed
precision), ~68 GB/s DRAM, 8.192 TOPS.

| | plain decode (1 tok) | Medusa tree (64 nodes) |
|---|---|---|
| DRAM, weights (read once either way) | 3.4 GB → ~50 ms | 3.4 GB → ~50 ms |
| DRAM, Medusa heads (~739M params ≈ 370 MB) | — | +~5.4 ms |
| Arithmetic | 13.5 GOP → ~1.6 ms | 864 GOP → ~105 ms |
| **Bound by** | **memory, ~50 ms** | **compute, ~105 ms** |

A 64-node tree step costs ~2.1× a decode step and returns ~1.9 tokens
(measured greedy) → **~0.9×, i.e. a slowdown.**

### The free-tree ridge point N\*  ← KEY RESULT, KEEP

A verification step over N tree nodes has two costs, and (with slide-13 double
buffering overlapping them) the step takes the **max**:

    T_memory  = M / BW              M = fixed bytes streamed per step
                                    (weights P·b, plus the KV cache, plus the
                                     Medusa heads) — INDEPENDENT of N, because
                                     each is loaded once and reused by all N
                                     tree nodes
    T_compute = N · 2P / TOPS       LINEAR in N

Tokens are free while T_compute ≤ T_memory. Solving, and taking M ≈ P·b
(weights-dominated, short context):

    N* = M · TOPS / (2P · BW)  ≈  (b · TOPS) / (2 · BW)

Note **P cancels** — the free tree size does not depend on model size.

For Sphinx (TOPS = 8192 GOPS, BW ≈ 68 GB/s):

| weight precision | b (bytes/param) | N\* (free tree nodes) |
|---|---|---|
| fp16 | 2.0 | ~120 |
| int8 | 1.0 | ~60 |
| **nf4_6 (Sphinx)** | **~0.5** | **~30** |

**Below ~30 nodes, tree verification costs the same wall-clock as plain decode —
the extra tokens are free, paid for with otherwise-idle MACs. Above 30 you
start paying. At 64 you pay ~2×, which at the measured ~1.9 tokens/step is a
net slowdown.**

**Sensitivity:** N\* scales **linearly in bandwidth** and **linearly in
bytes/param**. The 68 GB/s figure is an assumed mobile-LPDDR5 number —
substitute the group's real target before quoting N\* to anyone. It is
inversely proportional, so 34 GB/s → N\* ≈ 60; 136 GB/s → N\* ≈ 15.

### Consequence 1: tree size is a hardware parameter, and 63 is an A100 number

Medusa's 63-path tree was tuned on an A100, whose ridge point sits at ~120–400
tokens. Porting it unchanged to a 2 mm² edge accelerator is a category error.
**The mapping from accelerator parameters to optimal tree size is unpublished**
— a real contribution available here.

### Consequence 2: quantization and speculation compete for the SAME slack

Both optimizations consume one resource: **the gap between the memory roofline
and the compute roofline.** Quantization spends it to make the baseline step
faster (cuts `T_memory`, leaves `T_compute` alone). Speculative decoding spends
it to make each step do more work (raises `T_compute` toward `T_memory`).
Whatever one takes, the other cannot have.

So **the two speedups do not multiply.** Illustrative, same chip:

| | baseline step | free tree | ~tokens/step | spec speedup | total vs fp16 |
|---|---|---|---|---|---|
| fp16 | ~200 ms | ~120 nodes | ~3.5 | ~3.5× | ~3.5× |
| nf4_6 | ~50 ms | ~30 nodes | ~2.5 | ~2.5× | ~10× |

Quantization still wins massively in absolute terms — **quantize.** The point
is that a claim like "4× from quantization × 3× from Medusa = 12×" is wrong;
the speculative factor **shrinks as quantization improves**.

**Sphinx's contribution 3 pushes the same way.** The KV cache is also loaded
once and reused by all N tree nodes (QKᵀ reads K once, uses it N times), so KV
bytes sit in `M` alongside weights. Going 16-bit → 2.25-bit KV (slide 38)
shrinks `M` further and lowers N\* again. Contributions 1 and 3 both eat
speculative headroom.

**Why this is paper-shaped:** every speculative-decoding paper reports speedup
on fp16 GPUs; every quantization paper reports memory/latency reduction without
speculation. Nobody has published the interaction curve — *speculative speedup
as a function of weight precision on a fixed accelerator.* Voyager can sweep
`b` (fp16 / int8 / nf4_6) and N independently and read out cycles. That is a
clean 2-D sweep and a novel result.

### Consequence 3: on THIS chip, Medusa should beat draft-model speculation

The same roofline argues for Medusa over a Llama-3.2-1B draft model, and the
reason is specific to memory-bound hardware. A draft model must run *k*
**sequential** decode steps, and each one is itself memory-bound — 1B params at
4-bit ≈ 0.6 GB ≈ 9 ms, and no amount of chip parallelism helps because step
*i+1* needs step *i*.

    draft-model, k=4:  4 × 9 ms (drafting) + ~50 ms (verify 5 tokens)
                       ≈ 86 ms for ~3 tokens  →  ~29 ms/token  →  ~1.7×
    Medusa, N≈30:      0 ms drafting + ~55 ms (tree step)
                       ≈ 55 ms for ~2.5 tokens  →  ~22 ms/token  →  ~2.3×

Medusa's drafting is a *parallel* matmul folded into a step that was already
memory-bound, so it is nearly free; the draft model's is sequential and
memory-bound, so it is nearly as expensive as what it is trying to accelerate.
Medusa also avoids a second resident weight set (0.6 GB) and a second KV cache.

**This is the argument for why Medusa is the right method for Sphinx**, and it is
a hardware argument, not one you will find in the Medusa paper.

These are sketches under stated assumptions, not results. Voyager's scheduled
cycle counts will differ (tiling, buffer pressure, attention GEMMs folded into
the parameter count). The *shape* of the curve — optimum well below 64 —
follows from the roofline and should survive.

### Two available optimizations, both hardware-motivated

**(a) Run the Medusa heads on 1 position, not 64.**
`medusa_speculative_decoder.py:1091` evaluates the heads over all 64 tree
hidden states (faithfully copying upstream), but only **one** position's Medusa
logits are ever used — sliced out at :1163. Reordering to
`forward → lm_head(64) → posterior → medusa_heads(1 position)` is exactly
equivalent.

Per head per position: `4096×4096` residual + `4096×32000` output
= 147.9M MAC. Across five heads that is **739.2M MAC per position**.

The resource mapping changes with P:

- P=1: 739.2M MAC / 64 vector lanes = **11.551 ms ideal**;
  Voyager schedules **11.686 ms**.
- P=64: 64 × 739.2M MAC / 4096 matrix MAC/cycle = **11.551 ms ideal**;
  Voyager schedules **12.798 ms**.

Thus reordering P=64 to P=1 saves **1.113 ms**, not 11.3 ms. It removes 64x
logical work, but both endpoints have almost the same hardware time because
P=64 fills the matrix array and P=1 does not. All five heads' 381.2 MB of NF4
weights are still streamed once per step.

**(b) Quantize the Medusa heads much harder than the backbone.** ← strong idea

The verification path (`lm_head` + backbone) must be numerically exact, or
greedy Medusa stops being lossless w.r.t. the deployed model. **The speculation
path (Medusa heads) has no such requirement: a bad guess costs acceptance rate,
never correctness.** So the heads can run at 2–3 bit with zero correctness risk
and only a mild τ penalty.

Head weights ≈ 739M params. At nf4_6 (~0.5 B/param) that is ~370 MB — **~11% of
the per-step DRAM budget.** At 2-bit it is ~92 MB, cutting the Medusa memory
overhead to ~2.7% and raising N\* further.

This is precision-by-*role* rather than precision-by-*layer*, which is a
natural extension of the slide-11 sensitivity analysis and looks like a real
contribution. Cheap to test: quantize `MedusaHeadStack` weights in PyTorch,
measure τ on MT-Bench, and confirm output is byte-identical in greedy mode
(it must be).

---

## 7. Voyager compiler export — the next milestone

Repo: https://github.com/jeffreyyu0602/voyager-compiler
Paper: arXiv 2509.15205, "Voyager: An End-to-End Framework for Design-Space
Exploration and Generation of DNN Accelerators". Sphinx is Voyager-generated.
Reference: `test/test_codegen.py`.

**A local clone exists at `~/Desktop/voyager/voyager-compiler`** — checked
2026-07-29: it is behind GitHub main and the CLI has drifted (local:
`--mixed_precision`, `--hardware_unrolling`, `--remove_duplicate`; main:
`--enable_mixed_precision`, `pe_array_size` via a config module,
`--compile_single_layer`, `--attn_implementation`). `git pull` and re-check
`python test/test_codegen.py --help` before trusting any flag list here,
including the step-0 command below. `--remove_duplicate` /
`--compile_single_layer` compiles a SINGLE decoder layer — use it for fast
iteration and scale results by 32 layers.

Pipeline: PyTorch model → PT2E static graph → quantization (`prepare_pt2e` →
calibrate → `convert_pt2e`) → `transform()` (fusion, layout, tiling,
scheduling) → `compile()` (instruction generation) → optional `--report`
(cycle + DRAM-traffic estimate as `.xlsx` + `.perfetto.json`).

### What "hf.export" means and what it constrains

`torch.export` traces a model into a static graph of primitive `aten` ops with
**all Python removed**. HF's `TorchExportableModuleWithStaticCache` (vendored
into `voyager_compiler/llm_utils.py`) makes the KV cache a fixed-size buffer
so shapes are static. Consequences:

1. **No data-dependent control flow.** Medusa's accept/reject branches on
   tensor *values*. **The decode loop cannot be exported.** This is what
   "static graph" means, not a bug to engineer around.
2. **Static shapes.** Hence `StaticCache` with fixed `max_cache_len` and an
   explicit `[1,1,S,max_cache_len]` mask.
3. **You export a *shape of work*, not a program.** `llm_prefill` and
   `llm_decode` in `test_codegen.py:369-499` are the same code path differing
   only in sequence length and mask. The generation loop stays in Python.

This decomposition is correct and maps onto the speedup equation:

    speedup = (tokens per step)  /  (tree-step cycles / decode-step cycles)
              ^ from MT-Bench traces      ^ from Voyager --report

Voyager owns the denominator; existing traces own the numerator. Nothing else
is needed.

### Why this is tractable

    # test_codegen.py llm_decode
    example_args = (inputs_embeds,       # [1, 1, 4096]
                    causal_mask,         # [1, 1, 1, max_cache_len]
                    position_embeddings, cache_position)

    # what Medusa needs
    example_args = (inputs_embeds,       # [1, N, 4096]   N = tree size
                    tree_mask,           # [1, 1, N, max_cache_len]
                    position_embeddings, cache_position)

Structurally identical: different values, different N, same graph topology.
The mask is already a graph input upstream (they even quantize it to int1 at
`test_codegen.py:531-538`), so a non-causal mask needs **no compiler changes**.
`_additive_tree_attention_mask` already produces the mask and
`buffers.position_ids` already produces the depths.

### Sphinx-matching flags

- `--pe_array_size 64,64` — the systolic array
- `--vector_unit_width 128` — likely mapping for the slide-39 MVU; do not leave
  this unset because Voyager then falls back to 64 lanes
- `--frequency 1.0` — conservative model of the stated 1 GHz+
- `--scratchpad_size 2097152` — the slide-7 2 MB general scratchpad; slide
  42's 2.5 MB is total on-chip SRAM, not this field. Voyager
  `>=0776c20` divides it into slots when double buffering is enabled
- `--input_buffer_size 512`, `--weight_buffer_size 1152`,
  `--accum_buffer_size 512` — provisional conversions of the deck's
  24/54/64 KB local buffers; assumptions and derivation are in the hardware doc
- `--double_buffered_accum_buffer` — slide-7 accumulation-buffer ping-pong
- `--double_buffered_l2` — slide 13's ping-pong
- `--dram_bandwidth`, `--dram_access_latency`, `--dram_size`, `--num_banks`,
  `--bank_width` — model assumptions; the presentation gives none of these
- `--enable_mixed_precision` — activates `get_llama_qconfig`
  (`test_codegen.py:117-143`), which **is** the Sphinx scheme: `nf4_6` weights,
  `int6` activations, `bs=64` microscaling blocks, `scale=fp8_e5m3`
- `--outlier_pct` — contribution 2 (outlier filtering / SpMM)
- `--report --report_basename <name>` — the cycle/DRAM estimate

### SHORTCUT: milestone 1 needs no Medusa-specific export code

Voyager does **not** exploit attention-mask sparsity — the mask is a dense
`[1,1,N,max_cache_len]` tensor added to the QKᵀ scores (they even quantize it to
int1 at `test_codegen.py:531-538`), so attention is computed densely either way.
A tree mask and a causal mask of the same shape therefore produce **the same op
set, the same FLOPs, the same DRAM traffic, and the same cycle count.** Only the
values differ.

**Consequence: the cost of an N-node tree-verify step ≈ the cost of an N-token
causal decode-with-cache step.** So the entire N-sweep in §7 can be obtained by
running the stock `llm_decode` path at sequence lengths 1, 4, 8, 16, 32, 64 —
zero new export code. The tree mask and depth-based position IDs only matter for
*functional* equivalence (`--debug` output checks), not for cost modeling.

Do the sweep first, get the curve, then write the real Medusa export branch for
correctness. Verify the sparsity assumption once by diffing reported cycles for
a causal vs tree mask at the same N; if they differ, the assumption is wrong and
the real branch becomes load-bearing.

### Sweep scripts (written 2026-07-29, in this repo)

- `tools/voyager_common.py` — historical modeling defaults (64×64 PE, 1 GHz,
  assumed DRAM bandwidth, and double-buffered L2), the fusion pipeline +
  `get_llama_qconfig` copied from upstream `test_codegen.py` (main), CSV/report
  helpers. `set_qconfig` is imported from the clone's
  `examples/language_modeling` via `--voyager_root`.
- `tools/voyager_milestone1_decode_sweep.py` — N-token decode-step cost sweep
  (defaults: N ∈ {1,2,4,8,16,24,32,40,48,64}, Vicuna-7B, SINGLE decoder layer
  + lm_head for 24 GB-RAM friendliness; `--full_model` for true totals).
  Mirrors upstream `llm_decode` exactly, then calls
  `voyager_compiler.codegen.reporting.report()` → cycles + DRAM bytes per N →
  `decode_sweep.csv`.
- `tools/voyager_milestone3_medusa_heads.py` — MedusaHeadStack exported alone
  at P ∈ {1,4,8,16,32,64} positions; prices §6(a) directly, and `--head_weight_spec`
  makes the §6(b) 2-bit-heads experiment a one-flag change. Verified
  end-to-end 2026-07-29 with tiny random geometry (export→…→report all work).
- Environment notes: `voyager_compiler` is pip-installed editable from the
  clone (commit 946a222); graphviz `dot` binary installed via brew (compile()
  renders an SVG and hard-fails without it); torch 2.11 moved
  `_annotate_output_qspec` to `torchao.quantization.pt2e.quantizer.utils`.
- **Milestone 1 verified end-to-end 2026-07-29** (real Vicuna, single layer +
  lm_head, N=1): 5,887,604 cycles = 5.888 ms at 1 GHz, 193.6 MB weight
  traffic (consistent with ~333M params at ~0.5 B/param + scales). Two
  non-obvious requirements discovered: (1) `ShapeProp(gm).propagate(...)`
  must run after `convert_pt2e` — it stamps `node.value`, which
  `extract_input_preprocessor` needs; (2) constants folded by `convert_pt2e`
  (e.g. the `index_copy_` KV-write index) carry no memory-space meta and crash
  the new reporting stage — `stamp_unplaced_constants_as_dram()` in
  `voyager_common.py` works around it. **Report the reporting crash to the
  mentor/Jeffrey — likely an untested path on llm_decode.**
- Open question from the smoke run: `dram_kv_bytes` reports 0 — KV-cache
  traffic is either being mis-categorized (folded into activation/weight
  bytes) or not charged. Check before trusting the KV column, especially for
  the KIVI interaction sweep.
- **Full sweep result (2026-07-30, single layer + lm_head, nf4_6,
  `voyager_out/milestone1/decode_sweep.csv`): NO knee in [1,64].** Cycles rise
  linearly at only ~11.5k cycles/token (≈0.2% of baseline per token):
  N=1 → 5.888 ms, N=64 → 6.671 ms = **1.133×**. Weight traffic constant
  (193.6→194.6 MB) as the roofline predicts; the marginal cost matches the
  marginal activation DMA traffic (~0.54 MB/token ÷ 68 GB/s), i.e. the step
  stays memory-bound across the whole range and the added compute hides under
  the weight stream. **This contradicts the §6 sketch's N*≈30 / "64 nodes =
  2.1× = net slowdown" conclusion** — per the compiler, the 63-node tree
  costs 1.13× and yields ~1.9/1.13 ≈ 1.7× speedup even at current weak τ.
  **Probe at N=96/128 (`voyager_out/m1_probe/`) found the knee: N* ≈ 65.**
  N=96 → 9.486 ms (1.61×), N=128 → 12.462 ms (2.12×). The marginal slope
  jumps from ~11.5k cycles/token (below 64: DMA-only, memory-bound) to
  ~90k cycles/token (above: ≈ the 81.3k ideal-compute cycles/token for this
  graph + DMA) — i.e. the cost model and the roofline reconcile exactly, the
  regimes are real, and the two-line fit intersects at **N ≈ 65**. The knee
  sits at ~2× the §6 sketch because the baseline carries ~3 ms of
  N-independent overhead above its 2.9 ms memory floor, which widens the free
  region proportionally (N* ≈ baseline/compute-per-token). In the
  overhead-free limit N* → 2.9 ms/81.3 µs ≈ 36, recovering the sketch's ~30.
  So: **N* is schedule-dependent — between ~36 (ideal overlap) and ~65 (the
  schedule Voyager currently emits); Medusa's stock 63-node tree lands
  almost exactly at the current knee.** Still pending before quoting:
  (a) attribute the ~3 ms overhead via the perfetto trace; (b) confirm
  proportions on `--full_model`.

### Plan

0. **Reproduce the reference unmodified** (~1 day, de-risks everything):
   ```bash
   git clone https://github.com/jeffreyyu0602/voyager-compiler && cd voyager-compiler
   pip install -e . && source setup_shell.sh
   python test/test_codegen.py llm_decode --context_length 512 \
     --pe_array_size 64,64 --frequency 1.0 --enable_mixed_precision \
     --report --report_basename decode_baseline
   ```
   Success = `print_tabular()` output plus `decode_baseline.xlsx` /
   `.perfetto.json`. View the trace at ui.perfetto.dev.
1. Same, with `--model_name_or_path lmsys/vicuna-7b-v1.3`. Record decode
   cycles. **Risk:** Vicuna is Llama-1 (MHA, no GQA); `swap_llama_attention`
   or the RMSNorm→LayerNorm replacement may need mentor help.
2. Add an `llm_medusa_verify` branch: copy `llm_decode`, swap in the tree
   candidates, tree mask, and depth-based position IDs.
3. Export `MedusaHeadStack` separately on `[1, 1, 4096]`. Keeping it separate
   lets you cost 64-position vs 1-position head evaluation (§6).
4. Sweep N ∈ {1, 4, 8, 16, 32, 64}; plot cycles/step vs N; confirm the knee
   near ~30.
5. Get acceptance per tree size from `scripts/medusa_gpu_suite/` (local is
   fine — acceptance is device-independent in greedy mode), then multiply.
   **Deliverable: predicted speedup vs tree size, with the optimum marked.**

---

## 8. Ordered next steps

1. ~~Split `accept_length` from `tokens_per_step` in traces~~ **DONE
   2026-07-31** (runner-side; see gotcha §5.1).
2. Voyager step 0 — reproduce `llm_decode` unmodified. **DONE** (see §7).
3. Stop quoting local absolute timings. `--verbose-timing` is for *relative*
   stage breakdown only.
4. ~~Parameterize tree size~~ **DONE 2026-07-31**: `--tree-size N` (total
   nodes incl. free root) on `run_local_medusa.py` / `run_medusa_mtbench.py`,
   `TREE_SIZE=N` on the GPU-suite wrapper. It truncates the **raw stored
   choice order** (the authors' greedy expected-value selection order), which
   is prefix-closed at every cut — verified for N ∈ {2,4,8,16,32,64}.
   NEVER truncate the `(len, values)`-sorted order `_validate_tree_choices`
   produces: that takes all ten depth-1 siblings first (max accept length 1).
   Best-but-more-work upgrade remains: re-run the authors' greedy node
   selection at each budget from per-head hit-rate calibration.
5. Single-position Medusa-head optimization (§6).
6. Longer MT-Bench runs for reliable τ: **mentor-ready 2026-07-31.**
   `scripts/medusa_gpu_suite/04_run_full_mtbench.sh` = real 80-question
   MT-Bench (auto-downloaded by `00_download_mtbench_questions.sh` to
   `data/mt_bench/question.jsonl`), 512 tokens/turn, Medusa at
   TREE_SIZES {64,32,16,8,4} + greedy baseline, timing/step-text prints off,
   results in `run_logs/gpu_suite_full/`. Needs a ≥24 GB CUDA GPU and
   HF login; no API keys. Judging (03) stays optional/local.

---

## 9. Environment

- Local: macOS / MPS. As of 2026-08-06: `transformers` 5.13.0, `torch` 2.12.1,
  python 3.13.9 (`requirements.txt` floors are much lower). NOTE: the Modal
  image pins `transformers==5.6.2` / `torch==2.11.*` — local and cloud envs
  have diverged; acceptance numbers are env-independent but keep it in mind
  for cache-layout code. The `DynamicCache.layers[i].keys`
  layout that `_copy_selected_tree_cache` relies on is a **recent-transformers**
  detail — if it breaks after an upgrade, that function's `return False`
  guards degrade to re-prefill rather than corrupting state.
- Vicuna/Llama weights are gated: `huggingface-cli login` first.
- Judge needs `OPENROUTER_API_KEY`.
- Everything is committed as of `de66c17` (2026-07-29). **Exception:
  `run_logs/` is gitignored** — the acceptance traces are the measured
  numerator of the speedup equation and have no backup; consider un-ignoring
  them or copying them somewhere durable.
- Batch size 1 throughout. Target and assistant assumed to share a tokenizer.

---

## 10. 2026-08-05 update: run-count pipeline, Modal GPU infra, voyager refresh

### Repo changes (committed by Ryan through `cc869a9`, 2026-08-05)

- **Voyager clone updated** `946a222` → `900be4f` (= origin/main, now a `src/`
  layout; a local `main` branch tracks origin so plain `git pull` works).
  Import fixes applied here (`voyager_compiler.hardware` →
  `hardware_config` in `tools/voyager_common.py` + both milestone scripts).
  **Realignment DONE 2026-08-05 late:** `transform()` now takes one
  `AcceleratorConfig` + `layout_policy` (see `sphinx_transform_args()` in
  `voyager_common.py`, mirroring upstream `get_transform_args`); both
  milestone scripts updated and re-verified. `stamp_unplaced_constants_as_dram`
  is STILL required (232 constants at N=1) and `dram_kv_bytes` still reads 0 —
  both remain open mentor questions.
  **Refreshed sweep (64 GB/s, new cost model, single layer + lm_head,
  `voyager_out/milestone1_64gbs/decode_sweep.csv`):** N=1 5.80 ms; flat
  ~13.8k cycles/token through N=64 (1.15×); compute-bound ~90k cycles/token
  above (N=96 1.64×, N=128 2.15×); two-line fit knee **N\* ≈ 66** (July: 65 —
  conclusion unchanged, now on current model).
  **NEW BLOCKER — multi-layer export bug:** exporting ANY wrapper with ≥2
  decoder layers via `export_model` fails in torch.export fake-tensor tracing
  (`aten.mul` broadcast error in apply_rotary_pos_emb, q arrives [1,1,128,6]
  instead of [1,6,1,128]); 1 layer exports fine. Bisected: not the mask, not
  the checkpoint, not head geometry — layer count. Means `--full_model` was
  never actually usable (July verified single-layer only) and the llama-160m
  draft-model compile is blocked. Minimal repro: load any Llama, prefill a
  StaticCache, export a 2-layer wrapper. **Full report + runnable repro:
  `VOYAGER_BUG_REPORT.md` + `tools/repro_voyager_multilayer_export_bug.py`**
  (verified 2026-08-06: plain torch.export fails identically → torch/HF-side
  root cause, but it breaks the llm_decode wrapper pattern). Until fixed,
  draft-step cost uses roofline bounds (~1.5–4 ms for 160M at nf4_6 +
  scales ≈ 94 MB @ 64 GB/s).
- **Bandwidth assumption is now 64 GB/s** (`SPHINX_DRAM_BANDWIDTH_GBS` in
  `tools/voyager_common.py`; was 68 — all §6/§7 prose figures above used 68).
- **Voyager refreshed 2026-08-12:** checkout updated from `900be4fc` to
  `2fc1428b`; the upstream `cache_size`→`scratchpad_size` API/semantics change
  broke both local sweeps until `tools/voyager_common.py` was updated. Current
  target and head reports use `2fc1428b`, 2.5 MiB total L2, and 64 GB/s.
  **Presentation review 2026-08-13:** preserve these as historical results,
  but do not call that hardware configuration presentation-faithful. The deck
  specifies a 2 MB general scratchpad and a 128-wide MVU; these runs used the
  earlier 2.5 MiB scratchpad interpretation and Voyager's 64-lane fallback.
  Rerun before quoting corrected Sphinx latency; see
  `docs/sphinx_hardware_parameters.md`.
- **Medusa heads compiled and included 2026-08-12:** NF4 head latency is
  P=1 11.686 ms, P=4 12.055, P=8 12.098, P=16 12.198, P=32 12.399,
  P=64 12.798. Combining these with the traced 32-layer target extrapolation
  and measured greedy acceptance gives current-implementation speedups
  {N4:1.538x, N8:1.670x, N16:1.771x, N32:**1.872x**, N64:1.824x}.
  Selected-position P=1 evaluation peaks at 1.881x. Full provenance, formulas,
  caveats, and the surprising negative affine-uint2 result are in
  `docs/voyager_medusa_results_2026-08-12.md`; reproducible combination is
  `tools/summarize_voyager_medusa.py`.
- **New run-count pipeline** (per-component invocation logging for the
  run-counts × per-run-latency cost model). One CSV schema for all methods:
  `*.components.csv` = one row per model forward, in order
  (`component, input_positions, cache_len_before`); `*.steps.csv` = one row
  per decode step with the component sequence + acceptance.
  - `tools/run_assisted_mtbench.py` — draft-model MT-Bench runner
    (Vicuna-7B + `JackFram/llama-160m`, k=5 `--assistant-schedule constant`,
    greedy). Mirrors ISSCC 2026 paper 31.1's setup (LLaMA2-7B + 160M draft on
    MT-Bench). Its `target_cache_rebuild` and full-sequence `draft_prefill`
    rows are implementation artifacts (HF crops caches instead) — EXCLUDE
    from hardware costing.
  - `tools/export_component_log.py` — converts Medusa/baseline traces.jsonl
    into the same two CSVs.
  - `decoders/stripped_down_llama_assisted_decoder.py` gained
    `--assistant-schedule constant|heuristic` (default heuristic = HF dynamic
    budget, unchanged behavior).
  - All three MT-Bench runners now write `<answers stem>.run_config.json`
    (full CLI args + argv, for provenance).
- **Smoke validation (Modal A10G, 1 q × 32 tok):** Medusa tree-64
  2.00 tok/step; assisted k=5 1.78 tok/step (0.78/5 drafts accepted);
  baseline 1.00. GPU τ and generated text char-identical to the July MPS
  runs (greedy device-independence confirmed empirically). Note ISSCC 31.8
  (Tsinghua) drafts a *tree* (top-k per draft step), not a chain — its
  numbers are not directly comparable to HF-style assisted decoding.

### Measured acceptance + predicted speedup (2026-08-05, 20 MT-Bench q × 512 tok)

Data: `run_logs/modal/gpu_suite_limit20/` (also on the results volume).
tokens/step — greedy / typical(t=0.7): tree64 2.40/2.58, tree32 2.28/2.46,
tree16 2.07/2.25, tree8 1.91/2.02, tree4 1.74/1.86; assisted k=5 2.51;
baseline 1.00. The old target-only combination gave ~2.1x but omitted all five
Medusa heads. Including compiled head costs and the labeled 32-layer target
extrapolation gives **1.872x at N=32 and 1.824x at N=64 for greedy**; the
selected-position head reordering changes these only to 1.881x/1.837x.
Typical-mode combined values must be regenerated from the same table before
quotation. The compiled Vicuna-7B + Llama-160M result lands at **2.214x BF16**
and **1.328x Sphinx NF4/INT6**. Assisted acceptance at real lengths (2.51)
beats Medusa tree-64 (2.40): the smoke run's short-generation bias had
hidden this.

### EAGLE-1 implementation (started 2026-08-06; local acceptance superseded)

Decisions (Ryan): EAGLE-1 static tree only (EAGLE-2's dynamic tree deferred);
validation bar = greedy losslessness + measured τ near the paper's ~3.5-4 for
Vicuna-7B; no deadline pressure.

**Done + verified:**
- `EagleDrafterModel` + `load_official_eagle_drafter` in
  `eagle_speculative_decoder.py` — faithful to `yuhuili/EAGLE-Vicuna-7B-v1.3`
  (own embed copy; fc 8192→4096 with bias fusing cat(embedding, feature);
  ONE LlamaDecoderLayer with input_layernorm REMOVED; no final norm; lm_head
  shared from target). Loader hard-fails on any unmapped weight. 367M params.
- `EAGLE_MC_SIM_7B_63_CHOICES` vendored (paper default: 25 paths, depth 5,
  26 verify nodes incl. free root; same rank-tuple format as Medusa presets).
- `EagleOneDrafter.propose_tree` — static-tree drafting: warm drafter cache
  over (feature_i, token_{i+1}) pairs + root pair, then depth-by-depth
  frontier expansion with tree attention (DynamicCache; drafter cache rebuilt
  per step, inspectability choice — charge algorithmic work only).
- `tools/smoke_eagle_drafter.py`: (a) losslessness with a RANDOM drafter —
  output token-identical to plain greedy, 2.00 tok/step signature (free root
  + correction) ✓; (b) `--real-load` checkpoint mapping ✓.

**DONE 2026-08-06 (later session):** fast tree verification
(`generate_tree_verified`) reusing the Medusa machinery — buffers from
`generate_medusa_buffers` (node orders provably match: both sort by
(len, values)), additive tree mask, per-path logit reorder against the
LEAF-deduped `retrieve_indices` (15 rows, not 25 — candidate rows must be
built from the tree tensor via retrieve_indices, first integration bug),
greedy posterior, `_copy_selected_tree_cache`, plus the EAGLE-specific
FEATURES buffer carry (accepted positions' tree-forward hidden states feed
the next draft). `tools/run_eagle_mtbench.py` runner with component CSVs
(eagle_draft_warmup = artifact/exclude; eagle_draft_step frontiers 4,8,8,3,2;
tree_target_forward 26; kv_cache_gather). Modal: `eagle_drafter` pair field +
`eagle_config`; also added a generic `--only <config,...>` filter to the
harness. The local internal tests passed on tiny models and selected Vicuna
outputs, and cache surgery was green on transformers 5.13 (local) and 5.6.2
(Modal). However, the later full differential against official EAGLE did not
match; these checks do not establish correctness of the local acceptance trace.

**SUPERSEDED local result:** the earlier 20-question run reported 3.119253
tokens/step. A scope-matched official run produced **3.619495 tokens/step**,
while only 4/40 local turns and 0/20 complete questions matched the official
outputs. Use the official trace for current projections; do not quote the
3.119 result as valid EAGLE-1 acceptance.

**Drafter COMPILED 2026-08-06 (`tools/voyager_eagle_drafter_sweep.py`,
`voyager_out/eagle_drafter/drafter_sweep.csv`):** one draft forward costs
**~6.0–6.25 ms flat across widths P ∈ {1,2,3,4,8}** (199.8 MB weight stream
= fc + layer + lm_head ≈ 3.1 ms floor at 64 GB/s, + ~2.9 ms schedule
overhead — same overhead floor the N\* analysis found). `dram_kv_bytes` = 0
again (bug-report issue 3). Simplifications disclosed in the script
docstring: embeddings precomputed (gather DMA), lm_head random-weights
(shape-only), single-depth mask shape.

**RECOMPUTED 2026-08-16:**
[`tools/summarize_voyager_eagle1.py`](tools/summarize_voyager_eagle1.py)
combines the exact 20-question trace with an N=26 target schedule and every
steady-state drafter call. The five static-tree frontier widths are
`4,8,8,3,2`. The reference decoder's full-prefix warmup is excluded, but it is
replaced by one incremental persistent-cache carry forward whose width is the
preceding step's measured appended-token count. The final step of each turn
does not pay a carry forward. This is the precise meaning of the old shorthand
"six draft forwards."

At the scope-matched 512-token official yield of **3.609177 output tokens/step**:

| precision | target N=26 | tree-frontier drafts | amortized carry | step | ms/output | tok/s | speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 229.232 ms | 60.332 ms | 11.855 ms | 301.419 ms | 83.515 | **11.974** | **2.630x** |
| Sphinx NF4/INT6 | 133.628 ms | 31.117 ms | 6.093 ms | 170.838 ms | 47.334 | **21.126** | **1.563x** |

This beats the matched Vicuna Medusa-1 P=1 projections and the matched Vicuna
standard-SD control. The quantized EAGLE speedup remains limited by sequential
drafter work after target quantization removes most of the baseline's
weight-streaming slack. Full details and caveats are in
[`docs/eagle1_sphinx_results.md`](docs/eagle1_sphinx_results.md).

**Vicuna standard-SD control compiled 2026-08-16:** exact `k=5` acceptance is
2.511392 output tokens/step. The BF16 step is 221.579 ms target verification +
27.477 ms sequential Llama-160M drafting = 249.056 ms, giving **10.084 tok/s,
2.214x**. Sphinx NF4/INT6 is 126.213 + 13.773 = 139.986 ms, giving **17.940
tok/s, 1.328x**. EAGLE-1 therefore leads this matched control by only 2.6%
BF16 and 1.7% quantized. The draft uses a `12x64 -> 6x128` head repartition to
work around Voyager's native 64-wide relayout failure; projection shapes and
total attention arithmetic are preserved, but the per-head attention shapes
are an approximation. Artifact:
`voyager_out/vicuna_assisted_sphinx_ctx512_20260816/comparison.json`.

**FOLLOW-UPS COMPLETED 2026-08-16:** official EAGLE-1 differential,
Medusa-2 Vicuna-7B-v1.5, and EAGLE-3 Llama-3.1-8B. EAGLE-3 is the current
leader: **15.02 tok/s BF16 (3.74x)** and **28.21 tok/s Sphinx quantized
(1.94x)**. Medusa-2 reaches 2.8887 tokens/step; official EAGLE-1 reaches
3.6092 on the shared 512-token workload (3.6195 in the 1024-token
differential); EAGLE-3 reaches 5.1289. See
`voyager_out/followups_steps1_3_ctx512_20260816/summary.md`. Next: debug
first-token output divergences, measure actual quantized acceptance/quality,
fix the quantized N=1 -> N>1 mapping penalty, and add KV/controller costs
before final hardware claims.

### Modal GPU infrastructure (account `ryan10035869`)

Serverless GPU rental; per-second billing (smoke ≈ 3 min ≈ 5¢; A10G
≈ $1.10/h). Objects that exist on Modal:

- `scripts/run_on_modal.py` — the harness. Each config = its own GPU job.
- volume `specdecoding-hf-cache` — model weights, downloaded once, reused.
- volume `specdecoding-results` — ALL run outputs. **Runs write here, not to
  the laptop; nothing downloads automatically; same-config reruns
  truncate + overwrite these cloud files** (typical-acceptance runs use
  distinct `*_typical_t*` names so greedy/typical never collide). Habit:
  run → download → only then rerun.
- secret `huggingface` — HF_TOKEN, so containers can fetch gated Vicuna.

Commands:

```bash
modal run scripts/run_on_modal.py --stage smoke        # 4 configs, ~5¢ sanity pass
modal run scripts/run_on_modal.py --stage full --parallel
    # 12 configs: Medusa greedy+typical(t=0.7) x {64,32,16,8,4}, baseline,
    # assisted k=5. --typical-temperature 0 skips typical; --tree-sizes,
    # --limit, --max-new-tokens override; SUITE_GPU=L4 switches GPU type.
modal volume ls specdecoding-results /                 # what's on the volume
modal volume get specdecoding-results gpu_suite_full run_logs/modal_full_$(date +%m%d)/
    # MANUAL results download. Always use a FRESH destination dir —
    # downloading onto an existing path once produced nested "smoke 8/5/" dirs.
modal app list                                         # anything still running? (cost check)
modal app stop <app-id>                                # kill a runaway run
modal app logs <app-id>                                # re-attach to a run's logs
modal secret list && modal volume list                 # inventory
```

`--parallel` costs the same total GPU-seconds, just finishes ~N× sooner.
Greedy runs are the lossless, paper-claim numbers; typical runs are the lossy
upside curve (sampling → not reproducible run-to-run; quote averages, pair
with a judge score before publishing).
