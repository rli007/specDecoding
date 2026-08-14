# Speculative Decoding on Sphinx — the whole story, from the ground up

A study document for the work of 2026-08-05/06. Written to be read top to
bottom; each stage builds on the previous one. Professor-style questions with
model answers at the end.

---

## Stage 0 — Why decoding is slow (the physics)

A transformer generates text one token at a time because token N+1 depends on
token N. Each token requires one **forward pass** — one full trip through the
network.

The cost of a forward pass has two independent components:

- **Memory**: every weight must travel from DRAM to the chip. Vicuna-7B at
  Sphinx's ~4-bit precision is ~3.9 GB. At 64 GB/s that's ~61 ms — *per token*.
- **Compute**: the arithmetic itself. One token needs ~13.5 GOP; at Sphinx's
  8.192 TOPS that's ~1.6 ms.

61 ms of memory vs 1.6 ms of math: decode is **memory-bound**. The matrix unit
sits ~97% idle, waiting for weights. This is the single fact the entire
project flows from.

Contrast **prefill** (processing the prompt): many tokens share one weight
load, so the same 3.9 GB serves hundreds of tokens' worth of arithmetic —
compute-bound, ~97% utilized. The whole game is: *make decode look like
prefill*.

**Check yourself:** if you doubled Sphinx's TOPS, how much faster would
decode get? (Answer: almost not at all — decode time is set by bandwidth,
not arithmetic. This asymmetry is why every result below looks the way it
does.)

---

## Stage 1 — Speculative decoding: guess, then verify in bulk

The sequential dependency applies to *generating* tokens, not *checking*
them. Given k guessed future tokens, one forward pass over all k tells you,
at every position, what the model would have emitted. Keep the guesses that
match until the first mismatch. Checking k tokens costs one weight load —
the memory-bound chip's idle math absorbs the extra positions.

**Losslessness (greedy):** you only ever keep tokens the target's own argmax
endorses, so output is *provably identical* to plain greedy decoding — we
verified character-identical text at every level, repeatedly. Speed changes;
text does not. This is why greedy numbers are the paper's hardware claim.

**The free root:** verification itself always yields the target's own next
token at the last accepted position. So every step appends at least 1 token:
`tokens_per_step = accept_length (τ) + 1`. Speculation can never be *slower*
in tokens; it can only cost more per step.

Three ways to make guesses, and this taxonomy organizes everything:

| method | drafter | drafting is | guesses are |
|---|---|---|---|
| draft model ("assisted") | separate small LM (160M/1B) | sequential, k full passes | good (a real LM) |
| Medusa | 5 heads bolted onto the target | parallel, but streams ~381 MB and costs ~12 ms in Voyager | weaker (no sequential conditioning) |
| EAGLE | 1 decoder layer eating the target's hidden states | sequential, but tiny per pass | best (autoregressive + rich features) |

Both tree methods hedge weak guesses by verifying a **tree** of alternatives
(Medusa 64 nodes, EAGLE 26) in one forward, using a custom attention mask so
each branch sees only its ancestors. The mask is a tiny static table — data,
not compute.

---

## Stage 2 — The measurement architecture: numerator × denominator

    speedup = (tokens per step) ÷ (step cost relative to plain decode)

These factors are measured on *different machines* and never contaminate
each other:

**Numerator — acceptance, measured on GPUs.** Greedy argmax is deterministic:
same model + same prompt → same tokens on any hardware. We proved it: the
A10G reproduced July's MacBook runs token-for-token. So cheap cloud GPUs give
paper-grade acceptance numbers; their wall-clock is irrelevant and never
quoted. The instrumentation: every model invocation logged as one row
(component, positions processed, cache length) — the "what ran, how many
times, in what order" record. Implementation artifacts (cache rebuilds that
real systems do as cache *crops*) are logged but tagged for exclusion.

**Denominator — cycles, from the Voyager compiler.** Voyager compiles the
actual tensor graph to Sphinx and *schedules* it: every DMA, matmul, and
semaphore on resource lanes, with starts = max(end of dependencies). That
models overlap (double buffering) — which is why it beats MAC-counting: the
answer depends on what *hides under* what.

Three compiler findings anchor everything:

1. **Tree cost = dense cost.** Voyager adds the attention mask as a dense
   input tensor, so a tree-masked step costs exactly what an N-token causal
   step costs. The entire tree-size cost curve came from the stock decode
   path — zero new compiler code.
2. **The knee (N\* ≈ 66).** Step cost is nearly flat in N (≈13.8k
   cycles/token — just activation DMA) until ~N=66, then jumps to ~90k
   cycles/token (compute-bound). Below the knee, extra tree nodes are paid
   for with idle math: **verification is almost free exactly up to the point
   where the compute roofline is reached.** Medusa's stock 63-node tree sits
   at the knee. The knee is *schedule-dependent* (ideal-overlap limit ≈ 36);
   it scales with bytes/param × TOPS / bandwidth — so quantization *lowers*
   it: quantization and speculation compete for the same memory-compute gap.
3. **The heads are not free.** Five heads contain 739M major MACs per position
   and stream 381.2 MB of NF4 weights. Voyager schedules 11.686 ms at P=1 and
   12.798 ms at P=64. P=64 performs 64x the MACs but fills the matrix array;
   P=1 is a 64-lane GEMV. This head term was absent from the old ~2.1x result.

---

## Stage 3 — The results, one method at a time

All greedy/lossless, 20 MT-Bench questions × 512 tokens, Vicuna-7B unless
noted. Step-cost ratios from the refreshed 64 GB/s sweep.

| method | tokens/step | step cost | speedup |
|---|---|---|---|
| Medusa tree-64 | 2.40 | 1.316× | **1.82×** |
| Medusa tree-32 | 2.28 | 1.218× | **1.87×** |
| EAGLE-1 | **3.12** | 1.08× + ~37 ms drafting | ~1.9× |
| Assisted k=5 (160M) | 2.51 | ~1.16–1.31× (bounded) | ~1.9–2.2× |
| Assisted (Llama-3.1-8B + 3.2-1B) | 4.80* | — | ~2.3–2.8×* |
| baseline | 1.00 | 1× | 1× |

**Medusa:** acceptance falls smoothly with tree size (2.40 → 1.74 at 4
nodes), but cost falls too. After including all five heads, N=32 is the measured
grid optimum (1.87x versus 1.82x at N=64). Tree size is a hardware parameter;
the selected-position head optimization only raises the N=32 estimate to 1.88x.

**Typical acceptance** (lossy, temperature 0.7): +0.1–0.2 tokens/step at
every tree size, and GPT-4 judge scores **at or above** the greedy baseline
(7.25–7.81 vs 6.96). Not a paradox: greedy text is repetitive/dull
("degeneration"), sampled text reads better, and judges reward it — the same
reason canonical MT-Bench samples. Judge only what can differ: greedy
outputs are identical to baseline *by construction*, so judging them is
re-grading the same text.

**Assisted:** the 160M draft accepts 0.78/5 — cheap drafts, weak guesses.
The Llama pair's 4.80* is inflated by two artifacts worth naming: the 1B
draft is *distilled from* the 8B target (best-case agreement), and base
models never emit EOS, so they self-converse for the full budget —
easy-to-predict text. Honest label required.

**EAGLE — the centerpiece finding.** Best acceptance of any lossless method
(3.12; paper claims ~3.9 — gap hypotheses: their original tree was likely
larger, our shorter generations, or a drafting convention detail). But the
compiled drafter cost can invert the ranking: one draft forward = **6.0–6.25 ms
flat across widths** — ~200 MB of weights (fc + layer + lm_head) ≈ 3.1 ms at
64 GB/s plus a ~2.9 ms schedule floor — and EAGLE makes **six sequential
passes per step** (~37 ms). Width is free; the pass is not. The former
**~1.9× vs Medusa 2.09×** comparison was invalid because Medusa's five heads
were omitted; Medusa is now 1.87× at N=32. Recompute EAGLE under the same
target extrapolation before claiming either ordering. The recovery knobs remain
a tighter schedule and role-specific drafter precision, but their old
~2.3x/~2.45x estimates must also be regenerated.

---

## Stage 4 — Correctness engineering (how we trust all this)

- **Losslessness as an executable invariant.** Even a *random* drafter must
  produce output identical to plain greedy — verification only keeps tokens
  the target endorses. Tested at every level: tiny models (both verifier
  paths), real 7B on GPU (character-identical to baseline), across devices.
  A random drafter also has an arithmetic signature (exactly 2.00
  tokens/step in bonus-token semantics: free root + correction) — matching
  it is evidence the acceptance logic is right.
- **Determinism as a cross-device check.** GPU τ matching the MacBook's
  July numbers token-for-token closed the "does acceptance transfer"
  question empirically, not just theoretically.
- **Reuse over reimplementation.** EAGLE's fast verify reuses Medusa's
  buffers — legal because both sort tree nodes by (length, values); the one
  integration bug (25 candidate rows vs 15 leaf-deduped rows) was caught
  immediately by the tiny-model invariant test.
- **Debugging by bisection.** The multi-layer export bug was isolated by
  holding everything constant and toggling one variable at a time:
  checkpoint (random weights fail too) → head geometry (three geometries
  fail) → mask (zeros fail) → voyager wrapper (plain torch.export fails) →
  **layer count (1 OK, ≥2 fails)**. Result: a 30-second, no-download repro
  script — the difference between "it's broken" and a fixable bug report.
- **Provenance.** Every run writes a run_config sidecar; code committed
  alongside data; results exist in two places (cloud volume + laptop);
  filenames/folders prevent silent overwrites between pairs and stages.

---

## Stage 5 — Honest limits (know these cold before quoting anything)

1. **B, the absolute full-model step time, is bounded (64–90 ms), not
   measured** — the multi-layer export bug blocks `--full_model`. Ratios are
   stable across the range; absolute ms/token are not quotable yet.
2. **All cycle numbers are schedule-dependent** — the ~3 ms per-forward
   floor is what Voyager's *current* schedule emits (same reason N\* is 66,
   not the ideal ~36). Chip measurements are the correction.
3. **τ gap vs the EAGLE paper** (3.12 vs ~3.9) is unresolved; the
   differential test against official code is the closer.
4. **20 questions × 512 tokens** is credible but not canonical (80 × 1024);
   one canonical run is the final numbers pass.
5. **The Llama-pair 4.80 carries base-model inflation** (see Stage 3).
6. `dram_kv_bytes` reads 0 in every report — KV traffic accounting is an
   open compiler question; don't quote KV-dependent conclusions yet.

---

## Professor questions — with model answers

**Q: Why is greedy speculative decoding lossless? Prove it in one breath.**
A: Verification computes, at every position, the target's own argmax given
the accepted prefix; a guess is kept only if it equals that argmax. By
induction over positions, the kept sequence is exactly the plain greedy
sequence. Empirically: character-identical outputs on every diff we ran.

**Q: Your acceptance was measured on an NVIDIA A10G. Why does it apply to
your chip?**
A: Greedy decoding is an argmax over deterministic arithmetic — same model,
same prompt, same tokens on any hardware (floating-point tie-flips are
possible in principle; we observed exact cross-device reproduction). The GPU
is a fast calculator for the *algorithm's statistics*; no GPU *timing* enters
any Sphinx number.

**Q: Verifying 64 tokens surely costs 64× the compute. Why does your tree
step cost only 15% more than a decode step?**
A: Compute, yes — 64×1.6 ms of math. But the step's time is set by the 61 ms
weight stream, which is *shared* by all 64 positions. The math hides under
the memory transfer until N ≈ 66, where compute becomes the binding
constraint — that's the knee, and it's the roofline argument made concrete
by a scheduled cost model.

**Q: EAGLE beats Medusa in every GPU paper. Why is it losing on Sphinx?**
A: EAGLE's advantage is bought with 5–6 *sequential* drafter passes per
step. On a GPU those hide in idle compute. On Sphinx each pass re-streams
~200 MB (layer + fusion + lm_head) and pays the scheduler's fixed floor —
~37 ms/step of drafting that Medusa doesn't pay, because Medusa's drafting
is a parallel matmul folded into the already-memory-bound verify pass. τ 3.12
vs 2.40 doesn't cover a 1.08×→~1.6× step-cost gap. The ranking is a function
of the hardware's roofline, not of the algorithms alone.

**Q: How do quantization and speculative decoding interact?**
A: They spend the same resource: the gap between the memory and compute
rooflines. Quantization narrows T_memory (faster baseline); speculation
raises T_compute toward T_memory (more work per step). N\* ∝ bytes/param ×
TOPS / bandwidth, so every quantization gain shrinks the free-tree region.
The speedups do not multiply; the interaction curve is unpublished, and we
can generate it (sweep b × N in Voyager).

**Q: Your lossy configs scored *higher* than your lossless baseline. Should
I be suspicious?**
A: It would be suspicious if they hadn't. Greedy decoding causes known text
degeneration; temperature sampling reads better and GPT-4 judges (like
humans) prefer it — canonical MT-Bench samples for this reason. The claim we
make is "no degradation from *typical acceptance* at matched sampling," and
the missing airtight control — a plain temperature-0.7 baseline — is noted
and cheap to add.

**Q: How much do you trust the compiler's numbers?**
A: As relative comparisons under a stated schedule: strongly — the flat
region's marginal cost matches DMA arithmetic exactly, and the knee
reconciles with the roofline in the overhead-free limit. As absolutes:
bounded trust — the baseline carries ~3 ms of schedule overhead, the
full-model compile is blocked by a bug we isolated and reported (with
repro), and KV traffic reads zero. The chip supplies the correction; the
paper's claims are ratios, which are robust.

**Q: What would you measure first when silicon returns?**
A: (1) the absolute baseline step B — it pins every ratio to wall-clock;
(2) the per-launch schedule overhead — it decides whether EAGLE's recovery
to ~2.3× is real; (3) the runtime-indexed gather DMA for KV compaction —
the one operation speculation adds that isn't a matmul.

**Q: Why not train Medusa heads for Llama-3.1 / use EAGLE-2 / larger trees?**
A: Scoped, not dismissed. Heads-for-Llama-3.1 is a ~1-day training job that
introduces a confound (head quality vs method quality). EAGLE-2's dynamic
trees are data-dependent control flow — precisely what a statically
scheduled accelerator dislikes; that contrast is itself a finding. Trees
beyond 64 nodes cross the measured knee, and beyond the preset requires
re-running the authors' tree-construction — flagged as future work.

---

*Companion artifacts: CLAUDE.md §10 (session log), VOYAGER_BUG_REPORT.md,
`run_logs/modal/` (all measured data), `voyager_out/` (all compiled data).*
