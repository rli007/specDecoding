---
id: H31
title: Does the balance rule hold on other array sizes, precisions and models?
kind: hypothesis
thread: hardware
serves: hardware-family
status: closed
rank: 4
updated: 2026-12-09
owner:
ceiling: No speed ceiling; this is a generality test of CLAIMS.md A2. The saved 64-row compiles put the cost of a 24-row pass over a plain step at 1.04 to 1.10 at balance and 1.80 to 1.84 at twice balance (BF16, INT8, NF4; lab/price.py --table).
prediction: Written before any run. (A) On 32x32 and 128x128 at NF4 the 24-row pass over a plain step is within 5% of the 64x64 value, 1.10 at balance and 1.80 at twice balance; with Llama's acceptance the DFlash + DDTree speedup at balance is within 5% of 3.36x on both; on 32x32 the 64-row pass costs over 1.8 plain steps, because 64 rows no longer fit. (C) INT8 within 5% of 1.06 and BF16 within 5% of 1.04 at balance; NVFP4 without the cache step has a plain step of 80 to 86 ms and a 24-row ratio of 1.75 to 1.90 at 64 GB/s. (D) Both Qwen3 targets give 1.05 to 1.15 at 32 GB/s and 1.7 to 1.9 at 64 GB/s, and the DFlash pass costs 18% to 28% of a plain step (Llama 21%); with measured acceptance, not run yet, the speedup lands between 2.8x and 3.8x. (E) Scratchpad of 1 or 4 MiB moves the round by under 5%; a 64-lane matrix-vector unit raises the plain step at 64 GB/s to 120 to 140 ms; a 256-lane vector unit moves the round by under 2%.
kill_if: Any balanced compile of A, C or D has a 24-row pass over plain step more than 10% away from the 64x64 Llama value at the same precision. Then bandwidth over array columns is not the whole rule, and the card must name what else matters.
next: None. Follow-ups if wanted: DeepSeek's EAGLE-3 checkpoints on Qwen3, and BF16 tree passes there to test stacking.
prior_art: sequoia, spectra-tombesi, dynacore, liztail, sisa, tpu-v1
blocked_on:
outcome: answered
result: Yes at 24 rows. Worst departure 8.62% (predicted 5%; kill line 10%). Qwen3-8B reaches 2.97x and Qwen3-4B 2.79x with DFlash + DDTree (predicted 2.8x to 3.8x), against 3.36x on Llama.
learned: What matters is memory bandwidth over array columns, on any array, precision or model tried; a bigger array pays off only through speculation, because plain decoding is limited by memory.
evidence: research/family_sweep_20261209
claims: A2, A18, B1, B7, E
---

## Mechanism

CLAIMS.md A2 says verifying a tree costs about one plain step as long as memory delivers no more weights per cycle
than the array loads. From the compiler source, an array of R rows and C columns loads C weights per cycle and reuses
each loaded block for up to R tree rows. So the balanced bandwidth should scale with C and the largest cheap tree
with R. Every saved compile has R = 64, so half of that is untested. No term of the speedup is improved; the card
decides whether the rule is about this chip or about the family.

## Ceiling

None to price. The references are the saved 64x64 compiles read through `lab/price.py`.

## Prior art

As card [H03](H03_hardware_family.md): hardware-aware tree sizing is published (`sequoia`); the others reshape an
array for small-batch weight delivery. None maps precision, bandwidth and array size for speculative decoding. This
is not a survey.

## Plan

1. Compile (approved): `python research/family_sweep_20261209/compile.py`, 53 jobs, one at a time, one thread.
   A, array size (17). C, precision (8). D, Qwen3-8B and 4B (20). E, other knobs (7). One control.
2. Price through `lab/price.py`, extended to other array heights and models with the owner's OK of 2026-12-09.
3. Modal (needs a yes, about $2, stop at $4): EAGLE-3 and DFlash acceptance on both Qwen3 targets, the 16 prompts of A3.

Run B of the first proposal (arrays with fewer rows) was dropped by the owner; the 32x32 64-row compile is the only
point that bears on it.

## Log

- 2026-12-09: framed and approved. Predictions above written before the first compile.
- 2026-12-09: 53 of 53 compiles complete; the control reproduced the saved price. Kill rule not met: worst departure
  8.62% (Qwen3-4B, 32 GB/s). Missed predictions: the NVFP4 ratio (1.68 against 1.75 to 1.90), Qwen3-4B at 32 GB/s
  (1.20 against 1.05 to 1.15), the DFlash pass at 64 GB/s (38% to 40% of a plain step against 18% to 28%), and the
  256-lane vector unit (+6.5% of a round against under 2%). The Qwen3 speedup prediction is not tested yet.
- audited 2026-12-09 (one fresh agent): 10 objections. Fixed: the array-size conclusion, which was backwards at one
  bandwidth; the Qwen3 and vector-unit causes; the prediction table; the matrix-vector unit wording; two traps in
  `lab/price.py`. Recorded under Limits: balance 1 and 2 only.
- 2026-12-09: the owner approved the Qwen3 acceptance runs (about $2, stop at $4). Twelve jobs, estimated $3.04. Predicted
  2.8x to 3.8x: 8B held at 2.97x, 4B just missed at 2.79x. DFlash + DDTree leads EAGLE-3 by 50% and 39%.
- audited again 2026-12-09 (same agent, files only): 8 objections. It pointed at a rotary-base mismatch in EAGLE-3 on Qwen3;
  a rerun showed it was real (3.7% and 5.6%) and the numbers were replaced. The other objections were wording, fixed.
