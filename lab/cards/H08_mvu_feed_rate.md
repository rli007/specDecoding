---
id: H08
title: What is the real weight feed of the vector unit at one row?
idea: Find the vector unit's real one-word speed
proposed_by: claude
so_far: Needs an answer from Jeffrey
cost: Free (a question)
kind: question
thread: hardware
serves: cost-model
status: parked
rank: 8
updated: 2026-12-01
blocked_on: The compiler's author (Jeffrey). The compiler prices the one-row vector path at the DRAM rate (128 NF4 weights per cycle at 64 GB/s); the HLS source shows a single 32-byte channel. Which is right?
changes: CLAIMS.md A1, A2, A4 and B1. Nothing on the balanced reference. At 64 GB/s it decides whether the lower speculation multiplier there (2.06x) is real or comes from the plain-decode price.
next: Ask. Nothing to run. If the answer changes the one-row price, recompile the one-row target (a compile needs approval).
---

Every NF4 speedup is measured against plain decoding, priced as the one-row compile. If that path is really
slower, the plain baseline at 64 GB/s rises and the step from one row to two rows shrinks (CLAIMS.md B1).
Source of the doubt: deliverables/dse_framing_20261027/diagnosis_2026-10-28.md.

- 2026-11-30: parked on a question for the compiler's author.
- 2026-12-09: sized, not answered. A 64-lane unit makes the plain NF4 step at 64 GB/s 133.18 ms instead of 77.61 and the 24-row decoder 3.51x instead of 2.05x (research/family_sweep_20261209).
