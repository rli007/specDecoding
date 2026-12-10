---
id: H05
title: Reproduce the cheapest published verifier-side saving on our target and price it
idea: Copy a published way to make checking cheaper
proposed_by: both
so_far: Not started; the published ones all change the answers
cost: Not priced
thread: 3 cheaper verification
serves: lossy-curve
status: idea
rank: 5
updated: 2026-11-30
---

Several papers report cutting the target's work during verification with small quality loss (sparse
verification, task-dependent layer skipping). The repo's
own attempts at removing target work lost the text (CLAIMS.md A14).

Read beyond the abstract on 2026-12-01 (records `sparse-verification`, `tss`, `specpv`, `quasar`): all four
are approximate. Precision is stated for two of them (fp16 for the block-skipping method, W8A8 for the
quantized verifier), and none measures weight traffic. Frame this only if the owner wants a lossy verifier
in the paper; the first question is whether skipped blocks or channels reduce the bytes streamed per pass
on this hardware.
