---
id: H12
title: A measured GPU speedup for tree decoding with a quantized target
idea: Measure the speedup on a real GPU
proposed_by: owner
so_far: Not started
cost: Not priced
thread: gpu
serves: gpu
status: idea
rank: 12
updated: 2026-12-01
---

The GPU numbers so far are chains only (CLAIMS.md A8). `scripts/sglang_tree_harness.py` covers EAGLE-3 trees;
SGLang's DFlash is chain-only, so DDTree needs new work. The owner listed this as a next step. Frame it when
the accelerator method is settled; a GPU wall-clock comparison needs a control, candidate, control order
and several repeats, since run-to-run noise is larger than on the cost model.
