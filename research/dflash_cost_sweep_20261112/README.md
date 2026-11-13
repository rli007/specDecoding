# DFlash drafter cost sweep at 64 and 32 GB/s — 2026-11-12

**Question.** How does one DFlash drafter pass cost change with draft block size,
carry and DRAM bandwidth, and what does DFlash buy on Sphinx at 32 GB/s?

**Method.** `campaign.py --stage dflash` (added for this sweep) compiles the complete
drafter (`z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat` shapes: fc, 5 layers, shared
128k lm_head + log-softmax) with `profile_dflash_drafter.py`. Seeded random weights,
Voyager db08440 (local env-gated feed patch, inactive), 64x64 array, 128-lane vector
unit, 2 MiB scratchpad, 1024-token prefix, 2048-slot cache. 24 new compiles, all
complete, run serially with one thread:

| | blocks (root + draft slots) | carry | precisions |
|---|---|---|---|
| 64 GB/s, `runs/` | 5, 8, 10, 13, 17 | 5 | BF16, NF4 |
| 64 GB/s | 13 | 5 | INT8 |
| 64 GB/s | 13 | 1, 13 | BF16, NF4 |
| 32 GB/s, `runs_bw32/` | 5, 8, 10, 13, 17 | 5 | BF16, NF4 |
| 32 GB/s | 13 | 5 | INT8 |

Block 13 at 64 GB/s (BF16, NF4) already existed and was reused.

## Drafter pass, ms (carry 5)

| | block 5 | 8 | 10 | 13 | 17 | 5 -> 17 | bound by |
|---|---:|---:|---:|---:|---:|---:|---|
| BF16, 64 GB/s | 52.8 | 53.1 | 53.3 | 53.6 | 54.1 | +2.4% | DRAM (98%) |
| NF4, 64 GB/s | 27.3 | 27.5 | 27.6 | 27.9 | 28.2 | +3.3% | compute (97%) |
| BF16, 32 GB/s | 103.1 | 103.7 | 104.1 | 104.8 | 105.7 | +2.4% | DRAM (99%) |
| NF4, 32 GB/s | 30.1 | 30.6 | 30.9 | 31.5 | 32.2 | +6.7% | both (compute 89%, DRAM 94%) |
| INT8, block 13 | | | | 29.6 (64) / 56.4 (32) | | | DRAM at 32 |

* **Block size is nearly free on the draft side.** The pass streams the same
  weights at every block (3.19 GB BF16, 1.63 GB INT8, 841 MB NF4), and the
  lm_head + log-softmax share is constant (16.9 / 8.2 ms at 64 GB/s).
* **Carry does not matter:** 1 -> 13 carried rows moves block 13 by +0.2% BF16
  (53.56 -> 53.66) and +2.5% NF4 (27.23 -> 27.92).
* **Halving bandwidth** doubles the BF16 and INT8 pass (DRAM-bound) but raises
  NF4 only 13% (27.9 -> 31.5 ms), because the NF4 pass was compute-bound.

## DFlash on Sphinx, both bases (block 13 drafter)

Acceptance is unchanged from `../dflash_tree_replay_20261112` (16 held-out
MT-Bench first turns, first 160 tokens, BF16 oracle replay, reused for NF4).
Targets at 32 GB/s combine `runs_bw32/*_r256` (N 1, 16, 32, 64, 96) and the older
`runs/*_bw32` (N 1, 2, 8, 24, 60); both share commit and hardware and agree
exactly at N=1. Other N are interpolated linearly between compiled N >= 2.

| | plain tok/s | chain (13) | tree 24 | tree 32 | tree 64 | tree 96 | best tree |
|---|---:|---:|---:|---:|---:|---:|---|
| BF16, 64 GB/s | 3.82 | 2.98x | 3.73x | 3.75x | 3.85x | 3.58x | 3.85x @ 60-64 |
| BF16, 32 GB/s | 1.92 | 3.04x | 3.80x | 3.82x | 3.85x | 3.72x | 3.89x @ 60 |
| NF4, 64 GB/s | 12.88 | 1.69x | 2.10x | 2.11x | 2.14x | 1.58x | 2.14x @ 60 |
| NF4, 32 GB/s | 6.76 | 2.84x | **3.46x** | 3.40x | 3.22x | 2.56x | **3.46x @ 24** |

* **At 32 GB/s NF4 speculation pays much more** (3.46x against 2.14x), because the
  N=1 -> N=2 verify jump disappears (148.0 -> 146.1 ms) while the drafter grows
  only 13%. Absolute NF4 throughput still drops (23.3 against 27.6 tok/s).
* **The best tree shrinks to 16-32 rows at 32 GB/s NF4**; 64 rows give 3.22x.
  BF16 is nearly bandwidth-independent because target and drafter both scale.
* EAGLE-3 greedy at 64 rows, depth 7 (`dflash_pricing.csv`): NF4 2.16x at
  64 GB/s, 3.30x at 32 GB/s; DFlash at its best size beats it at 32 GB/s
  (3.46x). EAGLE-3 at 32 rows is not priced at 32 GB/s: no width-6 frontier compile.

## Files

* `drafter_costs.csv` — every DFlash compile (pass, layers, lm_head, busy shares, bytes).
* `dflash_pricing.csv` — DFlash chain/tree and EAGLE-3 (64 rows) on both bases,
  BF16 / NF4 / INT8 (INT8 reuses BF16 acceptance; its 32 GB/s chain is priced at
  N=16 because no INT8 N=2/8 target exists there).
* `figA_drafter_cost_vs_block.png`, `figB_dflash_speedup_32_vs_64.png`.

## Limits

Cost-model estimates, random weights, controller/tree-building and KV gather
not costed, NF4 acceptance borrowed from BF16, oracle replay rather than live
decoding. Only block 13 has held-out acceptance; blocks 8 and 10 (E43 chains
h=7, 9) have 8-question tuning acceptance only, so other blocks are costed but
not priced.

## Reproduce

```bash
cd research/fig2_sphinx_calibrated_20261103
python -B campaign.py --compiler-root ../../scratch/voyager-compiler-main --threads 1 --stage dflash \
  --runs-dir runs_bw32 --bandwidth 32 --exclude '*_c1,*_c13'
python -B campaign.py --compiler-root ../../scratch/voyager-compiler-main --threads 1 --stage dflash
cd ../..
python research/dflash_cost_sweep_20261112/summarize.py
```
