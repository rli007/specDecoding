# DFlash draft trees (DDTree rule), offline replay — 2026-11-12

**Question.** Official DFlash verifies one chain per round. On Sphinx, verification rows
from ~2 to ~60 cost almost the same, so a tree built from DFlash's single pass should
be nearly free. How much acceptance does a tree add for the Llama-3.1-8B DFlash
drafter, and where does that land on Sphinx?

**Method.**
1. `tools/future_feature_probe.py --phase topk` (Modal A100, 73 s): one frozen DFlash
   pass (`z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat` @ d3af30d, block 12 = E43's
   selected horizon) at every reference position of the E43 dataset
   (`future_data_20261005`: 80 MT-Bench first turns, ≤160 tokens, BF16
   Llama-3.1-8B-Instruct greedy references + target features). It saves the top 32
   tokens and their log-probs for each block slot (rank 0 is pinned to the argmax).
   Output: `run_logs/dflash_topk_20261112/topk.pt` (27 MB, gitignored; also on the
   results volume at `eagle3_search_20260907/future_topk_20261112/`).
2. `tools/dflash_tree_replay.py` (CPU, 4 s): DDTree rule (arXiv 2604.12989). Positions
   are treated as independent marginals, nodes are added best-first by summed log-prob
   up to the row budget, and there is no extra drafter pass. Accepted = root + longest
   tree path equal to the reference continuation.
   Tests: `python -m unittest tools.test_dflash_tree_replay` (best-first equals
   brute force; prefix-closed; chain equals E43's `prefix_match`).

**Fidelity.** The argmax chain reproduces E43 exactly: held-out 2,101 tokens / 589
rounds = **3.567**, tuning 1,156 / 336 = 3.440.

## Acceptance (useful tokens per round, root included)

| rows N | held-out 16 | all 80 |
|---:|---:|---:|
| 13, chain (E43 control) | 3.567 | 3.488 |
| 8, tree | 3.813 | 3.769 |
| 13, tree | **4.177** (+17% at equal rows) | 4.170 |
| 16, tree | 4.332 | 4.308 |
| 24, tree | **4.548** | 4.542 |
| 32, tree | 4.628 | 4.635 |
| 40, tree | 4.732 | 4.750 |
| 60, tree | **4.955** | 4.935 |
| 64 / 96 / 128, tree | 4.990 / 5.162 / 5.266 | 4.967 / 5.121 / 5.240 |

## Sphinx (held-out 16)

Round = calibrated target(N) + one compiled DFlash drafter pass. Target costs come
from `research/fig2_sphinx_calibrated_20261103/fig2_panel_b.csv` (Voyager db08440,
64 GB/s, 1024-token prefix).

**Drafter pass, compiled** with `research/fig2_sphinx_calibrated_20261103/profile_dflash_drafter.py`
on the same compiler and hardware basis (runs `dflash_block_{nf4,bf16}_b13_c5`). The
compile covers the complete drafter (fc + 5 layers) plus the shared 128k lm_head and
log-softmax, with block 13 and 5 carried context rows:

| | DFlash, 1 pass | of which lm_head | weights streamed | bound by | EAGLE-3 per round (fig2: 5 frontier + carry) |
|---|---:|---:|---:|---|---:|
| NF4 | **27.87 ms** | 8.2 ms | 841 MB | compute 97% busy, DRAM 57% | 32.06 + 6.22 = 38.3 ms (N=24) |
| BF16 | **53.60 ms** | 16.9 ms | 3.19 GB | DRAM 98% busy | 62.52 + 14.11 = 76.6 ms (N=24) |

The pre-compile estimates were 28.7 and 54.8 ms. All rows use **BF16 acceptance**,
including the NF4 columns.

| | N | tokens/round | NF4 tok/s | NF4 × AR | BF16 tok/s | BF16 × AR |
|---|---:|---:|---:|---:|---:|---:|
| DFlash chain | 13 | 3.567 | 21.8 | 1.69 | 11.4 | 2.98 |
| DFlash tree | 13 | 4.177 | 25.5 | 1.98 | 13.3 | 3.49 |
| DFlash tree | 24 | 4.548 | 27.1 | **2.10** | 14.3 | **3.73** |
| DFlash tree | 60 | 4.955 | 27.6 | **2.14** | 14.7 | **3.85** |
| EAGLE-3, same 16 prompts | 24 | 4.531 | 25.4 | 1.97 | 13.3 | 3.47 |
| EAGLE-3, same 16 prompts | 60 | 5.062 | 26.6 | 2.06 | 14.0 | 3.68 |

## Matched EAGLE-3 (same 16 prompts), 2026-11-12

`tools/eagle3_search.py --oracle --precision bf16 --prompt-format user_only --max-tokens 160`
on the 16 held-out questions, Fig 2 tree shapes (Modal stage
`eagle3_matched_heldout16_20261112`, A100, 138 s, ~$0.11; JSONs in
`run_logs/eagle3_matched_heldout16_20261112/`). `compare_matched.py` writes `matched.json`.

- **Prompts identical:** EAGLE-3's prompt ids equal the user-only chat template for all 16.
- **References 7/16 identical.** The other 9 share a prefix (6–109 tokens), then drift.
  This is BF16 near-tie flips between EAGLE's Llama implementation (transformers 4.53.1)
  and E43's stack (4.57.3), so each method is scored on its own greedy BF16 answer.

| rows | EAGLE-3 tok/round (16) | DFlash tree (16) | EAGLE-3 (7 identical) | DFlash (7 identical) | NF4: EAGLE-3 / DFlash | BF16: EAGLE-3 / DFlash |
|---:|---:|---:|---:|---:|---:|---:|
| 24 | 4.531 | 4.548 | 4.595 | 4.681 | 1.97x / **2.10x** | 3.47x / **3.73x** |
| 30 | 4.692 | 4.628 | 4.771 | 4.711 | 2.02x / **2.11x** | 3.55x / **3.76x** |
| 40 | 4.853 | 4.732 | 5.027 | 4.864 | 2.05x / **2.12x** | 3.62x / **3.79x** |
| 50 | 4.932 | 4.841 | 5.095 | 4.993 | 2.05x / **2.13x** | 3.62x / **3.81x** |
| 60 | 5.062 | 4.955 | 5.201 | 5.095 | 2.06x / **2.14x** | 3.68x / **3.85x** |

**Reading:** acceptance is a tie at 24 rows, and EAGLE-3 leads by 1–3% from 30 rows up.
That holds on both the 16-question set and the exact 7-question subset. DFlash's Sphinx
lead (4–7%) therefore comes **entirely from cheaper drafting**: one 27.9 ms pass instead
of 38.3 ms (NF4). The earlier ~12% gap used Fig 2's EAGLE-3 numbers from 6 other,
harder prompts (4.33 at N=24 vs 4.53 here).

## Limits — read before quoting

- **Matched prompts, not fully matched answers.** 9/16 references differ after a shared
  prefix (see above); the exact 7-question subset agrees with the 16-question result.
  Small sample: 2,101 tokens (749 in the exact subset).
- **BF16 acceptance only.** Quantized (NF4/INT6) acceptance is not measured for either
  method here.
- **Drafter compile simplifications.** Weights are seeded random (cost only). The
  noise-embedding gather and target feature export are excluded, as for EAGLE-3.
  Context and block K/V are projected by one linear; the official code makes two calls.
  The carry is fixed at 5 rows. The draft cache traffic is reported under activation
  bytes (`dram_kv_bytes` = 0). Controller/host time is not modelled for either method.
- **Oracle-feature replay.** The drafter always sees sequential reference features,
  not the features a live tree verify would produce (same caveat as E43 and the
  EAGLE-3 replay). Tree-attention numerics are not modelled.
- **Quantized trees.** Shared INT6 activation scales across rows break row isolation;
  NF4 tree verification is not exactly lossless as implemented.
- **Prior art.** The tree rule is DDTree (Qwen only; MT-Bench 4.28 → 6.58 at its best
  budget, up to 1024 nodes). What is new here is the Llama-3.1-8B result at Sphinx
  budgets (≤60 rows).

Reproduce:

```bash
MODAL_PROFILE=ryan10035869 MODAL_ENVIRONMENT=main modal run scripts/run_eagle3_search_on_modal.py \
  --stage <fresh_stage> --future-phase topk --data-stage future_data_20261005 --timeout-seconds 1500
# drafter compiles (local, serial; ~1-2 min each, ~16 GB peak)
cd research/fig2_sphinx_calibrated_20261103
python -B profile_dflash_drafter.py --compiler-root ../../scratch/voyager-compiler-main --threads 2 \
  --output runs/dflash_block_nf4_b13_c5 --block 13 --carry 5 --precision nf4 --bandwidth 64.0
python -B profile_dflash_drafter.py --compiler-root ../../scratch/voyager-compiler-main --threads 2 \
  --output runs/dflash_block_bf16_b13_c5 --block 13 --carry 5 --precision bf16 --bandwidth 64.0
cd ../..
python tools/dflash_tree_replay.py run_logs/dflash_topk_20261112/topk.pt --output research/dflash_tree_replay_20261112
```
