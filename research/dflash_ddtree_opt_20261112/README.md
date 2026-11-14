# DFlash + DDTree on Sphinx: full configuration table and optimisation — 2026-11-12 (NF4 acceptance added 2026-11-13)

**Question.** Across DFlash block size, tree rule, tree size and hardware basis, what is
the best DFlash + DDTree configuration on Sphinx? How far can software tuning push it,
and how does it compare with the best EAGLE-3 shape?

## What was run

| Step | Where | Cost |
|---|---|---|
| DFlash top-32 lists for blocks 5, 8, 10, 17 at every reference position of the E43 data (block 13 existed) | Modal A100, stage `future_topk_h16_9_7_4_20261112` | 402 s, ~$0.33 |
| Fidelity: the argmax chains reproduce E43's tuning numbers exactly (block 8: 3.312, block 10: 3.420; block 13 held-out: 3.567) | local | — |
| Policy search: 5 blocks × 5 tree rules × up to 17 tree sizes × 7 hardware bases, 5-fold cross-validated | `tools/dflash_tree_policies.py`, CPU | 36 s |
| Hypothetical **2× matrix-unit weight feed** (2 rows/cycle fill + 256 B bank port, env-gated compiler patch) at NF4 / 64 GB/s: target N = 1…128, DFlash drafter blocks 10 and 13, EAGLE-3 frontier/carry | local Voyager db08440, `runs_feed2/`, serial | 16 compiles |
| **NF4/INT6 acceptance**: quantized target writes its own greedy references and features for the 80 prompts; the quantized drafter makes top-32 lists for blocks 13 and 10 (`--quantize sphinx`, stage `future_sphinx_topk_20261113`) | Modal A100 | 2,007 s, ~$1.64 |
| **Template check**: DFlash (BF16 and NF4) and EAGLE-3 (BF16 and NF4, six shapes) on the 16 held-out prompts with EAGLE's default system prompt (`--future-prompt-format system` / `--prompt-format system`), oracle, 160 tokens | Modal A100, 4 runs in parallel | ~$0.95 |
| **Matched EAGLE-3**: oracle replay on the same 16 held-out prompts (user-only template, 160 tokens), depth 5 at 24–60 rows and depth 7 at 64 rows. NF4/INT6 run (`sphinx_mixed`, stage `eagle3_matched_heldout16_sphinx_20261113`) plus the missing BF16 depth-7 shape (stage `eagle3_matched_heldout16_20261112`) | Modal A100 | 459 s + 63 s, ~$0.43 |

**Protocol.** Acceptance comes from 80 MT-Bench first turns, up to 160 BF16 greedy
reference tokens each, scored by greedy oracle-feature replay (E43 protocol). Folds group
questions by `(qid % 10) // 2`; fold 1 is exactly E43's 16 held-out prompts. Anything
fitted (calibration tables, static trees, the per-round size λ) and every fixed tree size
or block is chosen on the four training folds and scored on the held-out fold. "80
prompts" is the pooled out-of-fold result. Costs are compiled Voyager numbers
(`research/dflash_cost_sweep_20261112`, plus `runs_feed2/` here).

## Main table

Speedup is against plain decoding at the same precision and bandwidth. "vs BF16 plain"
compares with BF16 plain decoding at the same bandwidth. **Both methods use the same
acceptance precision on each row:** measured NF4/INT6 for NF4 bases, BF16 otherwise.
The EAGLE-3 comparison uses identical prompts (the 16 held-out prompts, user-only
template, ≤160 tokens, oracle replay for both).

| basis | acceptance (both methods) | plain tok/s | chain, block 13 | best DFlash + DDTree (80 prompts) | tok/s | vs BF16 plain | DFlash, 16 held-out | best EAGLE-3, same 16 | DFlash lead |
|---|---|---:|---:|---|---:|---:|---:|---|---:|
| NF4, 64 GB/s | NF4/INT6 (measured) | 12.9 | 1.56x | **2.04x** (block 10, DDTree, 40/48 rows) | 26.3 | 6.88x | 2.09x | 1.93x (d5/K10, 40 rows) | +8% |
| NF4, 64 GB/s, 2x feed* | NF4/INT6 (measured) | 12.9 | 2.33x | **2.95x** (block 13, DDTree, 20 rows) | 38.0 | 9.95x | 2.99x | 2.74x (d5/K10, 30 rows) | +9% |
| NF4, 32 GB/s | NF4/INT6 (measured) | 6.8 | 2.62x | **3.31x** (block 13, DDTree, 20 rows) | 22.4 | 11.61x | 3.36x | 3.07x (d5/K10, 30 rows) | +9% |
| INT8, 64 GB/s | BF16 (borrowed) | 7.1 | 2.81x | **3.61x** (block 13, calibrated DDTree, 40 rows) | 25.7 | 6.72x | 3.60x | 3.44x (d5/K10, 40 rows) | +4% |
| INT8, 32 GB/s | BF16 (borrowed) | 3.7 | - | **3.67x** (block 13, calibrated DDTree, 32/40 rows) | 13.4 | 6.97x | 3.67x | 3.51x (d5/K10, 40 rows) | +5% |
| BF16, 64 GB/s | BF16 | 3.8 | 2.91x | **3.84x** (block 13, DDTree, 56 rows) | 14.7 | 3.84x | 3.85x | 3.68x (d5/K10, 60 rows) | +5% |
| BF16, 32 GB/s | BF16 | 1.9 | 2.97x | **3.89x** (block 13, calibrated DDTree, 48/56 rows) | 7.5 | 3.89x | 3.89x | 3.71x (d5/K10, 60 rows) | +5% |

\*Hypothetical hardware. Two tree sizes (e.g. "48/56") means different folds chose
different sizes. INT8 drafter compiles exist only for block 13. INT8 at 32 GB/s has no
compiled target below 16 rows, so its chain is unpriced. The EAGLE-3 column is the best of
its six measured shapes on each basis (depth 5 at 24–60 rows, depth 7 at 64 rows), picked
in-sample, which favours EAGLE-3. Its 24-row shape is priced only at 64 GB/s (no width-6
compile elsewhere). With BF16 acceptance on the NF4 bases, the leads are +4% (64 GB/s)
and +5% (32 GB/s, 2× feed).

## Findings

1. **Tuning the software is nearly exhausted at 2.14x NF4 / 64 GB/s** (BF16 acceptance;
   2.04x with measured NF4 acceptance, finding 7). Our first config
   (block 13, plain DDTree) is already within 0.5% of the best of 125 configurations.
   Block 10 (DFlash's training size) and block 13 tie. Block 17 is 1% worse, block 8 is 3%
   worse, and block 5 is 16% worse (it caps tree depth at 4).
2. **DDTree's raw drafter probabilities already rank branches well.** Calibrating them
   (depth, off-top-1 ancestors, confidence bin; isotonic; fitted out of fold) moves results
   ±0.5%. A per-round tree size picked by calibrated expected tokens minus Sphinx cost
   (Dinkelbach λ) also moves ±0.5%; it helps only at block 5. One fixed Medusa-style tree
   loses 8%, so choosing the tree per round matters, but how it is chosen does not.
3. **The tree is where the gain comes from:** +26–30% over the official chain on every
   basis.
4. **The hardware cost curve sets the result, and it shifts the optimal tree.** The
   1→2-row verify jump on today's NF4 basis caps speedup at ~2.1x. Remove it, either with
   32 GB/s (where that jump vanishes) or with a 2× weight feed, and the same drafter reaches
   3.1–3.5x, with the best tree shrinking from ~48 rows to ~24–28.
   - 2× feed: verification costs 83–96 ms for 2–32 rows instead of 132–143 ms. The array
     becomes the limit above ~40 rows. The DFlash pass drops from 27.9 to 21.7 ms.
   - The result is **39.8 tok/s at NF4, 10.4x BF16 plain**, the highest absolute
     throughput found.
5. **Against EAGLE-3 on identical prompts and precision, DFlash + DDTree leads everywhere:**
   +4–5% at BF16 and INT8, and **+8–9% at Sphinx NF4/INT6**. Three effects add up.
   - **Drafting cost:** one DFlash pass replaces 5–7 sequential EAGLE-3 passes; this
     matters most where verification is cheap (32 GB/s, 2× feed).
   - **Equal acceptance at BF16:** acceptance is about even, with EAGLE-3 ahead 1–3% from
     30 rows up.
   - **Robustness to quantization:** NF4/INT6 costs EAGLE-3 −5.5% to −8% of acceptance,
     against −2% to −4% for DFlash on these 16 prompts (table below).

   **The lead survives EAGLE's own prompt template** (next section). With the system
   prompt ("You are a helpful assistant."), EAGLE-3 gains 3–5% acceptance at BF16 and
   DFlash barely moves, so the BF16 lead narrows to +2–3% (3.90x vs 3.82x at 64 GB/s, a
   near-tie). At Sphinx NF4 DFlash still leads by +5–8%.
6. **INT8 is close to NF4 in absolute throughput** (25.7 vs 27.6 tok/s at 64 GB/s),
   because INT8 verification has no 1→2-row jump. INT8 should also keep acceptance closer
   to BF16, which would make it slightly *faster* than NF4 (25.7 vs 26.3 tok/s with NF4's
   measured acceptance), but INT8 acceptance is not measured yet.
7. **Sphinx NF4/INT6 costs DFlash 3–5% of acceptance** (`figD_acceptance_bf16_vs_nf4.png`):
   −3% to −5% for trees (13–128 rows) and −5.5% for the chain, blocks 10 and 13 alike. Each
   precision is scored against its own greedy output. The NF4 model writes different text
   (0/80 answers identical to BF16; median shared prefix 2 tokens), but coherent. The
   rankings do not change; speedups drop ~4.5%, e.g. 2.14x → **2.04x** at NF4 / 64 GB/s
   and 3.09x → **2.95x** with 2× feed (38.0 tok/s, ~10x BF16 plain).

### Template check: both methods under both chat templates (16 held-out prompts)

`compare_templates.py` → `template_comparison.json`, `figE_templates.png`. Both methods
are oracle replays against their own target's references (≤160 tokens), and each
method's best shape per basis is picked in-sample on the 16 prompts. Prompt ids are
identical across methods (16/16, both templates). References are token-identical between
the two software stacks for 8/16 prompts at BF16 and **16/16 at NF4** with the system
prompt.

| template | acceptance | basis | best DFlash + DDTree | best EAGLE-3 | DFlash lead |
|---|---|---|---|---|---:|
| user-only | BF16 | BF16, 64 GB/s | 3.87x (block 10, 56 rows) | 3.68x (d5/K10, 60 rows) | +5% |
| user-only | BF16 | BF16, 32 GB/s | 3.92x (block 10, 56 rows) | 3.71x (d5/K10, 60 rows) | +6% |
| user-only | NF4 | NF4, 64 GB/s | 2.09x (block 10, 40 rows) | 1.93x (d5/K10, 40 rows) | +8% |
| user-only | NF4 | NF4, 32 GB/s | 3.37x (block 10, 24 rows) | 3.07x (d5/K10, 30 rows) | +10% |
| user-only | NF4 | NF4, 64 GB/s, 2x feed* | 3.01x (block 10, 28 rows) | 2.74x (d5/K10, 30 rows) | +10% |
| system prompt | BF16 | BF16, 64 GB/s | 3.90x (block 10, 56 rows) | 3.82x (d7/K10, 64 rows) | +2% |
| system prompt | BF16 | BF16, 32 GB/s | 3.95x (block 10, 56 rows) | 3.83x (d5/K10, 40 rows) | +3% |
| system prompt | NF4 | NF4, 64 GB/s | 2.00x (block 10, 28 rows) | 1.90x (d5/K10, 50 rows) | +5% |
| system prompt | NF4 | NF4, 32 GB/s | 3.26x (block 10, 28 rows) | 3.03x (d5/K10, 30 rows) | +8% |
| system prompt | NF4 | NF4, 64 GB/s, 2x feed* | 2.92x (block 10, 28 rows) | 2.70x (d5/K10, 30 rows) | +8% |

Tokens per round at fixed shapes:

| template | acceptance | DFlash DDTree block 13: 24 / 32 / 64 rows | EAGLE-3 d5 24 / d5 30 / d5 60 / d7 64 |
|---|---|---|---|
| user-only | BF16 | 4.548 / 4.628 / 4.990 | 4.531 / 4.692 / 5.062 / 5.412 |
| user-only | NF4 | 4.425 / 4.499 / 4.769 | 4.283 / 4.398 / 4.665 / 5.049 |
| system prompt | BF16 | 4.544 / 4.686 / 5.022 | 4.756 / 4.872 / 5.193 / 5.659 |
| system prompt | NF4 | 4.225 / 4.320 / 4.584 | 4.216 / 4.338 / 4.634 / 4.951 |

At fixed shape, EAGLE-3 out-accepts DFlash (it drafts 5–7 times per round). DFlash wins on
Sphinx because one pass costs less than EAGLE-3's sequential passes. That edge is
largest where verification is cheap, and at NF4, where EAGLE-3 loses acceptance faster.

### Acceptance loss from Sphinx NF4/INT6 (16 held-out prompts, tokens per round)

Each model is scored against its own quantized target's greedy output (EAGLE-3:
`sphinx_mixed` oracle; DFlash: `--quantize sphinx`, same quantization kinds).

| method, shape | BF16 | NF4/INT6 | change |
|---|---:|---:|---:|
| EAGLE-3 d5/K6, 24 rows | 4.531 | 4.283 | −5.5% |
| EAGLE-3 d5/K10, 30 rows | 4.692 | 4.398 | −6.3% |
| EAGLE-3 d5/K10, 40 rows | 4.853 | 4.566 | −5.9% |
| EAGLE-3 d5/K10, 60 rows | 5.062 | 4.665 | −7.8% |
| EAGLE-3 d7/K10, 64 rows | 5.412 | 5.049 | −6.7% |
| DFlash + DDTree, block 13, 24 rows | 4.548 | 4.425 | −2.7% |
| DFlash + DDTree, block 13, 32 rows | 4.628 | 4.499 | −2.8% |
| DFlash + DDTree, block 13, 64 rows | 4.990 | 4.769 | −4.4% |
| DFlash + DDTree, block 10, 32 rows | 4.690 | 4.547 | −3.1% |

### Tree rules (80-prompt cross-validated speedup, BF16 acceptance)

| basis | block | chain | DDTree | calibrated | static | per-round size |
|---|---:|---:|---:|---:|---:|---:|
| NF4, 64 GB/s | 10 | 1.670x | 2.136x | 2.139x | 1.968x | 2.137x |
| NF4, 64 GB/s | 13 | 1.653x | 2.132x | 2.141x | 1.953x | 2.135x |
| NF4, 64 GB/s, 2x feed* | 10 | 2.508x | 3.086x | 3.088x | 2.826x | 3.087x |
| NF4, 64 GB/s, 2x feed* | 13 | 2.467x | 3.082x | 3.071x | 2.798x | 3.076x |
| NF4, 32 GB/s | 10 | 2.823x | 3.433x | 3.453x | 3.151x | 3.450x |
| NF4, 32 GB/s | 13 | 2.773x | 3.451x | 3.441x | 3.118x | 3.420x |
| BF16, 64 GB/s | 10 | 2.939x | 3.821x | 3.808x | 3.540x | 3.823x |
| BF16, 64 GB/s | 13 | 2.915x | 3.836x | 3.832x | 3.511x | 3.817x |

### Acceptance by block (DDTree, tokens per round, 80 prompts)

| block | chain | 8 rows | 16 | 24 | 32 | 64 | 128 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 3.05 | 3.48 | 3.78 | 3.89 | 3.96 | 4.13 | 4.24 |
| 8 | 3.41 | 3.77 | 4.22 | 4.41 | 4.52 | 4.81 | 5.05 |
| 10 | 3.49 | 3.78 | 4.31 | 4.52 | 4.67 | 4.93 | 5.19 |
| 13 | 3.49 | 3.77 | 4.31 | 4.54 | 4.64 | 4.97 | 5.24 |
| 17 | 3.45 | 3.74 | 4.26 | 4.48 | 4.61 | 4.92 | 5.19 |

### Tried and dropped: frequent-token drafting vocabulary (FR-Spec style)

The DFlash pass spends 8.2 of its 27.9 ms (NF4) on the borrowed 128k lm_head. Drafting
over the lowest token ids instead (a frequency proxy, since Llama-3 ids follow BPE merge
order; `--vocab-cap`) leaves 7.6% of reference tokens out at 32k and 2.8% at 64k.
Acceptance falls 11–14% at 32k, more than the at most ~4% of round time the smaller head
could save. A real corpus frequency table (FR-Spec) was not tried.

## Limits

- **Quantized acceptance is fake-quant.** It follows `tools/eagle3_quantization.py`
  (`sphinx_mixed` kinds) with floating KV, no KIVI, and sequential single-row
  references. Shared INT6 scales across verify rows are not modelled. INT8 rows still
  borrow BF16 acceptance. The two methods' quantized references come from different
  software stacks (EAGLE's Llama code vs Hugging Face eager), so like the BF16 case they are
  near-matched, not token-identical.
- **Prompt template:** both templates are measured on the 16 held-out prompts. The
  80-prompt cross-validated table uses the user-only template only.
- **Oracle-feature replay.** Not live decoding; tree-attention numerics, controller /
  tree-building time and KV gather are not modelled.
- **Small sample.** 80 prompts, 11,523 tokens, first turns only, ≤160 tokens.
- **The 2× feed is a hypothetical design point,** priced by an env-gated patch to the
  pinned compiler (not RTL-calibrated). Weights are seeded random (cost only).
- **The EAGLE-3 depth-7 acceptance comes from a different run** (default chat template),
  so it is near-matched rather than identical.

## Files

- `policies.json`: every acceptance curve, priced curve, cross-validated pick and
  per-round-size result.
- `table.csv`: one row per (basis, block, rule) with the cross-validated tree size.
- `eagle3_reference.csv`: every priced EAGLE-3 shape per basis.
- `figA_acceptance_by_block.png`, `figB_speedup_by_basis.png` (NF4 panels use NF4 acceptance),
  `figC_ladder.png` (BF16 acceptance for both methods), `figD_acceptance_bf16_vs_nf4.png`.
- `nf4_acceptance/policies.json`: the same search on the NF4/INT6 lists (blocks 10, 13).
  `table.csv` uses it for NF4 bases; `table_bf16_acceptance.csv` keeps the all-BF16 view.
- `template_comparison.json`, `figE_templates.png`, `compare_templates.py`: both templates.
  Inputs: `run_logs/dflash_topk_system16_20261113/`, `run_logs/dflash_topk_sphinx_system16_20261113/`,
  `run_logs/eagle3_matched_heldout16_system_20261113/`, `run_logs/eagle3_matched_heldout16_sphinx_system_20261113/`.
- `eagle3_reference.csv`: every priced EAGLE-3 shape per basis, BF16 and NF4 acceptance.
  EAGLE-3 result JSONs: `run_logs/eagle3_matched_heldout16_20261112/` (BF16, now incl.
  depth 7) and `run_logs/eagle3_matched_heldout16_sphinx_20261113/` (NF4/INT6).
- Raw lists: `run_logs/dflash_topk_sphinx_20261113/topk.pt` (also on the results volume;
  quantized references in data stage `future_data_sphinx_20261113`).
- Tools: `tools/dflash_tree_policies.py` (+ `tools/test_dflash_tree_policies.py`),
  `summarize.py` (this folder).
- Compile script change: `profile_dflash_drafter.py --draft-vocab`.
- Launcher change: `--topk-horizons` passes through `scripts/run_eagle3_search_on_modal.py`.

## Reproduce

```bash
# top-k lists (GPU; ~7 min A100)
MODAL_PROFILE=ryan10035869 MODAL_ENVIRONMENT=main modal run scripts/run_eagle3_search_on_modal.py \
  --stage <fresh_stage> --future-phase topk --data-stage future_data_20261005 --topk-horizons 16,9,7,4
# 2x-feed compiles (local, one at a time, ~1 min each)
cd research/fig2_sphinx_calibrated_20261103
for n in 1 2 4 8 16 24 32 40 48 64 96 128; do
  VOYAGER_SA_FILL_ROWS_PER_CYCLE=2 python -B profile_target.py --compiler-root ../../scratch/voyager-compiler-main \
    --threads 1 --output runs_feed2/target_nf4_n${n}_r256 --kind target --tokens $n --precision nf4 \
    --bandwidth 64.0 --layers 1 --bank-width 256 --extra-compiler-flag=--residual_length=256
done
for b in 13 10; do
  VOYAGER_SA_FILL_ROWS_PER_CYCLE=2 python -B profile_dflash_drafter.py --compiler-root ../../scratch/voyager-compiler-main \
    --threads 1 --output runs_feed2/dflash_block_nf4_b${b}_c5 --block $b --carry 5 --precision nf4 \
    --bandwidth 64.0 --bank-width 256
done
VOYAGER_SA_FILL_ROWS_PER_CYCLE=2 python -B profile_eagle3_drafter.py --compiler-root ../../scratch/voyager-compiler-main \
  --threads 1 --output runs_feed2/eagle_frontier_nf4_w10 --mode frontier --width 10 --precision nf4 --bandwidth 64.0 --bank-width 256
VOYAGER_SA_FILL_ROWS_PER_CYCLE=2 python -B profile_eagle3_drafter.py --compiler-root ../../scratch/voyager-compiler-main \
  --threads 1 --output runs_feed2/eagle_carry_nf4_w4 --mode carry --width 4 --precision nf4 --bandwidth 64.0 --bank-width 256
cd ../..
python tools/dflash_tree_policies.py --output research/dflash_ddtree_opt_20261112
# NF4/INT6 acceptance (GPU; ~34 min A100): quantized references + top-k, then the same search
MODAL_PROFILE=ryan10035869 MODAL_ENVIRONMENT=main modal run scripts/run_eagle3_search_on_modal.py \
  --stage <stage> --future-phase prepare_topk --data-stage <fresh_data_stage> --max-tokens 160 \
  --topk-horizons 12,9 --quantize sphinx --timeout-seconds 3600
python tools/dflash_tree_policies.py --topk run_logs/dflash_topk_sphinx_20261113/topk.pt \
  --output research/dflash_ddtree_opt_20261112/nf4_acceptance
# matched EAGLE-3 (GPU; ~8 min A100 for NF4); configs file lists the six shapes
MODAL_PROFILE=ryan10035869 MODAL_ENVIRONMENT=main modal run scripts/run_eagle3_search_on_modal.py \
  --stage <stage> --question-ids 82,83,92,93,102,103,112,113,122,123,132,133,142,143,152,153 --max-tokens 160 \
  --configs-file research/dflash_ddtree_opt_20261112/eagle3_matched_configs.json --oracle \
  --precision sphinx_mixed --prompt-format user_only
# system-prompt template: add --future-prompt-format system --future-question-ids <16 ids> to the DFlash
# prepare_topk run, and --prompt-format system to the EAGLE-3 runs
python research/dflash_ddtree_opt_20261112/summarize.py
python research/dflash_ddtree_opt_20261112/compare_templates.py
```
