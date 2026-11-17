# DFlash, DDTree, EAGLE-3 greedy and typical: acceptance, cost and speedup by basis — 2026-11-13

`make_figures.py` reads saved artifacts only and writes five figures plus
`sphinx_numbers.csv` (every priced Sphinx candidate; `chosen` marks the plotted one).

| figure | shows |
|---|---|
| `fig1_accepted_tokens_per_step.png` | tokens per step vs verify rows, BF16 and NF4/INT6 acceptance |
| `fig2_cost_per_step_by_part.png` | per-step cost by part (verify, drafter parts) on 7 bases, each method at its fastest shape |
| `fig3_speedup_by_basis.png` | speedup and tokens/s on the 7 bases |
| `fig4_vllm_throughput_speedup.png` | vLLM GPU decode tok/s and speedup, BF16 / FP8 / INT8 / NVFP4 targets |
| `fig5_vllm_acceptance.png` | vLLM tokens per step and acceptance by draft position |

## Sphinx

* **Questions:** the 16 held-out MT-Bench first turns (qid x2, x3), first 160 tokens.
* **Acceptance:** DFlash block 13 chain and DDTree, and EAGLE-3 greedy (depth 5 at 24-60
  rows, depth 7 at 64 rows), come from oracle replay with the user-only prompt
  (`../dflash_ddtree_opt_20261112`). NF4 bases use measured NF4/INT6 acceptance; INT8
  bases reuse BF16.
* **EAGLE-3 typical** (T=0.7, eps=0.09, alpha=0.3; shapes N32 D7 K4 and N64 D7 K10) uses
  the live A100 BF16 runs with EAGLE's system prompt, cut to 160 tokens on the same 16
  questions. Its same-run greedy control at N64 D7 is 5.72 tokens per step. On NF4 bases,
  typical acceptance is estimated: the BF16 value times the NF4/BF16 typical ratio measured
  live on 16 other questions (x7, x8): 0.925 at N32, 0.940 at N64.
* **Cost:** Voyager db08440, 64x64 array, 1024-token prefix.
  * DFlash step = target(N) + one drafter pass (layers + lm_head/log-softmax).
  * EAGLE-3 step = target(N) + depth x frontier(width) + carry. A width-4 step without its
    own compile is priced at width 10 (<= 0.5% of a step).
* **Bases:** BF16 and INT8 at 64 and 32 GB/s, NF4 at 64 and 32 GB/s, and NF4 at 64 GB/s
  with a hypothetical 2x matrix-unit weight feed.

Best speedup per method (fastest shape on that basis, in-sample on the 16 prompts):

| basis | DFlash chain | DFlash + DDTree | EAGLE-3 greedy | EAGLE-3 typical (lossy) |
|---|---:|---:|---:|---:|
| BF16, 64 GB/s | 2.98x | 3.85x (56 rows) | 3.68x (d5, 60) | 4.59x (d7, 64) |
| BF16, 32 GB/s | 3.04x | 3.90x (56) | 3.71x (d5, 60) | 4.60x (d7, 64) |
| INT8, 64 GB/s | 2.87x | 3.59x (56) | 3.44x (d5, 40) | 4.29x (d7, 64) |
| INT8, 32 GB/s | - | 3.66x (28) | 3.51x (d5, 40) | 4.34x (d7, 64) |
| NF4, 64 GB/s | 1.59x | 2.06x (40) | 1.93x (d5, 40) | ~2.42x (d7, 64) |
| NF4, 32 GB/s | 2.67x | 3.36x (24) | 3.07x (d5, 30) | ~3.73x (d7/K4, 32) |
| NF4, 64 GB/s, 2x feed | 2.38x | 3.00x (24) | 2.74x (d5, 30) | ~3.29x (d7/K4, 32) |

## vLLM (measured on a GPU)

`run_logs/vllm/sweep_20261113-101823` (gitignored; copies on the `specdecoding-results`
volume under `vllm/`).
* **Setup:** vLLM 0.33.0 on one RTX PRO 6000, 5 MT-Bench questions x 256 tokens, greedy,
  batch 1. The JSONs record "L4", a stale default label; the run notes and the SM120 INT8
  error identify the GPU.
* **Targets:** RedHatAI FP8, W8A8 INT8 and NVFP4 checkpoints; every drafter is BF16.
* **Methods:** EAGLE-3 k=5, DFlash k=9 and standard SD with Llama-3.2-1B-Instruct k=5, all
  chains (vLLM has no tree option).
* **INT8 confound:** INT8 uses Triton linear kernels for every model, so the INT8 SD
  number is confounded.

## Limits

* **Not live:** oracle replay; controller, tree building and KV gather not costed;
  fake-quant NF4.
* **Templates differ:** typical uses a different prompt template from the greedy rows, and
  is lossy and unjudged.
* **Hypothetical hardware:** the 2x feed basis is a design point, not Sphinx.
* **Small samples:** 16 prompts (Sphinx), 5 questions (vLLM).
