# tools/ — which scripts are live

Written 2026-11-30. "Live" means used by the November studies in `research/`. Grouped by
the month each file was last changed (`git log`). Older groups are kept because saved
results cite them; they are not maintained.

## Live (November 2026)

| Script | What it does |
|---|---|
| `sd_targets.py` | Registry of targets and drafters (Llama-3.1-8B-Instruct, Qwen3-8B) for the tools below. |
| `eagle3_search.py` | EAGLE-3 acceptance runs with the pinned official model (runs on Modal). |
| `eagle3_quantization.py` | Fake quantization (NF4/INT6) for the official EAGLE runtime. |
| `eagle3_tree_replay.py` | Rebuilds full EAGLE-3 draft trees on CPU from saved features, at any size, depth or width. |
| `summarize_eagle3_search.py` | Prices EAGLE-3 round traces with compiled costs. |
| `future_feature_probe.py` | DFlash feature and top-k extraction; also the forecasting experiments. |
| `dflash_tree_replay.py` | Offline DDTree replay of DFlash trees from saved top-k lists. |
| `dflash_tree_policies.py` | DFlash + DDTree policy search across block, tree rule, tree size and hardware basis. |
| `judge_typical_turn1.py` | MT-Bench quality judging for typical-acceptance runs. |
| `test_sd_targets.py`, `test_dflash_tree_replay.py`, `test_dflash_tree_policies.py` | CPU-only checks, no downloads. |

Related scripts outside this folder:

- `scripts/run_eagle3_search_on_modal.py`, `scripts/vllm_harness.py`, `scripts/sglang_tree_harness.py`: Modal harnesses.
- `research/fig2_sphinx_calibrated_20261103/campaign.py`: Voyager compiles on the calibrated compiler.
- `research/sd_sensitivity_20261128/pool_replay.py`: re-scores any tree size or width from saved pools in seconds.
- `research/outline_20261116/make_figures.py`: rebuilds the summary figures from saved results.

## October 2026: spare-row and forecasting pilots (negative results)

`spare_rows_search.py`, `shared_backbone_probe.py`, `eagle3_early_stop.py` and their tests.

## September 2026: chain SD search, research probes (old compiler snapshot)

- `standard_sd_*.py`, `summarize_standard_sd_search.py`, `prepare_standard_sd_tree_costs.py`: chain SD policy and tree search.
- `research_*.py`, `report_*.py`, `render_*.py`: the September 23 probes and their reports.
- `profile_*.py`, `check_*.py`, `run_standard_sd_cost_sweep.py`, `run_eagle3_cost_sweep.py`: costing and checks on the September snapshot.
- `summarize_llama2*.py`, `summarize_llama31*.py`, `summarize_qwama_k_sweep.py`: draft-model breadth screens.
- `run_*_mtbench.py`, `run_quantized_*.py`: MT-Bench runners for chain SD, Medusa and n-gram decoding.
- `account_standard_sd_spend.py`, `analyze_sd_output_position.py`, `plot_quant_sd_interaction.py`: one-off analyses.

## August 2026 and earlier: Vicuna-7B, Medusa, EAGLE-1

Everything not listed above, including `voyager_*.py`, `summarize_voyager_*.py`,
`run_voyager_*.py`, `plot_*.py`, `run_official_*.py`, `run_llama_assisted_*.py`,
`run_eagle_mtbench.py`, `run_local_medusa.py`, `smoke_*.py`, `export_component_log.py`
and `compare_hf_vs_stripped_assisted_steps.py`.

`voyager_common.py` holds the August hardware defaults (64-lane vector fallback, 2.5 MiB
scratchpad). Do not use it for new compiles; use `campaign.py` above.
