# Meeting figures, 2026-12-04

Figures for the Dec 4 meeting, drawn from saved result files by `plots.py` (nothing typed in by hand).
Basis unless a figure says otherwise: Llama-3.1-8B-Instruct, DFlash + DDTree, NF4 weights with 16-level
linear inputs, 32 GB/s, 64x64 array, Voyager `db08440`, 1,024-token prefix. Speed is a compiler projection;
acceptance is oracle replay unless marked measured.

| Figure | What it shows | Source |
|---|---|---|
| `fig1_round_anatomy.png` | Where a 194.8 ms round goes, by kernel class | `research/attention_slots_20261201` |
| `fig2_rows_cheap_but_wasted.png` | Rows are cheap to verify, but DDTree wastes them; path-conditioned ceilings | `lab/price.py`, `research/make_rows_pay_20261130`, `research/conditional_blocks_20261201` |
| `fig3_ffn_token_vs_pass.png` | One token needs half of each FFN; a pass of twelve needs nearly all | `research/weight_sparse_verify_20261201` |
| `fig4_priced_results.png` | Every lossless idea priced so far | the Dec 1 research folders and `research/make_rows_pay_20261130` |
| `fig5_cache_slots.png` | Pass cost against cache slots walked | `research/attention_slots_20261201` |

Earlier figures worth showing alongside: `research/sd_sensitivity_20261128/fig1_response_curves.png` (knob
sensitivity) and `research/layer_contribution_20261130/contributions.png` (when the final token becomes
readable, and which layer changes the output most). The November 16 outline figures carry older framing
(for example "speedups do not multiply", which the balanced 32 GB/s results supersede); check CLAIMS.md
before reusing them.

```bash
python deliverables/meeting_20261204/plots.py
```
