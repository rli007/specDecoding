# REU Poster — Speculative Decoding on Sphinx

First draft generated 2026-08-25 from the REU presentation + repo results.
Template: [Stanford-LaTeX-Poster-Template](https://github.com/RylanSchaeffer/Stanford-LaTeX-Poster-Template)
(Gemini beamerposter theme, Stanford colors).

## How to compile

The theme needs XeLaTeX + the Raleway/Lato fonts (not on this laptop — no TeX
install at all), so use Overleaf:

1. Zip this `poster/` directory and upload it to Overleaf (New Project →
   Upload Project), or push it as a git-backed Overleaf project.
2. Menu → Settings → **Compiler → XeLaTeX** (it will not build with pdfLaTeX).
3. Main document: `main.tex`.

## Size and printing

- Sized **36 × 30 in landscape** (91.44 × 76.2 cm).
- If a column runs off the bottom: lower `scale=0.9` in the `beamerposter`
  line (e.g. to 0.8), shrink a figure width, or delete the compact ISSCC
  table at the end of column 3. If there's leftover whitespace instead,
  raise the scale.
- Print at Lathrop tech lounge (submit ≥3 business days ahead) or FedEx.

## Figure provenance

| File | Source | On poster? |
|---|---|---|
| `figures/sphinx_arch.png` | extracted from REU presentation slide 2 (group's Sphinx deck) | col 1 top |
| `figures/spec_decode_draft_verify.png` | extracted from slide 2 — third-party SD illustration | col 1 bottom |
| `figures/medusa_tree_mask.png` | extracted from slide 3 — from the Medusa paper/blog (cited) | col 2 top |
| `figures/medusa_latency_breakdown_fragment.tex` | converted from `docs/plots/latency_breakdowns/` | col 2 bottom |
| `figures/standard_sd_latency_breakdown_fragment.tex` | converted from `docs/plots/latency_breakdowns/` (bars widened to 30pt) | col 2 bottom |
| `figures/overall_acceptance_runtime_comparison_fragment.tex` | converted from `docs/plots/latency_breakdowns/` | col 3 top |
| `figures/output_fidelity_fragment.tex` | converted from `docs/plots/latency_breakdowns/` | commented out (col 3) |
| `figures/leaderboard.png`, `figures/free_tokens_knee.png` | `docs/plots/lightning_talk/` | unused, kept for swapping |
| `figures/medusa1_accepted_tokens_vs_n_fragment.tex` | converted from `docs/plots/latency_breakdowns/` | unused, kept for swapping |

The `*_fragment.tex` files are the repo's standalone PGFPlots figures with the
preamble stripped and **every cm/pt dimension doubled**, so their proportions
survive beamerposter's ~2x larger fonts; the poster then `\resizebox`es them
to column width. If you regenerate the source plots
(`tools/generate_latency_breakdown_plots.py`), redo that conversion.
The ISSCC-style comparison table source is `docs/plots/isscc_sd_comparison_table.tex`.

## Numbers on the poster

All from `voyager_out/followups_steps1_3_ctx512_20260816/summary.md` and
`docs/plots/latency_breakdowns/headline_leaderboard.tex` (Voyager scheduled
cycles, ctx 512, measured greedy MT-Bench acceptance). Caveats worth keeping
in mind when presenting: projections not silicon, controller/KV-gather costs
excluded, quantized rows reuse FP16 acceptance.

## TODO before printing

- [ ] Confirm email `ryanli18@stanford.edu` (guessed from presentation filename).
- [ ] Die area: hardware doc says 2 mm² (slide 42); `isscc_sd_comparison_table.tex`
      says 4 mm² — reconcile before anyone asks at the poster session.
- [ ] Decide whether the compact ISSCC table stays (column 3, bottom).
- [ ] Check `yu2025voyager` author list in `poster.bib` ("Yu, Jeffrey and others" placeholder).
