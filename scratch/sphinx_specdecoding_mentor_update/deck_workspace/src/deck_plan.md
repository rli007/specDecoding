# Deck plan: Sphinx speculative decoding mentor update

## Orientation

- Request class: full deck
- Audience: technical mentor; live review with questions
- Decision to unlock: which decoding path is most promising on Sphinx, and what must be validated next
- Content maturity: technical/educational
- Audience posture: coworker/operator
- Emotional register: trustworthy, curious, precise
- Format promise: a compact lab-update deck where every number exposes its evidence level
- Anti-format: no generic KPI dashboard, no repeated prose cards, no unlabeled projections, no invented Llama results
- Mode: work/structured with source-deck visual continuity
- Density: medium; 11 main slides plus one reference appendix

## Narrative

- Thesis: Quantization is the largest modeled latency lever; Medusa adds throughput on top, but its best tree width shifts downward after quantization and the present comparison still has important scope/modeling caveats.
- Arc: frame the four comparisons -> anchor the hardware -> show how Voyager constructs time -> present latency and throughput -> explain the node-width knee -> add standard speculative decoding evidence -> recommend a validation sequence.
- Audience shift: from “these are benchmark timings” to “these are a stack of measured acceptance plus compiler-modeled/extrapolated latency, useful for ranking experiments but not yet silicon truth.”

## Design brief

- Visual mode: serious technical report, adapted from the Sphinx source deck
- Palette source: source PDF cover plus semantic data colors
- Palette tokens:
  - canvas: `#F7F3ED`
  - primary text: `#261C1A`
  - secondary text: `#6E625E`
  - Sphinx/source red: `#981918`
  - deep red: `#641112`
  - quantized teal: `#1D7A78`
  - BF16 terracotta: `#C75A43`
  - measured gold: `#D6A53A`
  - projected violet: `#6C5AA7`
  - quiet rule: `#D8CFC5`
- Contrast: dark type / warm canvas high; white / source red high; teal / terracotta high enough for charts and direct labels.
- Type cast: Georgia for display/headlines; Helvetica Neue for body/labels; Menlo for code/equations and evidence tags.
- Type narrative: source-deck editorial authority in titles; modern technical clarity in evidence; compact monospace labels make evidence provenance visible.
- Surface strategy: open typography and large evidence objects; native charts/tables; architecture image as a contained evidence asset.
- Box policy: no prose cards. Exceptions only for native chart/table plot surfaces and a compact experiment-matrix artifact.
- Structure: stable 90 px margins, title rail, evidence field, 55 px source/footer rail; red vertical rule as continuity motif; no navigation widgets.
- Breathing rhythm: sparse cover and recommendation slide; denser evidence slides alternate with visual explanation slides.

## Title page design gate

- Concept: premium report cover derived from the Sphinx red field, centered on one claim: “Quantization sets the floor; speculation uses the slack.”
- Archetype: monumental statement / technical report cover
- Dominant element: oversized two-line title and a single diagonal throughput trace
- Rejected cliches: dashboard opener, metric strip, card grid, generic dark gradient
- Negative space: right third remains quiet; source-red band owns the left two-thirds
- Prompt specificity test: the title, Sphinx red, tree-node trace, and evidence tags would not work after swapping in an unrelated accelerator topic.

## Data-object plan

- Slide 6: native grouped columns for step latency across four configurations.
- Slide 7: native line chart for acceptance-adjusted tokens/s across sampled node counts.
- Slide 8: native two-axis-or-annotated line treatment for step latency and tokens/s versus tree nodes; if combo support is unstable, use one native line chart plus open metric annotations.
- Slide 9: native authored comparison table for Llama standard speculative decoding, or a clearly labeled blocker state.
- Slide 12: authored reference table with evidence tiers and assumptions.
- Styling: BF16 terracotta, quantized teal, baseline neutral, projected violet; direct labels, quiet gridlines, no stock Office legend styling.

## Slide briefs

1. **Where the speedup is coming from** — cover. One claim, one trace, no data cluster.
2. **The experiment is four paths, not one number** — 2x2 experiment matrix as a real comparison artifact; evidence tags state measured/model/extrapolated/projected.
3. **Sphinx rewards width—until movement catches up** — accelerator architecture image plus six hardware labels.
4. **Voyager turns a graph into a resource-constrained clock** — editable pipeline/data-flow diagram.
5. **A latency estimate is a sum of scheduled intervals** — one worked BF16 and one quantized arithmetic example; scope mismatch called out.
6. **Quantization is the largest modeled latency lever** — grouped columns for BF16/quantized normal and Medusa N=32; headline 2.97x baseline reduction.
7. **Medusa pays only when acceptance outruns step cost** — tokens/s chart; N=32 quantized and N=64 BF16 highlighted.
8. **The quantized tree has a knee near N=32–64** — node sweep; N=1 GEMV versus N>1 GEMM and N>=96 cost jump explained.
9. **Standard speculative decoding: Llama target + draft** — populate from sibling handoff; if blocked, state exact blocker and runnable configuration.
10. **Most promising: quantized baseline first, then a narrower tree** — prioritized recommendation with open typography and small evidence strip.
11. **What these numbers do—and do not—claim** — layered caveats by evidence tier, including missing/misclassified KV traffic and omitted dynamic costs.
12. **Next experiments that convert projection into evidence** — ordered validation path; appendix footer includes artifact/source paths.

## Asset inventory

- `sphinx_cover.png`: first page of source PDF; palette/style reference only, not embedded as a full slide.
- `obj47_2046x1001.jpg`: source-deck slide-7 Sphinx accelerator block diagram; slide 3, contain; factual architecture evidence.
- `obj53_863x332.jpg`: source-deck NF4/codebook normal-distribution diagram; slides 3/6 as a small cropped evidence detail if legible; contain.
- `obj206_872x476.jpg`: source-deck K/V cache distribution figure; caveat/next-step slide; contain.
- No generated imagery. Technical content is carried by source figures plus native editable charts/diagrams.

