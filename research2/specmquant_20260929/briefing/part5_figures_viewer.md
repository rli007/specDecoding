## Part 5 — Figures and trace viewer

Each figure is provided as SVG for editing, PDF for slides/publication, and PNG for quick viewing. Captions identify source fields. The figures describe the saved target schedules and do not include drafter work.

### A. Per-category latency for all seven schedules

![Per-category target latency](a_category_time.svg)

[SVG](a_category_time.svg) · [PDF](a_category_time.pdf) · [PNG](a_category_time.png). Source: `analysis.json[name].components_ms`. FFN and projection growth dominates the NF4 transition to multirow verification; attention/softmax becomes more visible as N grows. This is elapsed kernel-span attribution, so stacked categories add to total latency.

### B. Per-kernel utilization

![Kernel utilization heatmap](b_utilization.svg)

[SVG](b_utilization.svg) · [PDF](b_utilization.pdf) · [PNG](b_utilization.png). Source: `operations[].ideal_cycles × count / total_compute_cycles`, aggregated over the semantic kernel's compute variants. NF4/BF16 at N1/N7/N60 are shown. “Copy” has no arithmetic denominator; a dash means the kernel is absent. The exhaustive per-op values and units remain in [Part 2's supplement](part2_all_kernels.md). MU and MVU percentages use different peak-throughput denominators.

### C. Elapsed and busy time

![Resource busy time](c_resource_busy.svg)

[SVG](c_resource_busy.svg) · [PDF](c_resource_busy.pdf) · [PNG](c_resource_busy.png). Source: folded event unions in `operations.json:records,skips`, extrapolated with the decoder-block factors. Compute union and DRAM busy overlap. MU and MVU reservations overlap too, especially for fused kernels. None of those bars should be added together.

### D. Gate-projection chunk overlap

![Gate-projection timeline comparison](d_gate_timeline.svg)

[SVG](d_gate_timeline.svg) · [PDF](d_gate_timeline.pdf) · [PNG](d_gate_timeline.png). Three recurring chunk intervals are drawn for each run, starting at its fourth compute chunk. They show MVU waiting on DRAM at NF4 N1, DRAM waiting on MU ingestion at NF4 N7, and MU waiting on BF16 loads. Each panel has its own cycle scale; the BF16 chunk contains fewer weights. Sources: gate-kernel `records.{start,end,resource,bytes,category}` plus `skips.{template,repeats,shift}`.

### E. Open the self-contained trace viewer

Open **[trace_viewer.html](trace_viewer.html)** in Chrome, Edge, or another modern desktop browser. Double-clicking the file is enough; no server, installation, internet connection, or separate JSON download is needed. The original seven Perfetto exports and their companion fold metadata are embedded.

1. Choose a schedule; the default is NF4 N7.
2. Click **Gate chunk loop** or choose any kernel to focus it.
3. Toggle **Expand folded iterations** to compare original Control fold bars with reconstructed events on MU, MVU and DRAM.
4. Drag to pan, scroll to zoom, or use the buttons. Hover bars for bytes, direction, cycles, kernel category, original event ID, and reconstructed-repeat provenance.
5. Read per-unit idle/busy figures for the current time window. Open **Whole-target occupancy and source details** for the layer-extrapolated totals.

The timeline remains the **actual one-layer probe**, including setup/head once. It is not silently stretched into a 32-layer trace. The full-model totals are displayed separately. Idle calculations always include folded work, even when drawing the compact original view. Control waits and folded bars do not themselves represent a physical execution unit.

Validation: every original Perfetto event was checked against the matching operation record; expanded interval unions match the saved compute/DRAM/any totals; every kernel's expanded read/write bytes match its summary; all full-target factors match `analysis.json`. The local headless-browser check passed schedule switching, fold toggle, idle invariance, kernel focus, zoom, pan, reset, and hover checks. See [validation.json](validation.json) and [viewer preview](viewer_preview.png).
