# Voyager / Sphinx target briefing

For the short version, read [roofline_progress_summary.md](roofline_progress_summary.md): what the roofline analysis established stage by stage (July to October), the bottlenecks, the unconfirmed assumptions, and the candidate solutions, each with pointers to data and code.

For the full source-level walk-through, start with [briefing.html](briefing.html), or read [briefing.md](briefing.md). The six parts follow the requested order. [Every-kernel rankings](part2_all_kernels.html) supplement Part 2.

Open [trace_viewer.html](trace_viewer.html) directly in a modern browser. It embeds the seven original Perfetto traces and companion fold metadata; it works offline. Select a schedule, focus a kernel, toggle fold expansion, and hover events for bytes/cycles. Timeline values describe the one-layer probe; full-target totals are shown separately.

Figures A–D have SVG, PDF and PNG versions. See [Part 5](part5_figures_viewer.html). [validation.json](validation.json) records numerical and browser checks.

The briefing explicitly distinguishes saved outer tile shapes and exact event totals from unavailable internal loop-mapping objects. No new compiler runs were launched; existing research artifacts were not changed.
