#!/usr/bin/env python3
"""Generate standalone PGFPlots figures from the checked-in Voyager results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/plots/latency_breakdowns"


COLORS = r"""
\definecolor{targetblue}{HTML}{4472C4}
\definecolor{draftorange}{HTML}{ED7D31}
\definecolor{carrygreen}{HTML}{70AD47}
\definecolor{headpurple}{HTML}{8064A2}
\definecolor{quantred}{HTML}{C00000}
""".strip()


def read_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text())


def coords(values: Iterable[float]) -> str:
    return " ".join(f"({index},{value:.6f})" for index, value in enumerate(values, 1))


def tex_labels(labels: Iterable[str]) -> str:
    return ",".join("{" + label + "}" for label in labels)


def stacked_two_panel(
    *,
    title: str,
    xlabel: str,
    labels: list[str],
    bf16: list[tuple[str, str, list[float]]],
    quant: list[tuple[str, str, list[float]]],
    note: str,
) -> str:
    ticks = ",".join(str(i) for i in range(1, len(labels) + 1))

    def plots(series: list[tuple[str, str, list[float]]], legend: bool) -> str:
        blocks = []
        for name, color, values in series:
            legend_entry = f"\n    \\addlegendentry{{{name}}}" if legend else ""
            blocks.append(
                f"    \\addplot+[fill={color}, draw=none] coordinates {{{coords(values)}}};"
                f"{legend_entry}"
            )
        return "\n".join(blocks)

    return rf"""\documentclass[tikz,border=5pt]{{standalone}}
\usepackage{{pgfplots}}
\usetikzlibrary{{calc}}
\usepgfplotslibrary{{groupplots}}
\pgfplotsset{{compat=1.18}}
{COLORS}
\begin{{document}}
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=2 by 1, horizontal sep=1.45cm}},
  width=8.3cm,
  height=7.0cm,
  ybar stacked,
  bar width=8pt,
  ymin=0,
  ylabel={{Latency per generation step (ms)}},
  xlabel={{{xlabel}}},
  xtick={{{ticks}}},
  xticklabels={{{tex_labels(labels)}}},
  x tick label style={{font=\small, rotate=0}},
  tick label style={{font=\small}},
  label style={{font=\small}},
  title style={{font=\bfseries}},
  grid=major,
  grid style={{dashed,gray!25}},
  legend style={{font=\small, draw=none, fill=none, at={{(0.02,0.98)}}, anchor=north west}},
  enlarge x limits=0.08,
]
\nextgroupplot[title={{BF16}}]
{plots(bf16, True)}
\nextgroupplot[title={{Sphinx precision}}]
{plots(quant, False)}
\end{{groupplot}}
\node[font=\bfseries] at ($(group c1r1.north)!0.5!(group c2r1.north)+(0,0.72cm)$) {{{title}}};
\node[font=\scriptsize, align=center, text width=16cm] at ($(group c1r1.south)!0.5!(group c2r1.south)+(0,-1.05cm)$) {{{note}}};
\end{{tikzpicture}}
\end{{document}}
"""


def acceptance_figure(k_sweep: dict, official: dict) -> str:
    k_values = [int(k) for k in k_sweep["draft_budgets"]]
    acceptance = [float(k_sweep["acceptance"][str(k)]["tokens_per_step"]) for k in k_values]
    results = k_sweep["results"]
    bf16_tps = [
        next(float(row["tokens_per_second"]) for row in results if row["k"] == k and row["precision"] == "bf16")
        for k in k_values
    ]
    quant_tps = [
        next(float(row["tokens_per_second"]) for row in results if row["k"] == k and row["precision"] == "sphinx_quantized")
        for k in k_values
    ]
    official_bf16 = [row for row in official["results"] if row["precision"] == "bf16"]
    method_order = ["official_eagle1", "official_medusa2", "official_eagle3"]
    observed = [next(row["tokens_per_step"] for row in official_bf16 if row["method"] == method) for method in method_order]
    bf_break = [next(row["break_even_tokens_per_step"] for row in official_bf16 if row["method"] == method) for method in method_order]
    quant_rows = [row for row in official["results"] if row["precision"] == "sphinx_quantized"]
    quant_break = [next(row["break_even_tokens_per_step"] for row in quant_rows if row["method"] == method) for method in method_order]
    k_ticks = ",".join(str(i) for i in range(1, len(k_values) + 1))

    return rf"""\documentclass[tikz,border=5pt]{{standalone}}
\usepackage{{pgfplots}}
\usetikzlibrary{{calc}}
\usepgfplotslibrary{{groupplots}}
\pgfplotsset{{compat=1.18}}
{COLORS}
\begin{{document}}
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=3 by 1, horizontal sep=1.25cm}},
  width=5.8cm,
  height=6.4cm,
  ymin=0,
  grid=major,
  grid style={{dashed,gray!25}},
  tick label style={{font=\small}},
  label style={{font=\small}},
  title style={{font=\bfseries\small}},
  legend style={{font=\scriptsize, draw=none, fill=none}},
]
\nextgroupplot[
  title={{Standard SD acceptance}},
  xlabel={{Draft budget $k$}}, ylabel={{Output tokens/step}},
  xtick={{{k_ticks}}}, xticklabels={{{tex_labels([str(k) for k in k_values])}}},
]
\addplot+[very thick, mark=*, color=targetblue] coordinates {{{coords(acceptance)}}};
\nextgroupplot[
  title={{Standard SD throughput}},
  xlabel={{Draft budget $k$}}, ylabel={{Output tokens/s}},
  xtick={{{k_ticks}}}, xticklabels={{{tex_labels([str(k) for k in k_values])}}},
  legend pos=north east,
]
\addplot+[very thick, mark=*, color=targetblue] coordinates {{{coords(bf16_tps)}}};
\addlegendentry{{BF16}}
\addplot+[very thick, mark=square*, color=quantred] coordinates {{{coords(quant_tps)}}};
\addlegendentry{{Sphinx precision}}
\nextgroupplot[
  title={{Observed versus break-even}},
  ylabel={{Output tokens/step}},
  ybar, bar width=4pt,
  xtick={{1,2,3}}, xticklabels={{{tex_labels(["EAGLE-1", "Medusa-2", "EAGLE-3"])}}},
  x tick label style={{font=\scriptsize}},
  enlarge x limits=0.18,
  legend pos=north west,
]
\addplot+[fill=targetblue, draw=none] coordinates {{{coords(observed)}}};
\addlegendentry{{Observed}}
\addplot+[fill=draftorange, draw=none] coordinates {{{coords(bf_break)}}};
\addlegendentry{{BF16 break-even}}
\addplot+[fill=quantred, draw=none] coordinates {{{coords(quant_break)}}};
\addlegendentry{{Quant. break-even}}
\end{{groupplot}}
\end{{tikzpicture}}
\end{{document}}
"""


def medusa1_acceptance_figure(medusa1: dict) -> str:
    rows = sorted(
        (
            row
            for row in medusa1["medusa_points_with_measured_acceptance"]
            if row["precision"] == "bf16"
        ),
        key=lambda row: row["tree_nodes"],
    )
    nodes = [int(row["tree_nodes"]) for row in rows]
    output_tokens = [float(row["tokens_per_step"]) for row in rows]
    accepted_candidates = [value - 1.0 for value in output_tokens]
    ticks = ",".join(str(i) for i in range(1, len(nodes) + 1))
    return rf"""\documentclass[tikz,border=5pt]{{standalone}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
{COLORS}
\begin{{document}}
\begin{{tikzpicture}}
\begin{{axis}}[
  width=12.5cm,
  height=7.2cm,
  title={{Medusa-1 acceptance versus verification-tree size}},
  xlabel={{Verification nodes $N$}},
  ylabel={{Tokens per speculative step}},
  xtick={{{ticks}}},
  xticklabels={{{tex_labels([str(node) for node in nodes])}}},
  ymin=0,
  ymax=2.65,
  grid=major,
  grid style={{dashed,gray!25}},
  legend style={{font=\small, draw=none, fill=none, at={{(0.02,0.98)}}, anchor=north west}},
  tick label style={{font=\small}},
  label style={{font=\small}},
  title style={{font=\bfseries}},
]
\addplot+[very thick, mark=*, mark size=2.8pt, color=targetblue,
  nodes near coords, point meta=y, every node near coord/.append style={{font=\scriptsize, yshift=2pt}},
] coordinates {{{coords(output_tokens)}}};
\addlegendentry{{Output tokens/step}}
\addplot+[very thick, dashed, mark=square*, mark size=2.5pt, color=draftorange]
  coordinates {{{coords(accepted_candidates)}}};
\addlegendentry{{Accepted candidates/step ($=$ output $-1$)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{document}}
"""


def overall_acceptance_runtime_figure(
    *,
    medusa1: dict,
    official: dict,
    standard_sd: dict,
) -> str:
    methods = ["Std. SD", "Medusa-1", "Medusa-2", "EAGLE-1", "EAGLE-3"]
    standard_rows = {
        row["precision"]: row
        for row in standard_sd["results"]
        if row["method"] == "standard_speculative_decode_k5"
    }
    medusa1_rows = {
        row["precision"]: row
        for row in medusa1["medusa_points_with_measured_acceptance"]
        if row["tree_nodes"] == 64
    }
    official_rows = {
        (row["method"], row["precision"]): row for row in official["results"]
    }

    acceptance = [
        float(standard_rows["bf16"]["tokens_per_step"]),
        float(medusa1_rows["bf16"]["tokens_per_step"]),
        float(official_rows[("official_medusa2", "bf16")]["tokens_per_step"]),
        float(official_rows[("official_eagle1", "bf16")]["tokens_per_step"]),
        float(official_rows[("official_eagle3", "bf16")]["tokens_per_step"]),
    ]

    def metric(precision: str, name: str) -> list[float]:
        standard_key = (
            "step_latency_ms" if name == "step_ms" else "latency_per_output_token_ms"
        )
        medusa_key = "step_ms" if name == "step_ms" else "ms_per_output_token"
        official_key = "step_ms" if name == "step_ms" else "ms_per_output_token"
        return [
            float(standard_rows[precision][standard_key]),
            float(medusa1_rows[precision][medusa_key]),
            float(official_rows[("official_medusa2", precision)][official_key]),
            float(official_rows[("official_eagle1", precision)][official_key]),
            float(official_rows[("official_eagle3", precision)][official_key]),
        ]

    bf_step = metric("bf16", "step_ms")
    q_step = metric("sphinx_quantized", "step_ms")
    bf_output = metric("bf16", "ms_per_output_token")
    q_output = metric("sphinx_quantized", "ms_per_output_token")
    ticks = ",".join(str(i) for i in range(1, len(methods) + 1))
    labels = tex_labels(methods)

    return rf"""\documentclass[tikz,border=5pt]{{standalone}}
\usepackage{{pgfplots}}
\usetikzlibrary{{calc}}
\usepgfplotslibrary{{groupplots}}
\pgfplotsset{{compat=1.18}}
{COLORS}
\begin{{document}}
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=3 by 1, horizontal sep=1.25cm}},
  width=6.0cm,
  height=7.0cm,
  ymin=0,
  xtick={{{ticks}}},
  xticklabels={{{labels}}},
  x tick label style={{font=\scriptsize, rotate=25, anchor=east}},
  tick label style={{font=\small}},
  label style={{font=\small}},
  title style={{font=\bfseries\small}},
  legend style={{font=\scriptsize, draw=none, fill=none}},
  grid=major,
  grid style={{dashed,gray!25}},
  enlarge x limits=0.13,
]
\nextgroupplot[
  title={{Accepted output}},
  ylabel={{Output tokens/step}},
  ybar,
  bar width=10pt,
]
\addplot+[fill=targetblue, draw=none,
  nodes near coords, point meta=y, every node near coord/.append style={{font=\scriptsize, yshift=2pt}},
] coordinates {{{coords(acceptance)}}};
\nextgroupplot[
  title={{Runtime per generation step}},
  ylabel={{Step latency (ms)}},
  ybar,
  bar width=5pt,
  legend pos=north west,
]
\addplot+[fill=targetblue, draw=none] coordinates {{{coords(bf_step)}}};
\addlegendentry{{BF16}}
\addplot+[fill=quantred, draw=none] coordinates {{{coords(q_step)}}};
\addlegendentry{{Sphinx precision}}
\nextgroupplot[
  title={{Effective decoded-token runtime}},
  ylabel={{Latency (ms/output token)}},
  ybar,
  bar width=5pt,
  legend pos=north east,
]
\addplot+[fill=targetblue, draw=none] coordinates {{{coords(bf_output)}}};
\addlegendentry{{BF16}}
\addplot+[fill=quantred, draw=none] coordinates {{{coords(q_output)}}};
\addlegendentry{{Sphinx precision}}
\end{{groupplot}}
\node[font=\scriptsize, align=center, text width=17cm]
  at ($(group c1r1.south)!0.5!(group c3r1.south)+(0,-1.25cm)$)
  {{Configurations: standard SD $k=5$; Medusa-1/2 $N=64$; EAGLE-1 $N=26$; EAGLE-3 $N=60$.
     SD and EAGLE-3 use Llama-family targets; the other methods use Vicuna-family targets.}};
\end{{tikzpicture}}
\end{{document}}
"""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    medusa = read_json("voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235830/comparison.json")
    k_sweep = read_json("voyager_out/llama_assisted_k_sweep_ctx512_20260814/comparison.json")
    official = read_json("voyager_out/followups_steps1_3_ctx512_20260816/comparison.json")
    medusa1 = read_json("voyager_out/eagle1_comparison_ctx512_20260816/comparison.json")
    standard_sd = read_json("voyager_out/llama_assisted_sphinx_ctx512_20260814-004300/comparison.json")

    # Standard speculative decoding: target verification plus sequential draft calls.
    k_values = [int(k) for k in k_sweep["draft_budgets"]]
    standard_rows = k_sweep["results"]
    standard_series = {}
    for precision in ("bf16", "sphinx_quantized"):
        rows = [next(row for row in standard_rows if row["k"] == k and row["precision"] == precision) for k in k_values]
        standard_series[precision] = [
            ("Target verification", "targetblue", [float(row["weighted_target_ms"]) for row in rows]),
            ("Sequential draft", "draftorange", [float(row["weighted_draft_ms"]) for row in rows]),
        ]
    (OUT / "standard_sd_latency_breakdown.tex").write_text(
        stacked_two_panel(
            title="Standard speculative decoding latency breakdown",
            xlabel="Draft budget $k$ (maximum target width $k+1$)",
            labels=[str(k) for k in k_values],
            bf16=standard_series["bf16"],
            quant=standard_series["sphinx_quantized"],
            note="Five-question MT-Bench sweep. Bars show latency per speculative step, not latency per output token.",
        )
    )

    # Medusa: target tree verification plus all five P=1 heads.
    points = medusa["points"]
    medusa_labels = [str(point["tree_nodes"]) for point in points]
    bf_heads = [float(point["bf16_medusa_ms"] - point["bf16_target_ms"]) for point in points]
    q_heads = [float(point["quant_medusa_ms"] - point["quant_target_ms"]) for point in points]
    (OUT / "medusa_latency_breakdown.tex").write_text(
        stacked_two_panel(
            title="Medusa latency breakdown versus verification-tree size",
            xlabel="Verification nodes $N$",
            labels=medusa_labels,
            bf16=[
                ("Target verification", "targetblue", [float(point["bf16_target_ms"]) for point in points]),
                ("Five Medusa heads", "headpurple", bf_heads),
            ],
            quant=[
                ("Target verification", "targetblue", [float(point["quant_target_ms"]) for point in points]),
                ("Five Medusa heads", "headpurple", q_heads),
            ],
            note="All five heads are compiled at P=1. Tree selection, posterior checks, KV compaction, and controller overhead are excluded.",
        )
    )

    # Official fixed EAGLE topologies against matching normal decode.
    for method, display in (("official_eagle1", "EAGLE-1"), ("official_eagle3", "EAGLE-3")):
        bf = next(row for row in official["results"] if row["method"] == method and row["precision"] == "bf16")
        q = next(row for row in official["results"] if row["method"] == method and row["precision"] == "sphinx_quantized")
        n = int(bf["verification_nodes"])
        (OUT / f"{method.removeprefix('official_')}_latency_breakdown.tex").write_text(
            stacked_two_panel(
                title=f"{display} latency breakdown",
                xlabel="Generation configuration",
                labels=["Normal", f"{display} $N={n}$"],
                bf16=[
                    ("Target verification", "targetblue", [float(bf["normal_baseline_ms"]), float(bf["target_verify_ms"])]),
                    ("Tree frontier", "draftorange", [0.0, float(bf["heads_or_frontier_ms"])]),
                    ("Cache carry", "carrygreen", [0.0, float(bf["carry_or_other_draft_ms"])]),
                ],
                quant=[
                    ("Target verification", "targetblue", [float(q["normal_baseline_ms"]), float(q["target_verify_ms"])]),
                    ("Tree frontier", "draftorange", [0.0, float(q["heads_or_frontier_ms"])]),
                    ("Cache carry", "carrygreen", [0.0, float(q["carry_or_other_draft_ms"])]),
                ],
                note=f"The official {display} topology has only been costed at N={n}; the N=1 bar is the matching normal-decode baseline.",
            )
        )

    (OUT / "accepted_tokens_interpretation.tex").write_text(acceptance_figure(k_sweep, official))
    (OUT / "medusa1_accepted_tokens_vs_n.tex").write_text(
        medusa1_acceptance_figure(medusa1)
    )
    (OUT / "overall_acceptance_runtime_comparison.tex").write_text(
        overall_acceptance_runtime_figure(
            medusa1=medusa1,
            official=official,
            standard_sd=standard_sd,
        )
    )

    readme = """# LaTeX latency-breakdown plots

Each `.tex` file is a standalone PGFPlots document:

- `standard_sd_latency_breakdown.tex`: target verification and sequential draft cost across `k=5,8,10,12,18,32`.
- `medusa_latency_breakdown.tex`: target verification and five-head cost across `N=1,4,8,16,32,64,96,120,128`.
- `eagle1_latency_breakdown.tex`: official EAGLE-1 `N=26` versus normal decode.
- `eagle3_latency_breakdown.tex`: official EAGLE-3 `N=60` versus normal decode.
- `accepted_tokens_interpretation.tex`: acceptance, throughput, and break-even context.
- `medusa1_accepted_tokens_vs_n.tex`: measured Medusa-1 acceptance across `N=4,8,16,32,64`.
- `overall_acceptance_runtime_comparison.tex`: five-method acceptance, step runtime, and effective decoded-token runtime.

Regenerate with:

```bash
python tools/generate_latency_breakdown_plots.py
```

Compile, when a TeX installation with PGFPlots is available, with:

```bash
latexmk -pdf docs/plots/latency_breakdowns/medusa_latency_breakdown.tex
```

## Scope

- Latencies are Voyager scheduled-cycle projections at modeled context/KV length 512, not measured Sphinx runtime.
- Bars are latency per generation step. Divide by output tokens/step to obtain latency per decoded token.
- Target costs use the existing one-/two-layer affine extrapolation.
- Standard-SD acceptance sweep covers five MT-Bench questions; the official EAGLE/Medusa comparison covers 20.
- Quantized bars reuse FP16 acceptance and do not establish quantized output quality.
- The overall comparison holds Medusa-1 and Medusa-2 at `N=64`; Medusa-1's quantized throughput is slightly higher at `N=32`.
- Candidate selection, posterior checking, accepted-path KV compaction, and controller costs are excluded.
"""
    (OUT / "README.md").write_text(readme)
    print(f"Wrote plots to {OUT}")


if __name__ == "__main__":
    main()
