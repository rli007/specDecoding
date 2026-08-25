#!/usr/bin/env python3
"""Headline throughput leaderboard across all measured/costed SD methods.

Two panels (BF16, Sphinx NF4/INT6), bars = projected tok/s, labels = speedup
vs the matching same-precision autoregressive baseline. Bars are grouped and
colored by target family because the two families have different baselines:
Vicuna-7B (Medusa-2, EAGLE-1) and Llama-3.1-8B (standard SD, EAGLE-3).

Data: voyager_out/followups_steps1_3_ctx512_20260816/comparison.json (official
methods + AR baselines) and voyager_out/llama_assisted_k_sweep_ctx512_20260814/
comparison.json (standard SD, best draft budget per precision).

Usage:
    python tools/plot_headline_leaderboard.py
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLLOWUPS = ROOT / "voyager_out/followups_steps1_3_ctx512_20260816/comparison.json"
K_SWEEP = ROOT / "voyager_out/llama_assisted_k_sweep_ctx512_20260814/comparison.json"
OUT = ROOT / "docs/plots/latency_breakdowns/headline_leaderboard.tex"

COLORS = r"""
\definecolor{targetblue}{HTML}{4472C4}
\definecolor{draftorange}{HTML}{ED7D31}
""".strip()


def main() -> None:
    official = json.loads(FOLLOWUPS.read_text())["results"]
    sweep = json.loads(K_SWEEP.read_text())["results"]

    panels = {}
    for precision in ("bf16", "sphinx_quantized"):
        rows = {r["method"]: r for r in official if r["precision"] == precision}
        eagle1, medusa2, eagle3 = rows["official_eagle1"], rows["official_medusa2"], rows["official_eagle3"]
        vicuna_base = 1000.0 / eagle1["normal_baseline_ms"]
        llama_base = 1000.0 / eagle3["normal_baseline_ms"]
        sd = max((r for r in sweep if r["precision"] == precision), key=lambda r: r["tokens_per_second"])
        panels[precision] = {
            "vicuna": [  # (x, tok/s, label)
                (1, vicuna_base, "1.0x"),
                (2, medusa2["tokens_per_second"], f"{medusa2['speedup_vs_matching_normal']:.2f}x"),
                (3, eagle1["tokens_per_second"], f"{eagle1['speedup_vs_matching_normal']:.2f}x"),
            ],
            "llama": [
                (4, llama_base, "1.0x"),
                (5, sd["tokens_per_second"], f"{sd['speedup_vs_normal']:.2f}x"),
                (6, eagle3["tokens_per_second"], f"{eagle3['speedup_vs_matching_normal']:.2f}x"),
            ],
            "sd_k": sd["k"],
        }
        print(f"{precision}: vicuna_base={vicuna_base:.2f} llama_base={llama_base:.2f} "
              f"sd(k={sd['k']})={sd['tokens_per_second']:.2f} eagle3={eagle3['tokens_per_second']:.2f}")

    def coords(points):
        return " ".join(f"({x},{y:.3f}) [{label}]" for x, y, label in points)

    bf, q = panels["bf16"], panels["sphinx_quantized"]
    labels = "{AR},{Medusa-2},{EAGLE-1},{AR},{Std SD},{EAGLE-3}"

    tex = rf"""\documentclass[tikz,border=5pt]{{standalone}}
\usepackage{{pgfplots}}
\usetikzlibrary{{calc}}
\usepgfplotslibrary{{groupplots}}
\pgfplotsset{{compat=1.18}}
{COLORS}
\begin{{document}}
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=2 by 1, horizontal sep=1.4cm}},
  width=8.6cm,
  height=6.8cm,
  ybar,
  bar width=15pt,
  ymin=0,
  ylabel={{Projected throughput (tokens/s)}},
  xtick={{1,2,3,4,5,6}},
  xticklabels={{{labels}}},
  x tick label style={{font=\small}},
  tick label style={{font=\small}},
  label style={{font=\small}},
  title style={{font=\bfseries}},
  grid=major,
  grid style={{dashed,gray!25}},
  axis line style={{gray!60}},
  legend style={{font=\small, draw=none, fill=none, at={{(0.02,0.97)}}, anchor=north west}},
  nodes near coords,
  every node near coord/.append style={{font=\scriptsize}},
  point meta=explicit symbolic,
  enlarge x limits=0.12,
]
\nextgroupplot[title={{BF16}}, ymax=18]
\addplot+[fill=draftorange, draw=none] coordinates {{{coords(bf["vicuna"])}}};
\addlegendentry{{Vicuna-7B target}}
\addplot+[fill=targetblue, draw=none] coordinates {{{coords(bf["llama"])}}};
\addlegendentry{{Llama-3.1-8B target}}
\nextgroupplot[title={{Sphinx precision (NF4/INT6)}}, ymax=33]
\addplot+[fill=draftorange, draw=none] coordinates {{{coords(q["vicuna"])}}};
\addplot+[fill=targetblue, draw=none] coordinates {{{coords(q["llama"])}}};
\end{{groupplot}}
\node[font=\bfseries] at ($(group c1r1.north)!0.5!(group c2r1.north)+(0,0.7cm)$)
  {{Speculative decoding on Sphinx: projected decode throughput}};
\node[font=\scriptsize, align=center, text width=16.5cm]
  at ($(group c1r1.south)!0.5!(group c2r1.south)+(0,-1.05cm)$)
  {{Bar labels: speedup vs.\ matching same-precision autoregressive (AR) baseline. Standard SD at best draft budget ($k={bf["sd_k"]}$ BF16, $k={q["sd_k"]}$ quantized). Voyager scheduled cycles, ctx 512, measured greedy acceptance.}};
\end{{tikzpicture}}
\end{{document}}
"""
    OUT.write_text(tex)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
