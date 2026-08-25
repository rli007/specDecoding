#!/usr/bin/env python3
"""Plot measured greedy tokens/step: Medusa-1 tree-size sweep + official Medusa-2.

Medusa-1 points are computed from the per-step logs of the 20-question greedy
MT-Bench suite (run_logs/modal/gpu_suite_limit20/medusa_tree{N}.steps.csv).
Medusa-2 is the single official N=64 measurement from the 2026-08-16 follow-up
run (voyager_out/followups_steps1_3_ctx512_20260816/comparison.json); no
tree-size sweep exists for it. Emits a standalone PGFPlots figure in the same
style as the other latency-breakdown plots.

Usage:
    python tools/plot_medusa_tokens_per_step.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS_DIR = ROOT / "run_logs/modal/gpu_suite_limit20"
FOLLOWUPS = ROOT / "voyager_out/followups_steps1_3_ctx512_20260816/comparison.json"
OUT = ROOT / "docs/plots/latency_breakdowns/medusa_tokens_per_step.tex"

TREE_SIZES = [4, 8, 16, 32, 64]

# Same figure palette as generate_latency_breakdown_plots.py. targetblue vs
# quantred validated CVD-safe; marker shape differs as secondary encoding.
COLORS = r"""
\definecolor{targetblue}{HTML}{4472C4}
\definecolor{quantred}{HTML}{C00000}
""".strip()


def medusa1_tokens_per_step(tree_size: int) -> float:
    path = STEPS_DIR / f"medusa_tree{tree_size}.steps.csv"
    with path.open() as f:
        values = [int(row["appended_tokens"]) for row in csv.DictReader(f)]
    return sum(values) / len(values)


def main() -> None:
    medusa1 = {n: medusa1_tokens_per_step(n) for n in TREE_SIZES}
    for n, v in medusa1.items():
        print(f"medusa-1 tree{n}: {v:.3f} tokens/step")

    official = json.loads(FOLLOWUPS.read_text())
    m2_row = next(
        row for row in official["results"]
        if row["method"] == "official_medusa2" and row["precision"] == "bf16"
    )
    medusa2 = float(m2_row["tokens_per_step"])
    medusa2_nodes = int(m2_row["verification_nodes"])
    print(f"medusa-2 (official, N={medusa2_nodes}): {medusa2:.3f} tokens/step")

    # x positions 1..len(TREE_SIZES), labeled with the tree sizes.
    xpos = {n: i for i, n in enumerate(TREE_SIZES, 1)}
    m1_coords = " ".join(f"({xpos[n]},{medusa1[n]:.4f})" for n in TREE_SIZES)
    ticks = ",".join(str(i) for i in xpos.values())
    labels = ",".join(str(n) for n in TREE_SIZES)

    tex = rf"""\documentclass[tikz,border=5pt]{{standalone}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
{COLORS}
\begin{{document}}
\begin{{tikzpicture}}
\begin{{axis}}[
  width=10.5cm,
  height=7.0cm,
  ymin=0.9,
  ymax=3.4,
  xlabel={{Verification-tree nodes $N$ (incl.\ free root)}},
  ylabel={{Output tokens per step (greedy)}},
  xtick={{{ticks}}},
  xticklabels={{{labels}}},
  tick label style={{font=\small}},
  label style={{font=\small}},
  title style={{font=\bfseries}},
  title={{Measured acceptance: Medusa-1 tree sweep vs.\ official Medusa-2}},
  grid=major,
  grid style={{dashed,gray!25}},
  axis line style={{gray!60}},
  legend style={{font=\small, draw=none, fill=none, at={{(0.03,0.97)}}, anchor=north west}},
  enlarge x limits=0.1,
]
\addplot[gray!70, dashed, thick, domain=0.6:5.4] {{1.0}};
\addlegendentry{{plain decoding (1 tok/step)}}
\addplot+[very thick, mark=*, mark size=2.6pt, color=targetblue] coordinates {{{m1_coords}}};
\addlegendentry{{Medusa-1 (pretrained heads, Vicuna-7B-v1.3)}}
\addplot+[only marks, mark=square*, mark size=3.2pt, color=quantred] coordinates {{({xpos[64]},{medusa2:.4f})}};
\addlegendentry{{Medusa-2 (jointly trained, Vicuna-7B-v1.5, $N={medusa2_nodes}$)}}
\node[font=\scriptsize, anchor=west, color=quantred]
  at (axis cs:{xpos[64] - 0.85},{medusa2:.4f}) {{{medusa2:.2f}}};
\node[font=\scriptsize, anchor=south, color=targetblue, yshift=2pt]
  at (axis cs:{xpos[64]},{medusa1[64]:.4f}) {{{medusa1[64]:.2f}}};
\node[font=\scriptsize, anchor=south, color=targetblue, yshift=2pt]
  at (axis cs:{xpos[4]},{medusa1[4]:.4f}) {{{medusa1[4]:.2f}}};
\end{{axis}}
\node[font=\scriptsize, align=center, text width=10.5cm]
  at ([yshift=-1.15cm]current axis.south) {{Greedy MT-Bench, 20 questions, 512 tokens/turn. Medusa-1 swept by truncating the stored choice order; Medusa-2 measured only at its official 64-node tree.}};
\end{{tikzpicture}}
\end{{document}}
"""
    OUT.write_text(tex)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
