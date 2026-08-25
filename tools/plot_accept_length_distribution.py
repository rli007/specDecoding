#!/usr/bin/env python3
"""Plot the per-step accepted-length distribution for two Medusa tree sizes.

Reads the per-step component logs from the 20-question greedy MT-Bench suite
(run_logs/modal/gpu_suite_limit20/medusa_tree{N}.steps.csv) and emits a
standalone PGFPlots grouped-bar figure comparing how many tokens each step
appended (accept_length + 1). The point of the figure: growing the tree adds
probability mass mainly at short lengths; the deep tail stays small, which is
why tokens/step tapers with N.

Usage:
    python tools/plot_accept_length_distribution.py [--tree-sizes 8 32]
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STEPS_DIR = ROOT / "run_logs/modal/gpu_suite_limit20"
OUT = ROOT / "docs/plots/latency_breakdowns/accept_length_distribution.tex"

# Same figure palette as generate_latency_breakdown_plots.py.
COLORS = r"""
\definecolor{targetblue}{HTML}{4472C4}
\definecolor{draftorange}{HTML}{ED7D31}
""".strip()


def distribution(tree_size: int) -> tuple[Counter, int, float]:
    path = STEPS_DIR / f"medusa_tree{tree_size}.steps.csv"
    with path.open() as f:
        values = [int(row["appended_tokens"]) for row in csv.DictReader(f)]
    return Counter(values), len(values), sum(values) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree-sizes", type=int, nargs=2, default=[8, 32])
    args = parser.parse_args()
    small, large = args.tree_sizes

    dists = {}
    for n in (small, large):
        counts, steps, mean = distribution(n)
        dists[n] = (counts, steps, mean)
        print(f"tree{n}: {steps} steps, mean {mean:.3f} tokens/step")

    max_len = max(max(dists[n][0]) for n in (small, large))
    lengths = list(range(1, max_len + 1))

    def coords(n: int) -> str:
        counts, steps, _ = dists[n]
        return " ".join(f"({k},{100.0 * counts.get(k, 0) / steps:.2f})" for k in lengths)

    ticks = ",".join(str(k) for k in lengths)
    tex = rf"""\documentclass[tikz,border=5pt]{{standalone}}
\usepackage{{pgfplots}}
\pgfplotsset{{compat=1.18}}
{COLORS}
\begin{{document}}
\begin{{tikzpicture}}
\begin{{axis}}[
  width=10.5cm,
  height=7.0cm,
  ybar,
  bar width=11pt,
  ymin=0,
  ymax=52,
  xlabel={{Tokens appended per step (accept length $+$ 1)}},
  ylabel={{Share of steps (\%)}},
  xtick={{{ticks}}},
  tick label style={{font=\small}},
  label style={{font=\small}},
  title style={{font=\bfseries}},
  title={{Accepted-length distribution: why tokens/step tapers with tree size}},
  grid=major,
  grid style={{dashed,gray!25}},
  axis line style={{gray!60}},
  legend style={{font=\small, draw=none, fill=none, at={{(0.98,0.95)}}, anchor=north east}},
  nodes near coords,
  every node near coord/.append style={{font=\scriptsize, /pgf/number format/.cd, fixed, precision=1}},
  enlarge x limits=0.15,
]
\addplot+[fill=draftorange, draw=none] coordinates {{{coords(small)}}};
\addlegendentry{{$N={small}$ (mean {dists[small][2]:.2f} tok/step)}}
\addplot+[fill=targetblue, draw=none] coordinates {{{coords(large)}}};
\addlegendentry{{$N={large}$ (mean {dists[large][2]:.2f} tok/step)}}
\end{{axis}}
\end{{tikzpicture}}
\end{{document}}
"""
    OUT.write_text(tex)
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
