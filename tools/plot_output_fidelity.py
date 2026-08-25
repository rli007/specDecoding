#!/usr/bin/env python3
"""Text quality: judge-based MT-Bench scores per decoding config.

One panel: x = Medusa tree size, bars = mean judge score (1-10) over the 40
MT-Bench turns (20 questions x 2 turns, 512 tokens), with 95% CI error bars,
against the plain greedy baseline as a reference line. Only typical (t=0.7)
configs are judged: greedy Medusa/assisted text is identical to the baseline
by construction (up to fp16 tie-breaks), so judging them buys nothing — see
scripts/judge_mtbench_canonical.sh. The question this figure answers is
whether lossy typical acceptance costs measurable quality (it does not; at
t=0.7 it scores above greedy, consistent with MT-Bench's known preference for
sampled decoding).

Data source: canonical FastChat llm_judge single-answer grading with judge
gpt-4 (run 2026-08-06), read from
~/Desktop/FastChat/fastchat/llm_judge/data/mt_bench/model_judgment/gpt-4_single.jsonl.
Rows with score < 0 (judge parse failures) are dropped.

Usage:
    python tools/plot_output_fidelity.py [--png out.png]
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
JUDGMENTS = Path.home() / "Desktop/FastChat/fastchat/llm_judge/data/mt_bench/model_judgment/gpt-4_single.jsonl"
OUT = ROOT / "docs/plots/latency_breakdowns/output_fidelity.tex"

TREE_SIZES = [4, 8, 16, 32, 64]
BASELINE_MODEL = "vicuna-7b-v1.3-greedy-baseline"
TYPICAL_MODEL = "first-principles-medusa-vicuna-7b-v1.3-medusa_tree{n}_typical_t0.7"

COLORS = r"""
\definecolor{targetblue}{HTML}{4472C4}
\definecolor{draftorange}{HTML}{ED7D31}
""".strip()


def load_scores() -> dict[str, list[float]]:
    scores: dict[str, list[float]] = {}
    for line in JUDGMENTS.read_text().splitlines():
        row = json.loads(line)
        if row.get("score", -1) >= 0:
            scores.setdefault(row["model"], []).append(float(row["score"]))
    return scores


def mean_ci(values: list[float]) -> tuple[float, float, int]:
    n = len(values)
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    ci = 1.96 * math.sqrt(var / n) if n > 1 else 0.0
    return mean, ci, n


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--png", type=Path, help="also render a matplotlib preview")
    args = parser.parse_args()

    scores = load_scores()
    base_mean, base_ci, base_n = mean_ci(scores[BASELINE_MODEL])
    print(f"baseline (greedy): {base_mean:.2f} +/- {base_ci:.2f} (n={base_n})")
    stats = {}
    for n in TREE_SIZES:
        stats[n] = mean_ci(scores[TYPICAL_MODEL.format(n=n)])
        print(f"typical N={n}: {stats[n][0]:.2f} +/- {stats[n][1]:.2f} (n={stats[n][2]})")

    # baseline bar at x=1, typical bars at x=2..6
    xs = {n: i for i, n in enumerate(TREE_SIZES, 2)}
    typical_coords = " ".join(
        f"({xs[n]},{stats[n][0]:.3f}) +- (0,{stats[n][1]:.3f})" for n in TREE_SIZES
    )
    xticklabels = ",".join(["{baseline}"] + [f"{{$N={n}$}}" for n in TREE_SIZES])
    ticks = ",".join(str(i) for i in range(1, len(TREE_SIZES) + 2))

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
  bar width=14pt,
  ymin=0,
  ymax=10,
  xlabel={{Greedy baseline; Medusa tree size (typical acceptance, $t=0.7$)}},
  ylabel={{MT-Bench judge score (GPT-4, 1--10)}},
  xtick={{{ticks}}},
  xticklabels={{{xticklabels}}},
  tick label style={{font=\small}},
  label style={{font=\small}},
  title style={{font=\bfseries}},
  title={{Text quality: typical acceptance vs.\ the lossless baseline}},
  grid=major,
  grid style={{dashed,gray!25}},
  axis line style={{gray!60}},
  legend style={{font=\small, draw=none, fill=none, at={{(0.98,0.03)}}, anchor=south east}},
  enlarge x limits=0.15,
  error bars/.cd, y dir=both, y explicit,
]
\addplot+[fill=targetblue, draw=none,
  error bars/.cd, y dir=both, y explicit,
  error bar style={{gray!50!black}}] coordinates {{(1,{base_mean:.3f}) +- (0,{base_ci:.3f})}};
\addlegendentry{{greedy baseline (= all greedy configs)}}
\addplot+[fill=draftorange, draw=none,
  error bars/.cd, y dir=both, y explicit,
  error bar style={{gray!50!black}}] coordinates {{{typical_coords}}};
\addlegendentry{{typical $t=0.7$ (lossy)}}
\end{{axis}}
\node[font=\scriptsize, align=center, text width=10.5cm]
  at ([yshift=-1.1cm]current axis.south) {{Canonical FastChat llm\_judge single-answer grading, judge gpt-4.
  20 MT-Bench questions $\times$ 2 turns, 512 tokens/turn. Error bars: 95\% CI over 40 turns.
  Greedy Medusa and assisted configs are text-identical to the baseline by construction and were not judged separately.}};
\end{{tikzpicture}}
\end{{document}}
"""
    OUT.write_text(tex)
    print(f"wrote {OUT.relative_to(ROOT)}")

    if args.png:
        render_png(args.png, base_mean, base_ci, stats)


def render_png(path: Path, base_mean: float, base_ci: float, stats: dict[int, tuple[float, float, int]]) -> None:
    import matplotlib.pyplot as plt

    xs = range(len(TREE_SIZES) + 1)
    means = [base_mean] + [stats[n][0] for n in TREE_SIZES]
    cis = [base_ci] + [stats[n][1] for n in TREE_SIZES]
    colors = ["#4472C4"] + ["#ED7D31"] * len(TREE_SIZES)
    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=150)
    bars = ax.bar(xs, means, 0.55, yerr=cis, capsize=4,
                  color=colors, ecolor="#555555")
    for bar, m, ci in zip(bars, means, cis):
        ax.annotate(f"{m:.2f}", (bar.get_x() + bar.get_width() / 2, bar.get_height() + ci + 0.15),
                    ha="center", va="bottom", fontsize=8, color="#333333")
    ax.bar(0, 0, color="#4472C4", label="greedy baseline (= all greedy configs)")
    ax.bar(0, 0, color="#ED7D31", label="typical t=0.7 (lossy)")
    ax.set_xticks(list(xs), ["baseline"] + [f"N={n}" for n in TREE_SIZES])
    ax.set_ylim(0, 10)
    ax.set_xlabel("Greedy baseline; Medusa tree size (typical acceptance, t=0.7)")
    ax.set_ylabel("MT-Bench judge score (GPT-4, 1–10)")
    ax.set_title("Text quality: typical acceptance vs. the lossless baseline", fontsize=11, weight="bold")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
