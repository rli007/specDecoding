"""Figures for the typical-acceptance tree-shape sweep, from out_typical/*.csv.

    python -B research/fig2_sphinx_calibrated_20261103/acceptance_runs/plot_typical_sweep.py

H  tokens per round vs depth, by nodes and top-K (48-question screen)
I  modelled throughput vs depth on NF4 64x64 and NF4 64x128
J  typical / greedy tokens-per-round ratio with paired 95% intervals
   (screen, held-out validation, NF4-quantised live)
"""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
OUT = HERE / "out_typical"
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
KCOL = {2: MAGENTA, 3: YELLOW, 4: AQUA, 6: ORANGE, 10: BLUE}
KMARK = {2: "v", 3: "D", 4: "^", 6: "s", 10: "o"}
LINE = dict(linewidth=2, markersize=7.5, markeredgecolor=SURFACE, markeredgewidth=1.2)


def load(path):
    rows = list(csv.DictReader(path.open()))
    for r in rows:
        for k, v in r.items():
            if k in ("name", "rule", "stage", "spine"):
                continue
            try:
                r[k] = float(v) if v != "" else None
            except ValueError:
                pass
        r["spine"] = r["spine"] == "True"
    return rows


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c9c8c3")


def save(fig, name):
    fig.patch.set_facecolor(SURFACE)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=170, facecolor=SURFACE)
    plt.close(fig)
    print("wrote", OUT / name)


def by_depth(ax, rows, n, key, ks=(2, 3, 4, 6, 10)):
    typ = [r for r in rows if r["rule"] == "typical" and r["N"] == n and not r["spine"]]
    for k in ks:
        pts = sorted((r["D"], r[key]) for r in typ if r["K"] == k and r.get(key) is not None)
        if pts:
            ax.plot(*zip(*pts), color=KCOL[k], marker=KMARK[k], label=f"typical, top-K {k}", **LINE)
    sp = [(r["D"], r[key]) for r in rows if r["rule"] == "typical" and r["N"] == n and r["spine"] and r.get(key) is not None]
    if sp:
        ax.scatter(*zip(*sp), marker="*", s=190, color=INK, edgecolor=SURFACE, linewidth=1, zorder=4, label="typical, spine")
    gr = sorted((r["D"], r[key]) for r in rows if r["rule"] == "greedy" and r["N"] == n and r.get(key) is not None)
    if gr:
        ax.scatter(*zip(*gr), marker="o", s=60, facecolor=SURFACE, edgecolor=INK2, linewidth=1.6, zorder=3, label="greedy control")
    ax.set_xticks([5, 7, 9, 11])


def main():
    rows = load(OUT / "arrangements.csv")
    fig, axs = plt.subplots(1, 3, figsize=(13, 4.1), sharey=True)
    for ax, n in zip(axs, (16, 32, 64)):
        by_depth(ax, rows, n, "tpr")
        style(ax, f"{n} nodes", "depth (drafter expansion levels)", "tokens per round (root included)" if n == 16 else "")
        ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle("Typical acceptance: tokens per round keep rising with depth; top-K barely matters once the tree has 32+ nodes "
                 "(48 MT-Bench questions, live BF16)", fontsize=9, color=INK2, x=0.01, ha="left")
    save(fig, "H_typical_tokens_vs_depth.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.9))
    for ax, line, title in ((axs[0], "NF4 64x64", "NF4 on the 64x64 array: 64 nodes at depth 7 to 9"),
                            (axs[1], "NF4 64x128", "NF4 on a 64x128 array: 32 nodes at depth 7")):
        key = f"tok_s|{line}"
        for n, color, marker in ((16, AQUA, "^"), (32, ORANGE, "s"), (64, BLUE, "o")):
            best = {}
            for r in rows:
                if r["rule"] == "typical" and r["N"] == n and not r["spine"] and r.get(key) is not None and r["K"] in (4, 6, 10):
                    best.setdefault(r["D"], []).append(r[key])
            pts = sorted((d, sum(v) / len(v)) for d, v in best.items())
            ax.plot(*zip(*pts), color=color, marker=marker, label=f"typical, {n} nodes (top-K 4, 6, 10 averaged where run)", **LINE)
            gr = sorted((r["D"], r[key]) for r in rows if r["rule"] == "greedy" and r["N"] == n and r.get(key) is not None)
            if gr:
                ax.scatter(*zip(*gr), marker=marker, s=60, facecolor=SURFACE, edgecolor=color, linewidth=1.6, zorder=3)
        style(ax, title, "depth (drafter expansion levels)", "modelled tokens per second")
        ax.set_xticks([5, 7, 9, 11])
        ax.legend(fontsize=8, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    fig.suptitle("Modelled throughput under typical acceptance (hollow markers: greedy controls at the same node count); "
                 "BF16 acceptance applied to NF4 costs", fontsize=9, color=INK2, x=0.01, ha="left")
    save(fig, "I_typical_throughput_vs_depth.png")

    groups = [("48-question screen, BF16", rows, BLUE), ("32 held-out questions, BF16", load(OUT / "validation" / "arrangements.csv"), AQUA),
              ("16 held-out questions, NF4/INT6 live", load(OUT / "nf4_live" / "arrangements.csv"), ORANGE)]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    y, ticks = 0, []
    for label, rs, color in groups:
        first = True
        for r in sorted((r for r in rs if r["rule"] == "typical" and r.get("vs_greedy") is not None), key=lambda r: r["name"]):
            ax.plot([r["vs_greedy_lo"], r["vs_greedy_hi"]], [y, y], color=color, linewidth=2.2, solid_capstyle="round")
            ax.scatter([r["vs_greedy"]], [y], s=70, color=color, edgecolor=SURFACE, linewidth=1.2, zorder=3,
                       label=label if first else None)
            ax.text(r["vs_greedy_hi"] + 0.008, y, f"{r['vs_greedy']:.2f}x", va="center", fontsize=8.5, color=INK)
            ticks.append((y, r["name"].replace("_", " ")))
            y += 1; first = False
        y += 0.6
    style(ax, "Typical over greedy at the same tree shape: tokens per round", "ratio, with paired 95% interval over questions", "")
    ax.grid(True, axis="x", color=GRID, linewidth=0.8); ax.grid(False, axis="y")
    ax.set_yticks([t for t, _ in ticks], [n for _, n in ticks]); ax.invert_yaxis()
    ax.set_xlim(1.05, 1.47)
    ax.legend(fontsize=8.5, frameon=False, loc="upper right")
    save(fig, "J_typical_over_greedy_ratio.png")


if __name__ == "__main__":
    main()
