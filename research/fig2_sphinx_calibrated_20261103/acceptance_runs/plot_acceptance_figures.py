"""Acceptance figures from data already on disk (no new runs).

    python -B research/fig2_sphinx_calibrated_20261103/acceptance_runs/plot_acceptance_figures.py

Writes PNGs and ``figure_data.json`` (every plotted number) to
``out_acceptance_figs/``.  Sources:
  A  accepted tokens vs nodes, six precisions      acceptance_checkpoints.csv + ckpt16_* records
  B  accepted tokens vs depth at fixed nodes       N=64 replays / live runs; September NF4 screens
  C  share of rounds by tokens accepted            greedy vs typical, live BF16, depth 5 / 7 / 8
  D  share of rounds by tokens accepted            six precisions at N=64, depth 5
  E  why a round ends, by depth                    CPU tree replays at N=64, top-K 10
  F  reach and hit rate per tree level             same replays
  G  tokens per round by question category         greedy vs typical, live BF16
Raw records live in gitignored ``run_logs/``; a figure whose source is missing
is skipped.  Colours: the project's validated categorical order (blue, orange,
aqua, yellow, magenta, green, violet); FP8 / FP4 use green / violet here
because the grey / brown in analyze.py fail the separation checks.
"""
from __future__ import annotations

import collections
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[1]
LOGS = ROOT / "run_logs" / "eagle3_search_20261103"
REPLAY = ROOT / "run_logs" / "eagle3_tree_replay"
SEPT = ROOT / "voyager_out" / "eagle3_search_20260907"
OUT = HERE / "out_acceptance_figs"

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"
PREC = [  # label in CSV, stage dir, display, colour, marker
    ("bf16", "ckpt16_bf16", "BF16", BLUE, "o"),
    ("fp8_oracle", "ckpt16_mxfp8_pot", "FP8", GREEN, "P"),
    ("int8_oracle", "ckpt16_mxint8_pot", "INT8", AQUA, "^"),
    ("nf4_oracle", "ckpt16_sphinx_mixed", "NF4/INT6", ORANGE, "s"),
    ("nvfp4_oracle", "ckpt16_nvfp4", "NVFP4", MAGENTA, "v"),
    ("fp4_oracle", "ckpt16_mxfp4_pot", "FP4", VIOLET, "X"),
]
LINE = dict(linewidth=2, markersize=7.5, markeredgecolor=SURFACE, markeredgewidth=1.2)
DATA = {}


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


def records(path):
    d = json.loads(Path(path).read_text())
    return d["records"] if d.get("status") == "complete" else []


def lengths(recs):
    return [s["raw_appended"] for r in recs for s in r["steps"]]


def fig_a():
    rows = list(csv.DictReader((HERE / "acceptance_checkpoints.csv").open()))
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    data = {"tokens_per_round": {}, "root_only_pct": {}}
    for label, stage, name, color, marker in PREC:
        pts = sorted((int(r["N"]), float(r["tokens_per_round"])) for r in rows if r["acceptance_precision"] == label)
        axs[0].plot(*zip(*pts), color=color, marker=marker, label=name, **LINE)
        data["tokens_per_round"][name] = pts
        zero = []
        for n, _ in pts:
            f = LOGS / stage / f"N{n}_D5_K10.json"
            if f.exists():
                ls = lengths(records(f))
                zero.append((n, 100 * sum(x == 1 for x in ls) / len(ls)))
        if zero:
            axs[1].plot(*zip(*zero), color=color, marker=marker, label=name, **LINE)
            data["root_only_pct"][name] = zero
    style(axs[0], "Accepted tokens rise with tree size, then flatten", "tree nodes N (incl. root); depth 5, top-K 10",
          "tokens per round (root included)")
    style(axs[1], "Rounds that accept nothing beyond the root", "tree nodes N (incl. root); depth 5, top-K 10", "% of rounds")
    for ax in axs:
        ax.set_xticks([16, 32, 64, 96, 128, 160])
    axs[0].legend(fontsize=8.5, frameon=False, ncol=2, loc="lower right")
    axs[1].legend(fontsize=8.5, frameon=False, ncol=2, loc="center right")
    fig.suptitle("EAGLE-3 on Llama-3.1-8B, target and drafter quantised alike; greedy acceptance, 16 MT-Bench questions",
                 fontsize=9, color=INK2, x=0.01, ha="left")
    DATA["A_tokens_vs_nodes"] = data
    save(fig, "A_tokens_vs_nodes.png")


def fig_b():
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    data = {}
    replay = []
    for d in (5, 6, 7, 8, 10):
        p = REPLAY / f"ckpt16_bf16_N64_D{d}_K10"
        if p.exists():
            t = n = 0
            for f in p.glob("q*.json"):
                q = json.loads(f.read_text())
                t += q["appended"]; n += q["rounds"]
            replay.append((d, t / n))
    live = {}
    for key, stage in (("greedy", "typ16_greedy_live"), ("typical", "typ16_typical_t07")):
        pts = []
        for d in (5, 7, 8):
            f = LOGS / stage / f"N64_D{d}_K10.json"
            if f.exists():
                recs = records(f)
                pts.append((d, sum(len(r["tokens"]) for r in recs) / sum(len(r["steps"]) for r in recs)))
        live[key] = pts
    ax = axs[0]
    if replay:
        ax.plot(*zip(*replay), color=BLUE, marker="o", linestyle="--", label="greedy, CPU replay of saved features", **LINE)
    if live["greedy"]:
        ax.plot(*zip(*live["greedy"]), color=BLUE, marker="o", label="greedy, live", **LINE)
    if live["typical"]:
        ax.plot(*zip(*live["typical"]), color=ORANGE, marker="s", label="typical (T 0.7), live", **LINE)
        d, v = live["typical"][-1]
        ax.annotate(f"{v:.2f}", (d, v), textcoords="offset points", xytext=(8, -3), fontsize=8.5, color=INK)
    if live["greedy"]:
        d, v = live["greedy"][-1]
        ax.annotate(f"{v:.2f}", (d, v), textcoords="offset points", xytext=(8, -3), fontsize=8.5, color=INK)
    style(ax, "64 nodes, top-K 10, BF16: depth pays under typical acceptance", "depth (drafter expansion levels)",
          "tokens per round (root included)")
    ax.set_xticks([5, 6, 7, 8, 10])
    ax.legend(fontsize=8.5, frameon=False, loc="center right")
    data["N64_K10_bf16"] = {"greedy_replay": replay, **{k + "_live": v for k, v in live.items()}}
    # September NF4 oracle screens: fixed (N, K), depth varied (6 questions, 128 tokens)
    sept = {}
    for name in ("quant_oracle_screen_summary.json", "quant_refine_summary.json"):
        f = SEPT / name
        if not f.exists():
            continue
        for c in json.loads(f.read_text())["candidates"]:
            cfg = c["config"]
            if "nodes" in cfg:
                sept[(cfg["nodes"], cfg["width"], cfg["depth"])] = c["all"]["tokens_per_step"]
    ax = axs[1]
    series = [((16, 4), BLUE, "o"), ((20, 4), ORANGE, "s"), ((24, 4), AQUA, "^"), ((24, 6), YELLOW, "D")]
    data["sept_nf4_oracle"] = {}
    for (n, k), color, marker in series:
        pts = sorted((d, v) for (nn, kk, d), v in sept.items() if (nn, kk) == (n, k))
        if len(pts) >= 2:
            ax.plot(*zip(*pts), color=color, marker=marker, label=f"{n} nodes, top-K {k}", **LINE)
            data["sept_nf4_oracle"][f"N{n}_K{k}"] = pts
    style(ax, "Small trees, greedy: each added level buys less", "depth (drafter expansion levels)",
          "tokens per round (root included)")
    ax.legend(fontsize=8.5, frameon=False, loc="lower right")
    ax.text(0.02, 0.97, "NF4/INT6 oracle replay\n6 questions x 128 tokens\n(September screens)", transform=ax.transAxes,
            fontsize=8, color=INK2, va="top")
    DATA["B_tokens_vs_depth"] = data
    save(fig, "B_tokens_vs_depth_iso_nodes.png")


def fig_c():
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9), sharey=True)
    data = {}
    for ax, d in zip(axs, (5, 7, 8)):
        g = LOGS / "typ16_greedy_live" / f"N64_D{d}_K10.json"
        t = LOGS / "typ16_typical_t07" / f"N64_D{d}_K10.json"
        if not (g.exists() and t.exists()):
            return
        top = d + 2
        xs = list(range(1, top + 1))
        w = 0.4
        for off, f, color, name in ((-w / 2, g, BLUE, "greedy"), (w / 2, t, ORANGE, "typical (T 0.7)")):
            ls = lengths(records(f))
            c = collections.Counter(ls)
            share = [100 * c.get(x, 0) / len(ls) for x in xs]
            ax.bar([x + off for x in xs], share, width=w, color=color, edgecolor=SURFACE, linewidth=1.5,
                   label=f"{name}: mean {sum(ls) / len(ls):.2f}")
            data[f"D{d}_{name.split()[0]}"] = dict(zip(xs, [round(s, 2) for s in share]))
        style(ax, f"depth {d}: tree holds at most {top} tokens", "tokens accepted in a round (root included)",
              "% of rounds" if d == 5 else "")
        ax.set_xticks(xs)
        ax.legend(fontsize=8.5, frameon=False, loc="upper left")
    fig.suptitle("Share of rounds by tokens accepted: typical acceptance moves rounds from the middle to the cap "
                 "(64 nodes, top-K 10, live BF16)", fontsize=9, color=INK2, x=0.01, ha="left")
    DATA["C_length_distribution_rule"] = data
    save(fig, "C_accepted_length_share_greedy_vs_typical.png")


def fig_d():
    fig, axs = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True, sharey=True)
    data = {}
    for ax, (label, stage, name, color, marker) in zip(axs.flat, PREC):
        f = LOGS / stage / "N64_D5_K10.json"
        if not f.exists():
            return
        ls = lengths(records(f))
        c = collections.Counter(ls)
        xs = list(range(1, 8))
        share = [100 * c.get(x, 0) / len(ls) for x in xs]
        ax.bar(xs, share, width=0.72, color=color, edgecolor=SURFACE, linewidth=1.5)
        for x, s in zip(xs, share):
            if x in (1, 7):
                ax.text(x, s + 1, f"{s:.0f}%", ha="center", fontsize=8, color=INK)
        style(ax, f"{name}: mean {sum(ls) / len(ls):.2f}", "", "")
        ax.set_xticks(xs)
        data[name] = dict(zip(xs, [round(s, 2) for s in share]))
    for ax in axs[1]:
        ax.set_xlabel("tokens accepted in a round (root included)", color=INK2, fontsize=9)
    for ax in axs[:, 0]:
        ax.set_ylabel("% of rounds", color=INK2, fontsize=9)
    fig.suptitle("Share of rounds by tokens accepted, by precision (64 nodes, depth 5, top-K 10, greedy, oracle replay); "
                 "7 is the cap", fontsize=9, color=INK2, x=0.01, ha="left")
    DATA["D_length_distribution_precision"] = data
    save(fig, "D_accepted_length_share_by_precision.png")


def replay_stats(d):
    """Per replay dir: ending shares, and per level (reach %, child-exists %, hit %)."""
    C = collections.Counter(); reach = collections.Counter(); exist = collections.Counter(); hit = collections.Counter(); n = 0
    for f in sorted(d.glob("q*.json")):
        for r in json.loads(f.read_text())["rounds_detail"]:
            par, sel, acc, ref = r["pool_parent"], set(r["selected"]), r["accepted"], r["reference_next"]
            a = len(acc); n += 1
            for k in range(1, a + 1):
                reach[k] += 1; exist[k] += 1; hit[k] += 1
            if a >= r["tree_max_depth"]:
                C["cap"] += 1; continue
            if a + 1 >= len(ref):
                C["end"] += 1; continue
            reach[a + 1] += 1
            last = acc[-1] if acc else -1
            if any(par[i] == last and i in sel for i in range(len(par))):
                exist[a + 1] += 1; C["wrong"] += 1
            else:
                C["ran_out"] += 1
    levels = [(k, 100 * reach[k] / n, 100 * exist[k] / reach[k], 100 * hit[k] / exist[k] if exist[k] else 0.0)
              for k in sorted(reach)]
    return {k: 100 * v / n for k, v in C.items()}, levels


def fig_e_f():
    stats = {}
    for d in (5, 6, 7, 8, 10):
        p = REPLAY / f"ckpt16_bf16_N64_D{d}_K10"
        if p.exists():
            stats[d] = replay_stats(p)
    if not stats:
        return
    fig, ax = plt.subplots(figsize=(7.6, 4))
    parts = [("cap", "accepted everything the tree had", BLUE), ("wrong", "tree offered a token, target chose another", ORANGE),
             ("ran_out", "accepted branch had no further node", AQUA), ("end", "end of the answer", YELLOW)]
    xs = list(range(len(stats)))
    bottom = [0.0] * len(stats)
    for key, name, color in parts:
        vals = [stats[d][0].get(key, 0.0) for d in stats]
        ax.bar(xs, vals, bottom=bottom, width=0.62, color=color, edgecolor=SURFACE, linewidth=2, label=name)
        for x, v, b in zip(xs, vals, bottom):
            if v >= 6:
                ax.text(x, b + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if color in (BLUE, ORANGE) else INK)
        bottom = [b + v for b, v in zip(bottom, vals)]
    style(ax, "Why a round ends: deeper trees trade the cap for misses", "depth (64 nodes, top-K 10, BF16 greedy, CPU replay)",
          "% of rounds")
    ax.set_xticks(xs, [str(d) for d in stats])
    ax.set_ylim(0, 100)
    ax.legend(fontsize=8.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    DATA["E_round_endings"] = {f"D{d}": {k: round(v, 2) for k, v in stats[d][0].items()} for d in stats}
    save(fig, "E_why_rounds_end_by_depth.png")

    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9))
    for d, color, marker in ((5, BLUE, "o"), (8, ORANGE, "s"), (10, AQUA, "^")):
        if d not in stats:
            continue
        lv = stats[d][1]
        axs[0].plot([k for k, *_ in lv], [r for _, r, _, _ in lv], color=color, marker=marker, label=f"depth {d}", **LINE)
        axs[1].plot([k for k, *_ in lv], [h for *_, h in lv], color=color, marker=marker, label=f"depth {d}", **LINE)
    style(axs[0], "Few rounds get deep: share of rounds that reach each level", "tree level (1 = first drafted token)", "% of rounds")
    style(axs[1], "Hit rate when the tree has a node at that level", "tree level (1 = first drafted token)", "% accepted")
    axs[1].set_ylim(60, 100)
    for ax in axs:
        ax.set_xticks(range(1, 12))
        ax.legend(fontsize=8.5, frameon=False)
    fig.suptitle("64 nodes, top-K 10, BF16 greedy, CPU replay", fontsize=9, color=INK2, x=0.01, ha="left")
    DATA["F_levels"] = {f"D{d}": [[k, round(r, 2), round(e, 2), round(h, 2)] for k, r, e, h in stats[d][1]] for d in stats}
    save(fig, "F_reach_and_hit_rate_by_level.png")


def fig_g():
    data = {}
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    order = None
    for ax, d in zip(axs, (5, 7)):
        cat = collections.defaultdict(lambda: [0, 0, 0, 0])
        for i, stage in ((0, "typ16_greedy_live"), (2, "typ16_typical_t07")):
            f = LOGS / stage / f"N64_D{d}_K10.json"
            if not f.exists():
                return
            for r in records(f):
                cat[r["category"]][i] += len(r["tokens"]); cat[r["category"]][i + 1] += len(r["steps"])
        vals = {k: (v[0] / v[1], v[2] / v[3]) for k, v in cat.items()}
        order = order or sorted(vals, key=lambda k: vals[k][1] / vals[k][0])
        ys = range(len(order))
        for y, k in zip(ys, order):
            g, t = vals[k]
            ax.plot([g, t], [y, y], color="#c9c8c3", linewidth=2, zorder=1)
            ax.text(t + 0.08, y, f"+{100 * (t / g - 1):.0f}%", va="center", fontsize=8.5, color=INK)
        ax.scatter([vals[k][0] for k in order], ys, s=70, color=BLUE, edgecolor=SURFACE, linewidth=1.2, zorder=2, label="greedy")
        ax.scatter([vals[k][1] for k in order], ys, s=70, color=ORANGE, marker="s", edgecolor=SURFACE, linewidth=1.2, zorder=2,
                   label="typical (T 0.7)")
        style(ax, f"depth {d}", "tokens per round (root included)", "")
        ax.grid(True, axis="x", color=GRID, linewidth=0.8)
        ax.grid(False, axis="y")
        ax.set_yticks(list(ys), order)
        ax.set_xlim(3.4, 8.6)
        data[f"D{d}"] = {k: [round(x, 3) for x in vals[k]] for k in order}
    axs[0].legend(fontsize=8.5, frameon=False, loc="lower right")
    fig.suptitle("Typical acceptance helps open-ended text most (64 nodes, top-K 10, live BF16, two questions per category)",
                 fontsize=9, color=INK2, x=0.01, ha="left")
    DATA["G_by_category"] = data
    save(fig, "G_tokens_by_category_greedy_vs_typical.png")


def main():
    OUT.mkdir(exist_ok=True)
    for f in (fig_a, fig_b, fig_c, fig_d, fig_e_f, fig_g):
        f()
    (OUT / "figure_data.json").write_text(json.dumps(DATA, indent=1) + "\n")
    print("wrote", OUT / "figure_data.json")


if __name__ == "__main__":
    main()
