#!/usr/bin/env python3
"""Figure-1-style view of quantization x speculative decoding on Sphinx.

Mirrors Figure 1 of "Speculative Decoding Meets Quantization" (Zhang et al.,
arXiv 2505.22179): per precision, a solid bar is the speedup from quantization
alone (AR decode, relative to BF16 AR of the same target family) and a hatched
extension is the additional speedup from speculative decoding; the annotation
above each hatched bar is the *relative* SD speedup at that precision.

Panels (a)/(b) are Vicuna-7B and Llama-3.1-8B. Panel (c) is the mechanism: the
Voyager target step latency as a function of verified tree width N, BF16 vs
Sphinx NF4/INT6, with the pure weight-streaming floors at 64 GB/s.

Everything is read from existing artifacts -- no new compiler runs:
  voyager_out/followups_steps1_3_ctx512_20260816/comparison.json
      official EAGLE-1 / Medusa-2 / EAGLE-3 + AR baselines, both precisions,
      and the Llama-3.1-8B + Llama-3.2-1B standard SD (k=5) reference
  voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235830/comparison.json
      Vicuna-7B target latency vs N for BF16 and Sphinx quantized

Hardware basis (August): 64 GB/s DRAM, 64x64 array, 1 GHz, context 512.
Acceptance comes from FP16 GPU MT-Bench runs and is applied unchanged to the
quantized schedules (quantized acceptance was not measured on this basis).

Usage:
    python tools/plot_quant_sd_interaction.py
Writes docs/plots/quant_sd_interaction_fig1_style.png and .csv.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FOLLOWUPS = ROOT / "voyager_out/followups_steps1_3_ctx512_20260816/comparison.json"
VICUNA_SWEEP = (
    ROOT
    / "voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235547/comparison.json"
)
VICUNA_SWEEP_FINAL = (
    ROOT
    / "voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235830/comparison.json"
)
OUT_PNG = ROOT / "docs/plots/quant_sd_interaction_fig1_style.png"
OUT_CSV = ROOT / "docs/plots/quant_sd_interaction_fig1_style.csv"

DRAM_GBS = 64.0

# Validated two-slot categorical palette (dataviz reference palette, light).
COLOR = {"bf16": "#2a78d6", "sphinx_quantized": "#eb6834"}
LABEL = {"bf16": "BF16", "sphinx_quantized": "Sphinx NF4/INT6"}
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e6e5e1"
SURFACE = "#fcfcfb"


def load_bars() -> dict[str, list[dict]]:
    """Return {family: [row, ...]} with speedups relative to BF16 AR."""
    data = json.loads(FOLLOWUPS.read_text())
    rows = {r["method"] + "|" + r["precision"]: r for r in data["results"]}
    sd = data["llama_standard_sd_reference"]

    families: dict[str, list[dict]] = {"Vicuna-7B": [], "Llama-3.1-8B": []}

    def ar_ms(method: str, precision: str) -> float:
        return rows[f"{method}|{precision}"]["normal_baseline_ms"]

    # Vicuna family: AR + Medusa-2 (N=64) + EAGLE-1 (N=26).
    bf16_ar = 1000.0 / ar_ms("official_eagle1", "bf16")
    for precision in ("bf16", "sphinx_quantized"):
        ar = 1000.0 / ar_ms("official_eagle1", precision)
        families["Vicuna-7B"].append(
            dict(method="AR", precision=precision, tok_s=ar, ar_tok_s=ar, ref_tok_s=bf16_ar, config="N=1")
        )
        for method, key, cfg in (("Medusa-2", "official_medusa2", "N=64"), ("EAGLE-1", "official_eagle1", "N=26")):
            r = rows[f"{key}|{precision}"]
            families["Vicuna-7B"].append(
                dict(method=method, precision=precision, tok_s=r["tokens_per_second"], ar_tok_s=ar,
                     ref_tok_s=bf16_ar, config=cfg, tokens_per_step=r["tokens_per_step"], step_ms=r["step_ms"])
            )

    # Llama family: AR + standard SD (Llama-3.2-1B draft, k=5) + EAGLE-3 (N=60).
    bf16_ar = 1000.0 / ar_ms("official_eagle3", "bf16")
    for precision in ("bf16", "sphinx_quantized"):
        ar = 1000.0 / ar_ms("official_eagle3", precision)
        families["Llama-3.1-8B"].append(
            dict(method="AR", precision=precision, tok_s=ar, ar_tok_s=ar, ref_tok_s=bf16_ar, config="N=1")
        )
        s = sd[precision]
        families["Llama-3.1-8B"].append(
            dict(method="Std. SD", precision=precision, tok_s=s["tokens_per_second"], ar_tok_s=ar,
                 ref_tok_s=bf16_ar, config="k=5\n1B draft", tokens_per_step=s["tokens_per_step"], step_ms=s["step_latency_ms"])
        )
        r = rows[f"official_eagle3|{precision}"]
        families["Llama-3.1-8B"].append(
            dict(method="EAGLE-3", precision=precision, tok_s=r["tokens_per_second"], ar_tok_s=ar,
                 ref_tok_s=bf16_ar, config="N=60", tokens_per_step=r["tokens_per_step"], step_ms=r["step_ms"])
        )

    for fam in families.values():
        for row in fam:
            row["speedup_vs_bf16_ar"] = row["tok_s"] / row["ref_tok_s"]
            row["quant_only_speedup"] = row["ar_tok_s"] / row["ref_tok_s"]
            row["sd_relative_speedup"] = row["tok_s"] / row["ar_tok_s"]
    return families


def load_latency_curve() -> dict[str, list[tuple[int, float]]]:
    path = VICUNA_SWEEP_FINAL if VICUNA_SWEEP_FINAL.exists() else VICUNA_SWEEP
    d = json.loads(path.read_text())
    bf16 = [(p["tree_nodes"], p["bf16_target_ms"]) for p in d["points"]]
    quant = [(p["tree_nodes"], p["quant_target_ms"]) for p in d["points"]]
    weight_bytes = {
        "bf16": 13214758928,  # vicuna_bf16_decode_ctx512_20260813-220519/summary.md
        "sphinx_quantized": d["quantized_target_details"][0]["dram_weight_bytes"],
    }
    return {"bf16": bf16, "sphinx_quantized": quant, "weight_bytes": weight_bytes}


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def draw_bars(ax, rows: list[dict], title: str) -> None:
    methods = []
    for r in rows:
        if r["method"] not in methods:
            methods.append(r["method"])
    precisions = ["bf16", "sphinx_quantized"]
    width, pitch, group_gap = 0.74, 1.0, 0.9
    ymax = 0.0
    xt = ax.get_xaxis_transform()  # x in data, y in axes fraction
    for gi, precision in enumerate(precisions):
        x0 = gi * (len(methods) * pitch + group_gap)
        for mi, method in enumerate(methods):
            r = next(x for x in rows if x["method"] == method and x["precision"] == precision)
            x = x0 + mi * pitch
            base = r["quant_only_speedup"]
            top = r["speedup_vs_bf16_ar"]
            c = COLOR[precision]
            ax.bar(x, base, width, color=c, linewidth=0, zorder=3)
            if method != "AR":
                ax.bar(x, top - base, width, bottom=base + 0.02, color=c, alpha=0.35, hatch="///",
                       edgecolor=c, linewidth=0, zorder=3)
                ax.text(x, top + 0.08, f"SD x{r['sd_relative_speedup']:.2f}", ha="center", va="bottom",
                        fontsize=8.5, color=TEXT)
            else:
                ax.text(x, top + 0.08, f"{base:.2f}x", ha="center", va="bottom", fontsize=8.5, color=TEXT)
            ax.text(x, -0.03, f"{method}\n{r['config']}", ha="center", va="top", fontsize=8, color=MUTED,
                    linespacing=1.15, transform=xt)
            ymax = max(ymax, top)
        xc = x0 + (len(methods) - 1) * pitch / 2
        ax.text(xc, -0.21, LABEL[precision], ha="center", va="top", fontsize=10, color=COLOR[precision],
                fontweight="bold", transform=xt)
    ax.set_xticks([])
    ax.set_xlim(-0.6, 2 * len(methods) * pitch + group_gap - pitch + 0.6)
    ax.set_ylim(0, ymax * 1.18)
    ax.set_ylabel("Speedup vs BF16 autoregressive decode", fontsize=9, color=MUTED)
    ax.set_title(title, fontsize=11, color=TEXT, loc="left")
    ax.axhline(1.0, color=MUTED, linewidth=0.8, zorder=2)


def draw_curve(ax, curve: dict) -> None:
    for precision in ("bf16", "sphinx_quantized"):
        pts = curve[precision]
        xs = [n for n, _ in pts]
        ys = [ms for _, ms in pts]
        c = COLOR[precision]
        ax.plot(xs, ys, color=c, linewidth=2, marker="o", markersize=5, markeredgecolor=SURFACE,
                markeredgewidth=1.5, zorder=3)
        floor_ms = curve["weight_bytes"][precision] / (DRAM_GBS * 1e6)
        ax.axhline(floor_ms, color=c, linewidth=1, linestyle=(0, (4, 3)), alpha=0.7, zorder=2)
        va, dy = ("top", -4) if precision == "bf16" else ("bottom", 4)
        ax.text(2 if precision == "bf16" else 40, floor_ms + dy, f"{LABEL[precision]} weight-stream floor @ {DRAM_GBS:.0f} GB/s: {floor_ms:.0f} ms",
                ha="left", va=va, fontsize=7.5, color=c)
        ax.text(xs[-1] + 3, ys[-1], f"{LABEL[precision]}\n{ys[-1] / ys[0]:.2f}x its N=1 cost", ha="left",
                va="center", fontsize=8, color=c)
    q = curve["sphinx_quantized"]
    ax.annotate(f"N=1 -> N=4 jump: {q[0][1]:.0f} -> {q[1][1]:.0f} ms\n(GEMV path -> matrix-array path)",
                xy=(q[1][0], q[1][1]), xytext=(40, 100), textcoords="data", fontsize=7.5, color=MUTED,
                va="center", arrowprops=dict(arrowstyle="-", color=MUTED, linewidth=0.8))
    ax.set_xlim(0, 175)
    ax.set_xlabel("Verified tokens per target forward, N (tree nodes)", fontsize=9, color=MUTED)
    ax.set_ylabel("Target step latency (ms), Vicuna-7B", fontsize=9, color=MUTED)
    ax.set_title("(c) Why: memory floor drops, per-token compute stays",
                 fontsize=11, color=TEXT, loc="left")
    ax.set_ylim(0, 380)


def main() -> None:
    families = load_bars()
    curve = load_latency_curve()

    fig = plt.figure(figsize=(15, 5.4), facecolor=SURFACE)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.25], wspace=0.28, left=0.05, right=0.985,
                          top=0.80, bottom=0.2)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[0, 2])
    for ax in (ax_a, ax_b, ax_c):
        style_axes(ax)

    draw_bars(ax_a, families["Vicuna-7B"], "(a) Vicuna-7B: Medusa-2 and EAGLE-1")
    draw_bars(ax_b, families["Llama-3.1-8B"], "(b) Llama-3.1-8B: standard SD and EAGLE-3")
    draw_curve(ax_c, curve)

    handles = [
        Patch(facecolor=COLOR["bf16"], label="quantization alone (AR decode), BF16"),
        Patch(facecolor=COLOR["sphinx_quantized"], label="quantization alone (AR decode), Sphinx NF4/INT6"),
        Patch(facecolor="#bbbbbb", alpha=0.5, hatch="///", edgecolor="#777777", label="additional speedup from speculative decoding"),
    ]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.985, 0.985), ncol=1, fontsize=8.5,
               frameon=False)
    fig.text(0.05, 0.965, "Quantization x speculative decoding on Sphinx (Figure-1 style, after Zhang et al. 2025)",
             fontsize=13, color=TEXT, fontweight="bold", va="top")
    fig.text(0.05, 0.915,
             "Voyager schedule projections: 64 GB/s DRAM, 64x64 array, 1 GHz, context 512. Bars = tok/s relative to the "
             "family's BF16 AR decode.\nAcceptance from FP16 GPU MT-Bench runs (applied unchanged to quantized schedules). "
             "Not silicon measurements.",
             fontsize=8.5, color=MUTED, va="top", linespacing=1.4)

    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=200, facecolor=SURFACE)

    with OUT_CSV.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["family", "method", "config", "precision", "tokens_per_step", "step_ms", "tok_s",
                    "ar_tok_s_same_precision", "quant_only_speedup", "sd_relative_speedup", "speedup_vs_bf16_ar"])
        for fam, rows in families.items():
            for r in rows:
                w.writerow([fam, r["method"].replace("\n", " "), r["config"].replace("\n", " "), r["precision"],
                            f"{r.get('tokens_per_step', 1.0):.4f}", f"{r.get('step_ms', 1000.0 / r['tok_s']):.3f}",
                            f"{r['tok_s']:.3f}", f"{r['ar_tok_s']:.3f}", f"{r['quant_only_speedup']:.3f}",
                            f"{r['sd_relative_speedup']:.3f}", f"{r['speedup_vs_bf16_ar']:.3f}"])
        w.writerow([])
        w.writerow(["curve", "precision", "tree_nodes", "target_ms", "ratio_to_N1"])
        for precision in ("bf16", "sphinx_quantized"):
            n1 = curve[precision][0][1]
            for n, ms in curve[precision]:
                w.writerow(["vicuna_target", precision, n, f"{ms:.3f}", f"{ms / n1:.3f}"])

    for fam, rows in families.items():
        print(fam)
        for r in rows:
            print(f"  {r['method'].replace(chr(10), ' '):22s} {r['config']:5s} {r['precision']:16s} "
                  f"tok/s={r['tok_s']:6.2f}  quant-only={r['quant_only_speedup']:.2f}x  "
                  f"SD-rel={r['sd_relative_speedup']:.2f}x  vs-BF16-AR={r['speedup_vs_bf16_ar']:.2f}x")
    print(f"wrote {OUT_PNG}\nwrote {OUT_CSV}")


if __name__ == "__main__":
    main()
