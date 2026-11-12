"""Turn ``runs/*/summary.json`` + ``acceptance.csv`` + ``methods.json`` into
SpecMQuant-style Figure 2 panels, Figure 1 bars, the bandwidth sweep, and a
September-29 comparison.  Needs only the standard library; matplotlib is
optional and only adds the PNGs.

Definitions (all latencies are Voyager estimates, ms):

  target(p, N, bw)   extrapolated_full_model_ms of the target step
  ratio(p, N)        target(p, N) / target(p, 1)                 -> panel (b)
  round(p, cfg)      per methods.json, e.g. EAGLE-3:
                     target(p, N) + depth * frontier(p, K) + carry(p, 4) + controller
  tok/s(p, cfg)      1000 * tokens_per_round / round(p, cfg)
  speedup(p, cfg)    tok/s(p, cfg) / (1000 / target(p, 1))       relative, same-precision baseline
  speedup_vs_bf16_seq(p, cfg)  tok/s(p, cfg) / (1000 / target(bf16, 1))  -> panel (c), SpecMQuant's definition
  quant_only(p)      target(bf16, 1) / target(p, 1)              -> Figure 1 solid bar
  with_sd(p, cfg)    quant_only(p) * speedup(p, cfg)             -> Figure 1 hatched top

Every borrowed or interpolated input is flagged in the CSV ``flags`` column
and repeated in summary.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

PREC_ORDER = ["bf16", "nf4", "int8", "w4a16", "nvfp4", "fp8", "fp4"]
LABELS = {"bf16": "BF16", "nf4": "NF4/INT6 (Sphinx)", "int8": "INT8 (W8A8 analog)",
          "w4a16": "W4A16 analog", "nvfp4": "NVFP4", "fp8": "FP8 E4M3 (mx, pot)", "fp4": "FP4 E2M1 (mx, pot)"}
# Fixed categorical order (never cycled): blue, orange, aqua, yellow, magenta, grey, brown.
COLORS = {"bf16": "#2a78d6", "nf4": "#eb6834", "int8": "#1baf7a", "w4a16": "#eda100", "nvfp4": "#e87ba4",
          "fp8": "#6b6b6b", "fp4": "#8c5a2b"}
PLAIN_LABELS = {"bf16": "BF16", "nf4": "NF4/INT6", "int8": "INT8", "w4a16": "W4A16", "nvfp4": "NVFP4",
                "fp8": "FP8", "fp4": "FP4"}   # presentation labels: no method / analog tags
MARKERS = {"bf16": "o", "nf4": "s", "int8": "^", "w4a16": "D", "nvfp4": "v", "fp8": "P", "fp4": "X"}


def acceptance_label(p):
    """The acceptance_precision label a cost-side precision joins to."""
    return "bf16" if p == "bf16" else f"{p}_oracle"


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
VARIANT = re.compile(r"_c(\d+)(f?)$")   # iso-area runs: target_<p>_n<N>_r256_c<cols>[f]


def load_runs(runs: Path, residual_length: int | None = 128, variants: dict | None = None) -> list[dict]:
    """Completed ``runs/*/summary.json`` rows.  Target runs compiled with a
    different KIVI residual chunk than ``residual_length`` are left out (the
    ``*_r256`` family exists so N=160 can compile); drafter runs carry no
    residual and always load.  ``variants`` maps a target precision to the
    run-name suffix it should take (``""`` = the 64x64 runs, ``"_c128"`` =
    the iso-area 64x128 array, ``"_c256f"`` = 64x256 with the feed scaled);
    unmapped precisions take the 64x64 runs."""
    variants = variants or {}
    rows = []
    for d in sorted(runs.iterdir()) if runs.exists() else []:
        s = d / "summary.json"
        if not s.exists():
            continue
        js = json.loads(s.read_text())
        if js.get("status") != "complete":
            continue
        if (residual_length is not None and js["kind"] == "target"
                and js.get("residual_length", 128) != residual_length):
            continue
        m = VARIANT.search(d.name)
        variant = m.group(0) if m else ""
        if js["kind"] == "target" and variant != variants.get(js["precision"], ""):
            continue
        hwc = js.get("hardware", {})
        rows.append({
            "name": d.name, "kind": js["kind"], "precision": js["precision"], "tokens": js["tokens"],
            "bandwidth": float(hwc.get("dram_bandwidth", 64.0)), "layers": js.get("probe_layers", 1),
            "ms": js.get("extrapolated_full_model_ms", js["latency_ms"]),
            "dram_weight_MB": js.get("dram_weight_bytes", 0) / 1e6,
            "dram_read_MB": js.get("dram_read_bytes", 0) / 1e6,
            "busy_dram_frac": (js.get("busy_dram", 0) / js["total_cycles"]) if js.get("total_cycles") else None,
            "busy_compute_frac": (js.get("busy_compute", 0) / js["total_cycles"]) if js.get("total_cycles") else None,
            "dispatch": js.get("gemm_dispatch_counts", {}),
            "compiler_commit": js.get("compiler_commit"),
            "residual_length": js.get("residual_length"), "variant": variant,
            "array": list(hwc.get("pe_array_size", [64, 64])),
        })
    return rows


class Targets:
    """target(p, N, bw) with linear interpolation across compiled N."""

    def __init__(self, rows, kind="target", layers=1):
        self.t = defaultdict(dict)  # (p, bw) -> {N: ms}
        for r in rows:
            if r["kind"] == kind and r["layers"] == layers:
                self.t[(r["precision"], r["bandwidth"])][r["tokens"]] = r["ms"]

    def precisions(self, bw=64.0):
        return [p for p in PREC_ORDER if (p, bw) in self.t and 1 in self.t[(p, bw)]]

    def sizes(self, p, bw=64.0):
        return sorted(self.t.get((p, bw), {}))

    def get(self, p, n, bw=64.0):
        """Returns (ms, flag). flag '' exact, 'interp' linear, None missing."""
        table = self.t.get((p, bw), {})
        if n in table:
            return table[n], ""
        lo = [k for k in table if k < n]
        hi = [k for k in table if k > n]
        if not lo or not hi:
            return None, None
        a, b = max(lo), min(hi)
        ms = table[a] + (table[b] - table[a]) * (n - a) / (b - a)
        return ms, f"interp({a},{b})"


def load_acceptance(path: Path) -> list[dict]:
    out = []
    with path.open() as f:
        for row in csv.DictReader(f):
            for k in ("N", "depth", "width"):
                row[k] = int(row[k]) if row[k] else None
            for k in ("drafts_per_round", "tokens_per_round"):
                row[k] = float(row[k]) if row[k] else None
            out.append(row)
    return out


# --------------------------------------------------------------------------
# Panels
# --------------------------------------------------------------------------
def panel_b(T: Targets, bw=64.0) -> list[dict]:
    rows = []
    for p in T.precisions(bw):
        t1 = T.get(p, 1, bw)[0]
        for n in T.sizes(p, bw):
            ms = T.get(p, n, bw)[0]
            rows.append({"precision": p, "bandwidth": bw, "N": n, "target_ms": round(ms, 3),
                         "ratio": round(ms / t1, 4), "seq_tok_s": round(1000 / t1, 3)})
    return rows


def pick_acceptance(acc, method, cfg, p):
    """The acceptance row for target precision p (methods.json policy)."""
    same = [r for r in acc if r["method"] == method and r["N"] == cfg["N"]
            and (cfg.get("depth") is None or r["depth"] == cfg.get("depth"))
            and (cfg.get("width") is None or r["width"] == cfg.get("width"))]
    want = acceptance_label(p)
    exact = [r for r in same if r["acceptance_precision"] == want]
    if exact:
        return exact[0], "" if p == "bf16" else "oracle"
    # No measurement at this quantized precision: the NF4 oracle row stands
    # in, then BF16.  A BF16 target never borrows a quantized-basis row.
    if p == "bf16":
        return None, None
    for label, flag in (("nf4_oracle", "borrowed_nf4_acceptance;oracle"), ("bf16", "borrowed_bf16_acceptance")):
        fallback = [r for r in same if r["acceptance_precision"] == label]
        if fallback:
            return fallback[0], flag
    return None, None


def drafter_ms(rows, kind, p, width):
    """EAGLE drafter piece at precision p, else the nf4 one (flagged)."""
    for prec, flag in ((p, ""), ("nf4", "borrowed_nf4_drafter"), ("bf16", "borrowed_bf16_drafter")):
        for r in rows:
            if r["kind"] == kind and r["precision"] == prec and r["tokens"] == width:
                return r["ms"], flag
    return None, None


def compose_round(rows, T, methods, acc_row, p, bw=64.0):
    """Returns (round_ms, parts dict, flags list) or (None, ...)."""
    flags, parts = [], {}
    m = acc_row["method"]
    if m == "eagle3":
        spec = methods["eagle3"]
        tgt, f = T.get(p, acc_row["N"], bw)
        if tgt is None:
            return None, {}, ["missing target"]
        if f:
            flags.append(f)
        fr, f2 = drafter_ms(rows, "eagle3_frontier", p, acc_row["width"])
        ca, f3 = drafter_ms(rows, "eagle3_carry", p, spec["carry_width"])
        if fr is None or ca is None:
            return None, {}, ["missing drafter frontier/carry"]
        flags += [x for x in (f2, f3) if x]
        parts = {"target_ms": tgt, "draft_ms": acc_row["depth"] * fr, "carry_ms": ca,
                 "controller_ms": spec.get("controller_ms", 0.0)}
    elif m == "chain_sd":
        k = acc_row["depth"]
        tgt, f = T.get(p, k + 1, bw)
        if tgt is None:
            return None, {}, ["missing target"]
        if f:
            flags.append(f)
        dr, f2 = drafter_ms(rows, "draft", p, 1)
        if dr is None:
            return None, {}, ["missing 1B draft"]
        if f2:
            flags.append(f2)
        parts = {"target_ms": tgt, "draft_ms": k * dr, "carry_ms": 0.0, "controller_ms": 0.0}
    else:
        return None, {}, [f"unknown method {m}"]
    return sum(parts.values()), parts, flags


def panel_c(rows, T, acc, methods, bw=64.0) -> list[dict]:
    out = []
    tb = T.get("bf16", 1, bw)[0]  # BF16 sequential baseline for the paper's panel (c)
    for p in T.precisions(bw):
        t1 = T.get(p, 1, bw)[0]
        seen = set()
        for a in acc:
            key = (a["method"], a["N"], a["depth"], a["width"])
            if key in seen:
                continue
            cfg = {"N": a["N"], "depth": a["depth"], "width": a["width"]}
            row, aflag = pick_acceptance(acc, a["method"], cfg, p)
            if row is None:
                continue
            seen.add(key)
            total, parts, flags = compose_round(rows, T, methods, row, p, bw)
            if total is None:
                continue
            if aflag:
                flags.append(aflag)
            tok_s = 1000 * row["tokens_per_round"] / total
            out.append({"precision": p, "method": a["method"], "N": a["N"], "depth": a["depth"],
                        "width": a["width"], "tokens_per_round": row["tokens_per_round"],
                        "acceptance_precision": row["acceptance_precision"],
                        **{k: round(v, 3) for k, v in parts.items()},
                        "round_ms": round(total, 3), "verify_ratio": round(parts["target_ms"] / t1, 4),
                        "tok_s": round(tok_s, 3), "seq_tok_s": round(1000 / t1, 3),
                        "speedup": round(tok_s * t1 / 1000, 4),
                        "speedup_vs_bf16_seq": round(tok_s * tb / 1000, 4) if tb else None,
                        "break_even_tokens": round(total / t1, 3), "flags": ";".join(flags)})
    return out


def figure1(T, c_rows, methods, bw=64.0) -> list[dict]:
    out = []
    tb = T.get("bf16", 1, bw)[0]
    if tb is None:
        return out
    for p in T.precisions(bw):
        q = tb / T.get(p, 1, bw)[0]
        for cfg in methods["figure1_configs"]:
            hit = [r for r in c_rows if r["precision"] == p and r["method"] == cfg["method"]
                   and r["N"] == cfg["N"] and r["depth"] == cfg.get("depth", r["depth"])
                   and r["width"] == cfg.get("width", r["width"])]
            if not hit:
                continue
            r = hit[0]
            out.append({"precision": p, "method": cfg["method"], "N": cfg["N"],
                        "quant_only_speedup": round(q, 4), "sd_relative_speedup": r["speedup"],
                        "total_speedup_vs_bf16_seq": round(q * r["speedup"], 4),
                        "naive_product_if_multiplicative": round(q * [x for x in c_rows if x["precision"] == "bf16"
                                                                       and x["method"] == cfg["method"] and x["N"] == cfg["N"]][0]["speedup"], 4)
                        if any(x["precision"] == "bf16" and x["method"] == cfg["method"] and x["N"] == cfg["N"] for x in c_rows) else None,
                        "flags": r["flags"]})
    return out


def bandwidth_table(rows) -> list[dict]:
    T = Targets(rows)
    out = []
    for (p, bw), table in sorted(T.t.items()):
        if 1 not in table:
            continue
        for n in sorted(table):
            out.append({"precision": p, "bandwidth": bw, "N": n, "target_ms": round(table[n], 3),
                        "ratio": round(table[n] / table[1], 4)})
    return out


def sept_compare(rows, sept_runs: Path) -> list[dict]:
    """Old (snapshot 67a0e907) vs new, same precision/N/bandwidth, 1 layer."""
    if not sept_runs.exists():
        return []
    old = {}
    for d in sept_runs.iterdir():
        m, s = d / "manifest.json", d / "summary.json"
        if not (m.exists() and s.exists()):
            continue
        mj, sj = json.loads(m.read_text()), json.loads(s.read_text())
        if mj.get("kind") != "target" or mj.get("layers", 1) != 1 or sj.get("status") != "complete":
            continue
        old[(mj["precision"], float(mj.get("bandwidth", 64)), mj["tokens"])] = sj["extrapolated_full_model_ms"]
    out = []
    for r in rows:
        if r["kind"] != "target" or r["layers"] != 1:
            continue
        key = (r["precision"], r["bandwidth"], r["tokens"])
        if key in old:
            out.append({"precision": key[0], "bandwidth": key[1], "N": key[2],
                        "sept29_ms": round(old[key], 3), "now_ms": round(r["ms"], 3),
                        "now_over_sept": round(r["ms"] / old[key], 4)})
    return sorted(out, key=lambda x: (x["precision"], x["bandwidth"], x["N"]))


# --------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------
def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def md_table(rows, cols):
    if not rows:
        return "_none_\n"
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    body = "".join("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |\n" for r in rows)
    return head + body


def write_summary(out: Path, rows, b, c, f1, bwt, sept, methods, T, bw=64.0):
    L = ["# Figure 2 / Figure 1 on Sphinx, calibrated Voyager\n",
         "All latencies are Voyager cost-model estimates (ms). Seeded random weights, one layer "
         "extrapolated x32 unless noted, 1024-token prefix, 2048-slot cache, no KIVI.\n"]
    commits = sorted({r["compiler_commit"] for r in rows if r.get("compiler_commit")})
    L.append(f"Compiler commit(s): {', '.join(commits) or 'unknown'}\n")
    L.append("\n## Headline: the N=1 -> N=2 step\n")
    for p in T.precisions(bw):
        t1, t2 = T.get(p, 1, bw)[0], T.get(p, 2, bw)[0]
        if t1 and t2:
            L.append(f"- {LABELS[p]}: N=1 {t1:.2f} ms, N=2 {t2:.2f} ms, ratio {t2 / t1:.3f}\n")
    disp = [(r["name"], r["dispatch"]) for r in rows if r["kind"] == "target" and r["tokens"] in (1, 2) and r["layers"] == 1]
    if disp:
        L.append("\nGEMM dispatch (units the cost model priced each GEMM on):\n")
        for name, d in disp:
            L.append(f"- {name}: {d}\n")
    L.append(f"\n## Panel (b): verification / decoding ratio, {bw:g} GB/s\n")
    L.append(md_table(b, ["precision", "N", "target_ms", "ratio"]))
    L.append("\n## Panel (a)+(c): acceptance joined to cost\n")
    L.append(f"Round composition: EAGLE-3 = {methods['eagle3']['round']} (carry width "
             f"{methods['eagle3']['carry_width']}, controller {methods['eagle3'].get('controller_ms', 0)} ms); "
             f"chain SD = {methods['chain_sd']['round']}.\n\n")
    L.append(md_table(c, ["precision", "method", "N", "depth", "width", "tokens_per_round", "acceptance_precision",
                          "target_ms", "draft_ms", "carry_ms", "round_ms", "verify_ratio", "tok_s", "seq_tok_s",
                          "speedup", "speedup_vs_bf16_seq", "break_even_tokens", "flags"]))
    L.append("\n## Figure 1: quantization alone vs quantization + SD (vs BF16 sequential)\n")
    L.append(md_table(f1, ["precision", "method", "N", "quant_only_speedup", "sd_relative_speedup",
                           "total_speedup_vs_bf16_seq", "naive_product_if_multiplicative", "flags"]))
    if bwt:
        L.append("\n## Bandwidth sweep: ratio vs N per DRAM GB/s\n")
        L.append(md_table(bwt, ["precision", "bandwidth", "N", "target_ms", "ratio"]))
    if sept:
        L.append("\n## September 29 (snapshot 67a0e907) vs now\n")
        L.append(md_table(sept, ["precision", "bandwidth", "N", "sept29_ms", "now_ms", "now_over_sept"]))
    L.append("\n## Flags\n- `oracle`: quantized-target acceptance is oracle replay against a sequential NF4 target "
             "(live packed-tree verification diverged 6/6).\n- `borrowed_*`: the input at that precision was not "
             "compiled/measured; the named substitute was used.\n- `interp(a,b)`: target latency linearly "
             "interpolated between compiled sizes a and b.\n")
    (out / "summary.md").write_text("".join(L))


def plots(out: Path, b, c, f1, bwt, acc=(), only=None, suffix="", plain=False, bw=64.0):
    """PNGs.  ``only`` restricts panels (b), (c) and Figure 1 to those
    precisions (panel (a) always shows every measured acceptance curve);
    ``suffix`` names the files (``fig2<suffix>.png``), so a filtered set can
    sit beside the full one.  ``plain`` uses PLAIN_LABELS and drops the
    live / oracle tags from panel (a).  The bandwidth sweep is drawn only
    unfiltered."""
    labels = PLAIN_LABELS if plain else LABELS
    if only:
        b = [r for r in b if r["precision"] in only]
        c = [r for r in c if r["precision"] in only]
        f1 = [r for r in f1 if r["precision"] in only]
        bwt = []
    try:
        import matplotlib  # noqa: PLC0415
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        print("matplotlib not installed; skipping PNGs")
        return
    style = dict(linewidth=1.8, markersize=6)

    def axes_style(ax):
        ax.grid(True, color="#e6e5e1", linewidth=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    # Figure 2: three panels, shared x = N (tree size incl. root).
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for p in PREC_ORDER:
        pb = [r for r in b if r["precision"] == p]
        if pb:
            axs[1].plot([r["N"] for r in pb], [r["ratio"] for r in pb], color=COLORS[p], marker=MARKERS[p],
                        label=labels[p], **style)
        pc = sorted([r for r in c if r["precision"] == p and r["method"] == "eagle3"], key=lambda r: r["N"])
        if pc:
            axs[2].plot([r["N"] for r in pc], [r["speedup_vs_bf16_seq"] or r["speedup"] for r in pc],
                        color=COLORS[p], marker=MARKERS[p],
                        label=labels[p], **style)
    # Panel (a) draws every precision that has its own acceptance rows (one
    # line per label, first row per N wins), measured or not costed.
    for p in PREC_ORDER:
        seen, pa = set(), []
        for r in sorted(acc, key=lambda r: r["N"]):
            if r["method"] == "eagle3" and r["acceptance_precision"] == acceptance_label(p) and r["N"] not in seen:
                seen.add(r["N"])
                pa.append(r)
        if pa:
            tag = "live" if p == "bf16" else "oracle"
            axs[0].plot([r["N"] for r in pa], [r["tokens_per_round"] for r in pa], color=COLORS[p],
                        marker=MARKERS[p], label=labels[p] if plain else f"{LABELS[p]} target ({tag})", **style)
    for ax, title, ylab in zip(axs, ("(a) Accepted length (EAGLE-3, Llama-3.1-8B-Instruct)",
                                     f"(b) Verification / decoding (Sphinx, {bw:g} GB/s)",
                                     "(c) Speedup vs BF16 sequential (SpecMQuant definition)"),
                               ("output tokens / round", "ratio", "speedup")):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("rows per target pass N (incl. root)")
        ax.set_ylabel(ylab)
        axes_style(ax)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(out / f"fig2{suffix}.png", dpi=160)
    plt.close(fig)

    # Figure 1: stacked bars per precision at each figure1 config.
    if f1:
        configs = sorted({(r["method"], r["N"]) for r in f1})
        fig, axs = plt.subplots(1, len(configs), figsize=(4.2 * len(configs), 3.8), squeeze=False)
        for ax, (m, n) in zip(axs[0], configs):
            rows = [r for r in f1 if r["method"] == m and r["N"] == n]
            xs = range(len(rows))
            for i, r in enumerate(rows):
                p = r["precision"]
                ax.bar(i, r["quant_only_speedup"], color=COLORS[p], width=0.6, edgecolor="white", linewidth=2)
                ax.bar(i, r["total_speedup_vs_bf16_seq"] - r["quant_only_speedup"], bottom=r["quant_only_speedup"],
                       color=COLORS[p], alpha=0.45, hatch="//", width=0.6, edgecolor="white", linewidth=2)
                ax.text(i, r["total_speedup_vs_bf16_seq"] + 0.08, f"x{r['sd_relative_speedup']:.2f}",
                        ha="center", fontsize=9, color="#333")
                ax.text(i, r["quant_only_speedup"] / 2, f"{r['quant_only_speedup']:.1f}", ha="center",
                        va="center", fontsize=8, color="white")
            ax.set_xticks(list(xs), [labels[r["precision"]].replace(" (", "\n(") for r in rows],
                          fontsize=8)
            ax.set_ylabel("speedup vs BF16 sequential")
            ax.set_title(f"{m} N={n}: solid = quantization, hatched = + SD", fontsize=9)
            axes_style(ax)
        fig.tight_layout()
        fig.savefig(out / f"fig1{suffix}.png", dpi=160)
        plt.close(fig)

    # Bandwidth sweep: ratio vs N, one panel per precision, one line per GB/s.
    if bwt:
        precs = [p for p in PREC_ORDER if any(r["precision"] == p for r in bwt)]
        fig, axs = plt.subplots(1, len(precs), figsize=(4.5 * len(precs), 3.8), squeeze=False)
        shades = ["#9ec5f4", "#5598e7", "#2a78d6", "#1c5cab", "#0d366b"]  # one hue, light->dark by bandwidth
        for ax, p in zip(axs[0], precs):
            bws = sorted({r["bandwidth"] for r in bwt if r["precision"] == p})
            for i, bw in enumerate(bws):
                pr = [r for r in bwt if r["precision"] == p and r["bandwidth"] == bw]
                ax.plot([r["N"] for r in pr], [r["ratio"] for r in pr], color=shades[min(i, 4)], marker="o",
                        label=f"{bw:g} GB/s", **style)
            ax.set_title(f"{LABELS[p]}: verify/decode ratio vs DRAM bandwidth", fontsize=9)
            ax.set_xlabel("N")
            ax.set_ylabel("ratio")
            axes_style(ax)
            ax.legend(fontsize=8, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "bandwidth.png", dpi=160)
        plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", type=Path, default=HERE / "runs")
    p.add_argument("--acceptance", type=Path, default=HERE / "acceptance.csv")
    p.add_argument("--methods", type=Path, default=HERE / "methods.json")
    p.add_argument("--sept-runs", type=Path, default=ROOT / "research/specmquant_20260929/runs")
    p.add_argument("--out", type=Path, default=HERE)
    p.add_argument("--variants", type=Path, default=None,
                   help="JSON {precision: run-name suffix} selecting iso-area runs (see campaign.py isoarea)")
    p.add_argument("--plot-only", default=None,
                   help="comma-separated precisions for panels (b)/(c)/Figure 1; with --plot-suffix, only PNGs are written")
    p.add_argument("--plot-suffix", default="", help="suffix for the PNG names, e.g. _clean")
    p.add_argument("--plain-labels", action="store_true", help="presentation labels without method / analog tags")
    p.add_argument("--residual-length", type=int, default=128,
                   help="KIVI residual chunk of the target runs to use (128 = the Figure 2 family, 256 = *_r256)")
    p.add_argument("--bandwidth", type=float, default=64.0,
                   help="DRAM GB/s of the target runs the panels use (the BF16 sequential baseline too)")
    own = p.parse_args()
    own.out.mkdir(parents=True, exist_ok=True)
    bw = own.bandwidth

    variants = json.loads(own.variants.read_text()) if own.variants else None
    rows = load_runs(own.runs, own.residual_length, variants)
    if not rows:
        raise SystemExit(f"no completed runs under {own.runs}")
    methods = json.loads(own.methods.read_text())
    acc = load_acceptance(own.acceptance)
    T = Targets(rows)
    b = panel_b(T, bw)
    c = panel_c(rows, T, acc, methods, bw)
    f1 = figure1(T, c, methods, bw)
    bwt = bandwidth_table(rows)
    sept = sept_compare(rows, own.sept_runs)
    only = own.plot_only.split(",") if own.plot_only else None
    if own.plot_suffix:
        plots(own.out, b, c, f1, bwt, acc, only=only, suffix=own.plot_suffix, plain=own.plain_labels, bw=bw)
        return
    write_csv(own.out / "fig2_panel_a.csv", [{k: v for k, v in r.items()} for r in acc])
    write_csv(own.out / "fig2_panel_b.csv", b)
    write_csv(own.out / "fig2_panel_c.csv", c)
    write_csv(own.out / "fig1_bars.csv", f1)
    write_csv(own.out / "bandwidth.csv", bwt)
    write_csv(own.out / "sept_vs_now.csv", sept)
    write_summary(own.out, rows, b, c, f1, bwt, sept, methods, T, bw)
    plots(own.out, b, c, f1, bwt, acc, only=only, bw=bw)
    print((own.out / "summary.md").read_text())


if __name__ == "__main__":
    main()
