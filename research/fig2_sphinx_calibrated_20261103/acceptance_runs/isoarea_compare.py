"""Iso-array vs iso-area: target cost, verification ratio and speedup per N.

    python -B research/fig2_sphinx_calibrated_20261103/acceptance_runs/isoarea_compare.py

Scenarios (all on the residual-256 checkpoint family, acceptance_checkpoints.csv):
  iso-array      every precision on Sphinx's 64x64 array (the committed basis)
  iso-area x2    nf4 on 64x128; int8 64x128, nvfp4 64x256 (2x MACs per halving
                 of the wider multiplier operand, feed bytes/cycle unchanged)
  iso-area x4    nf4 on 64x256 (INT6 at 16/6 = 2.67x sits between x2 and x4)
  +feed x2/x4    the same arrays with the weight feed scaled by the factor
                 (bank port bytes/cycle, array fill rows/cycle)
Writes out_isoarea/isoarea_table.csv, isoarea_summary.md and isoarea.png.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402

SCENARIOS = [  # (label, variants file or None, linestyle)
    ("iso-array 64x64", None, "-"),
    ("iso-area x2 (nf4 64x128)", "variants_isoarea_nf4x2.json", "--"),
    ("iso-area x4 (nf4 64x256)", "variants_isoarea_nf4x4.json", "--"),
    ("+feed x2", "variants_isoarea_feed_nf4x2.json", ":"),
    ("+feed x4", "variants_isoarea_feed_nf4x4.json", ":"),
]
PREC = ["bf16", "int8", "w4a16", "nf4", "nvfp4"]


def scenario_rows(label, variants_file, acc, methods, runs, residual, bw=64.0):
    variants = json.loads((HERE / "acceptance_runs" / variants_file).read_text()) if variants_file else None
    rows = analyze.load_runs(runs, residual, variants)
    T = analyze.Targets(rows)
    out = []
    for r in analyze.panel_c(rows, T, acc, methods, bw):
        p, n = r["precision"], r["N"]
        t1 = T.get(p, 1, bw)[0]
        out.append({"scenario": label, "precision": p, "N": n, "array": "x".join(map(str, next(
            (x["array"] for x in rows if x["kind"] == "target" and x["precision"] == p), [64, 64]))),
            "target_ms": r["target_ms"], "decode_ms": round(t1, 3), "verify_ratio": r["verify_ratio"],
            "tok_s": r["tok_s"], "speedup_vs_bf16_seq": r["speedup_vs_bf16_seq"], "flags": r["flags"]})
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=HERE / "runs")
    ap.add_argument("--acceptance", type=Path, default=HERE / "acceptance_checkpoints.csv")
    ap.add_argument("--methods", type=Path, default=HERE / "acceptance_runs" / "methods_checkpoints.json")
    ap.add_argument("--residual-length", type=int, default=256)
    ap.add_argument("--out", type=Path, default=HERE / "out_isoarea")
    ap.add_argument("--bandwidth", type=float, default=64.0, help="DRAM GB/s of the runs to use")
    ap.add_argument("--clean", action="store_true",
                    help="bf16 + nf4 + int8 only, no feed variants, PNG only (isoarea_clean.png)")
    ap.add_argument("--plain", action="store_true",
                    help="presentation: every precision, 64x64 solid + the feed-scaled iso-area arrays dashed "
                         "(int8 64x128, nf4 64x256, nvfp4 64x256), plain labels, PNG only (isoarea_plain.png)")
    own = ap.parse_args()
    global PREC, SCENARIOS
    if own.plain:
        SCENARIOS = [SCENARIOS[0], ("iso-area, feed scaled", "variants_isoarea_feed_nf4x4.json", "--")]
    if own.clean:
        PREC = ["bf16", "nf4", "int8"]   # the lines with their own acceptance, target and drafter cost
        SCENARIOS = [sc for sc in SCENARIOS if not sc[0].startswith("+feed")]
    own.out.mkdir(parents=True, exist_ok=True)
    acc = analyze.load_acceptance(own.acceptance)
    methods = json.loads(own.methods.read_text())
    table = []
    for label, vf, _ in SCENARIOS:
        table += scenario_rows(label, vf, acc, methods, own.runs, own.residual_length, own.bandwidth)
    if not (own.clean or own.plain):
        with (own.out / "isoarea_table.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)

    def pivot(col):
        Ns = sorted({r["N"] for r in table})
        L = ["| scenario | precision | array | " + " | ".join(f"N={n}" for n in Ns) + " |",
             "|---|---|---|" + "---:|" * len(Ns)]
        for label, _, _ in SCENARIOS:
            for p in PREC:
                rs = {r["N"]: r for r in table if r["scenario"] == label and r["precision"] == p}
                if not rs:
                    continue
                arr = next(iter(rs.values()))["array"]
                L.append(f"| {label} | {p} | {arr} | " + " | ".join(
                    f"{rs[n][col]:.2f}" if n in rs and rs[n][col] is not None else "-" for n in Ns) + " |")
        return "\n".join(L)
    md = [f"# Iso-array vs iso-area (checkpoint family, {own.bandwidth:g} GB/s)\n", __doc__.split("\n\n")[1], "",
          "## Target step, ms (extrapolated 32 layers)\n", pivot("target_ms"), "",
          "## Verification / decoding ratio\n", pivot("verify_ratio"), "",
          "## Speedup vs BF16 sequential\n", pivot("speedup_vs_bf16_seq"), ""]
    if not (own.clean or own.plain):
        (own.out / "isoarea_summary.md").write_text("\n".join(md))
        print("\n".join(md))

    try:
        import matplotlib  # noqa: PLC0415
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: PLC0415
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), dpi=150)
    for ax, col, title in ((axes[0], "verify_ratio", "(b) Verification / decoding"),
                           (axes[1], "speedup_vs_bf16_seq", "(c) Speedup vs BF16 sequential")):
        for label, _, ls in SCENARIOS:
            for p in PREC:
                rs = sorted((r for r in table if r["scenario"] == label and r["precision"] == p), key=lambda r: r["N"])
                if not rs or rs[0][col] is None:
                    continue
                # bf16 / w4a16 are identical across scenarios: draw once.
                if p in ("bf16", "w4a16") and label != SCENARIOS[0][0]:
                    continue
                # x2 scenarios only differ from x4 for nf4: draw x2 int8/nvfp4 once.
                if p in ("int8", "nvfp4") and ("x4" in label):
                    continue
                arr = rs[0]["array"]
                base = analyze.PLAIN_LABELS[p] if own.plain else analyze.LABELS[p]
                name = base + ("" if label == SCENARIOS[0][0] else
                               f" on {arr}" + (" + feed" if ls == ":" and not own.plain else ""))
                ax.plot([r["N"] for r in rs], [r[col] for r in rs], ls, marker=analyze.MARKERS[p],
                        color=analyze.COLORS[p], ms=4.5, lw=1.6 if ls == "-" else 1.3, label=name,
                        alpha=1.0 if ls == "-" else 0.85)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("rows per target pass N (incl. root)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("ratio")
    axes[1].set_ylabel("speedup")
    axes[1].legend(fontsize=6.5, ncol=1)
    if own.plain:
        fig.suptitle(f"Sphinx {own.bandwidth:g} GB/s: solid = 64x64 for every precision; dashed = iso-area array "
                     "(2x MACs per halving of the multiplier width, feed scaled alike)", fontsize=9)
    else:
        fig.suptitle(f"Sphinx {own.bandwidth:g} GB/s: solid = 64x64 for every precision; dashed = iso-area array (2x MACs per halving)"
                     + ("" if own.clean else "; dotted = + scaled feed"), fontsize=9)
    fig.tight_layout()
    name = "isoarea_plain.png" if own.plain else "isoarea_clean.png" if own.clean else "isoarea.png"
    fig.savefig(own.out / name)
    print(f"-> {own.out / name}")


if __name__ == "__main__":
    main()
