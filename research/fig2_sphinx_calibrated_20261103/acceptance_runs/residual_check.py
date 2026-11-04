"""Compare target costs compiled with a 128- vs 256-slot KIVI residual chunk.

    python -B research/fig2_sphinx_calibrated_20261103/acceptance_runs/residual_check.py

The Figure 2 family (``runs/target_<p>_n<N>``) uses the upstream default of
128 residual slots; the checkpoint family (``runs/target_<p>_n<N>_r256``)
uses 256 so a 160-row step fits in one chunk.  Both start from a 1024-token
context, which is a multiple of either chunk, so the only differences are the
residual buffer's size (full-precision attention over 256 instead of 128
slots) and the chunk the conditional quantized store rewrites.  One row per
precision x N present in both families.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
PAT = re.compile(r"^target_(?P<p>[a-z0-9]+)_n(?P<n>\d+)(?P<r>_r256)?$")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=HERE / "runs")
    ap.add_argument("--out", type=Path, default=None)
    own = ap.parse_args()
    ms = {}
    for d in sorted(own.runs.iterdir()):
        m = PAT.match(d.name)
        s = d / "summary.json"
        if not m or not s.exists():
            continue
        js = json.loads(s.read_text())
        if js.get("status") != "complete":
            continue
        ms[(m["p"], int(m["n"]), js.get("residual_length", 128))] = js["extrapolated_full_model_ms"]
    rows = []
    for (p, n, r), v in sorted(ms.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        if r != 128 or (p, n, 256) not in ms:
            continue
        rows.append({"precision": p, "N": n, "ms_r128": round(v, 3), "ms_r256": round(ms[(p, n, 256)], 3),
                     "ratio_r256_over_r128": round(ms[(p, n, 256)] / v, 4)})
    for r in rows:
        print(f"{r['precision']:>6} N={r['N']:>3}  r128 {r['ms_r128']:9.3f}  r256 {r['ms_r256']:9.3f}  x{r['ratio_r256_over_r128']:.4f}")
    if own.out and rows:
        own.out.parent.mkdir(parents=True, exist_ok=True)
        with own.out.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"-> {own.out}")


if __name__ == "__main__":
    main()
