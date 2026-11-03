"""Self-test for analyze.py on synthetic summaries (no compiler needed).

    python -I research/fig2_sphinx_calibrated_20261103/test_analyze.py
"""
from __future__ import annotations

import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent


def summary(kind, precision, tokens, ms, bw=64.0, layers=1):
    return {"status": "complete", "kind": kind, "precision": precision, "tokens": tokens,
            "probe_layers": layers, "extrapolated_full_model_ms": ms, "latency_ms": ms,
            "total_cycles": int(ms * 1e6), "busy_dram": int(ms * 5e5), "busy_compute": int(ms * 4e5),
            "dram_weight_bytes": 4e9 if precision == "nf4" else 16e9,
            "hardware": {"dram_bandwidth": bw, "frequency": 1.0},
            "gemm_dispatch_counts": {"vector": 7} if tokens == 1 else {"mma": 7},
            "compiler_commit": "deadbeef"}


def main():
    tmp = Path(tempfile.mkdtemp())
    runs = tmp / "runs"
    # Synthetic Sphinx-like numbers: NF4 jumps at N=2 then flat; BF16 ~flat.
    nf4 = {1: 77.4, 2: 130.0, 8: 137.0, 16: 140.0, 24: 143.0, 60: 154.4}
    bf16 = {1: 261.0, 2: 262.0, 8: 266.0, 16: 270.0, 24: 273.0, 60: 283.8}
    jobs = []
    for n, ms in nf4.items():
        jobs.append((f"target_nf4_n{n}", summary("target", "nf4", n, ms)))
    for n, ms in bf16.items():
        jobs.append((f"target_bf16_n{n}", summary("target", "bf16", n, ms)))
    for n, ms in {1: 80.0, 24: 150.0}.items():
        jobs.append((f"target_nf4_n{n}_bw32", summary("target", "nf4", n, ms, bw=32.0)))
    for p, fr, ca, dr in (("nf4", 7.2, 7.5, 15.0), ("bf16", 12.0, 13.0, 45.0)):
        for w in (4, 6, 10):
            jobs.append((f"eagle_frontier_{p}_w{w}", summary("eagle3_frontier", p, w, fr)))
        jobs.append((f"eagle_carry_{p}_w4", summary("eagle3_carry", p, 4, ca)))
        jobs.append((f"draft1b_{p}_n1", summary("draft", p, 1, dr)))
    for name, s in jobs:
        d = runs / name
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps(s))
    # Synthetic acceptance table: the test must not depend on the live
    # acceptance.csv (its labels and rows change as data is curated).
    acc = tmp / "acceptance.csv"
    acc.write_text(
        "method,N,depth,width,acceptance_precision,drafts_per_round,tokens_per_round,rounds,source,note\n"
        "eagle3,60,5,10,bf16,3.815,4.815,378,synthetic,\n"
        "eagle3,24,5,6,bf16,3.292,4.292,424,synthetic,\n"
        "eagle3,28,5,6,bf16,3.375,4.375,416,synthetic,\n"
        "eagle3,24,5,6,nf4_oracle,3.300,4.300,,synthetic,\n"
        "chain_sd,8,7,1,bf16,4.33,5.33,960,synthetic,\n")
    out = tmp / "out"
    cmd = [sys.executable, "-I", str(HERE / "analyze.py"), "--runs", str(runs), "--out", str(out),
           "--acceptance", str(acc), "--sept-runs", str(tmp / "nonexistent")]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr

    b = list(csv.DictReader((out / "fig2_panel_b.csv").open()))
    r = {(x["precision"], int(x["N"])): float(x["ratio"]) for x in b}
    assert abs(r[("nf4", 2)] - 130.0 / 77.4) < 2e-3
    assert abs(r[("nf4", 60)] - 154.4 / 77.4) < 2e-3
    assert abs(r[("bf16", 60)] - 283.8 / 261.0) < 2e-3

    c = list(csv.DictReader((out / "fig2_panel_c.csv").open()))
    row = next(x for x in c if x["precision"] == "nf4" and x["method"] == "eagle3" and x["N"] == "24")
    expect_round = 143.0 + 5 * 7.2 + 7.5
    assert abs(float(row["round_ms"]) - expect_round) < 2e-3, row
    assert row["acceptance_precision"] == "nf4_oracle" and "oracle" in row["flags"]
    assert abs(float(row["tok_s"]) - 1000 * 4.3 / expect_round) < 2e-3
    assert abs(float(row["speedup"]) - (4.3 / expect_round) * 77.4) < 2e-3
    # N=28 is not compiled: must be interpolated between 24 and 60 and flagged.
    row28 = next(x for x in c if x["precision"] == "bf16" and x["N"] == "28")
    assert "interp(24,60)" in row28["flags"]
    assert abs(float(row28["target_ms"]) - (273.0 + (283.8 - 273.0) * 4 / 36)) < 2e-3
    # chain SD: target(8) + 7 x draft.
    chain = next(x for x in c if x["precision"] == "nf4" and x["method"] == "chain_sd")
    assert abs(float(chain["round_ms"]) - (137.0 + 7 * 15.0)) < 2e-3

    f1 = list(csv.DictReader((out / "fig1_bars.csv").open()))
    q = next(x for x in f1 if x["precision"] == "nf4" and x["N"] == "24")
    assert abs(float(q["quant_only_speedup"]) - 261.0 / 77.4) < 2e-3
    assert abs(float(q["total_speedup_vs_bf16_seq"]) - float(q["quant_only_speedup"]) * float(q["sd_relative_speedup"])) < 1e-3
    assert q["naive_product_if_multiplicative"] != ""

    bw = list(csv.DictReader((out / "bandwidth.csv").open()))
    assert any(x["precision"] == "nf4" and x["bandwidth"] == "32.0" and x["N"] == "24" for x in bw)
    assert (out / "summary.md").exists()
    print("test_analyze: OK")
    print((out / "summary.md").read_text()[:1500])


if __name__ == "__main__":
    main()
