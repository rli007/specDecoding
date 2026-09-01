#!/usr/bin/env python3
"""Run isolated Sphinx-NF4 target probes and build the four-way comparison.

Every (tree size, layer count) target probe runs in a fresh Python process.
The full 32-layer target estimate is affine in the measured one- and two-layer
results, matching ``run_design_point_fast``:

    metric_32 = metric_1 + 31 * (metric_2 - metric_1)

The five Sphinx-quantized Medusa heads are compiled once at P=1. Existing BF16
results are read from the selected isolated sweep for direct comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.voyager_common import (
    DEFAULT_VOYAGER_ROOT,
    git_repository_metadata,
    write_run_provenance,
)

DEFAULT_NODES = "1,4,8,16,32,64,96,120,128"
DEFAULT_BF16_RESULTS = (
    ROOT / "voyager_out" / "medusa_p1_bf16_selected_isolated_ctx512_20260813"
)
METRICS = (
    "cycles",
    "ms",
    "dram_read_bytes",
    "dram_write_bytes",
    "dram_weight_bytes",
    "dram_activation_bytes",
    "dram_kv_bytes",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nodes", default=DEFAULT_NODES)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--bf16-results", type=Path, default=DEFAULT_BF16_RESULTS)
    parser.add_argument("--voyager-root", type=Path, default=DEFAULT_VOYAGER_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def read_one_csv(path: Path) -> dict[str, Any]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"Expected one row in {path}, found {len(rows)}")
    row: dict[str, Any] = dict(rows[0])
    row["size"] = int(row["size"])
    row["cycles"] = int(row["cycles"])
    row["ms"] = float(row["ms"])
    for name in METRICS[2:]:
        row[name] = int(row[name])
    return row


def run_child(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        completed = subprocess.run(
            command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    if completed.returncode:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
        raise RuntimeError(
            f"Child exited {completed.returncode}: {' '.join(command)}\n{tail}"
        )


def affine_full_model(one: dict[str, Any], two: dict[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {"tree_nodes": one["size"], "probe_layers": [1, 2]}
    for name in METRICS:
        value = one[name] + 31 * (two[name] - one[name])
        result[name] = round(value) if name != "ms" else float(value)
    result["dram_total_bytes"] = (
        result["dram_read_bytes"] + result["dram_write_bytes"]
    )
    return result


def read_bf16_point(root: Path, n: int) -> dict[str, Any]:
    path = root / f"N{n:03d}" / "result.json"
    payload = json.loads(path.read_text())
    if payload.get("status") != "complete" or len(payload.get("points", [])) != 1:
        raise ValueError(f"Incomplete BF16 result: {path}")
    return payload["points"][0]


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_summary(path: Path, payload: dict[str, Any]) -> None:
    b0 = payload["baselines"]["bf16_ms"]
    q0 = payload["baselines"]["sphinx_quantized_ms"]
    qspeed = b0 / q0
    qheads = payload["heads"]["sphinx_quantized_ms"]
    bheads = payload["heads"]["bf16_ms"]
    lines = [
        "# BF16 versus Sphinx-quantized Vicuna/Medusa latency",
        "",
        "- Model: `lmsys/vicuna-7b-v1.3`",
        f"- Context/KV length: {payload['context_length']} tokens",
        "- Target estimates: isolated 1-/2-layer probes extrapolated to 32 layers",
        "- Sphinx quantization: NF4/codebook linears, INT6 attention, FP8 E5M3 scales",
        "- KV cache: BF16 in both comparisons",
        f"- BF16 normal baseline: {b0:.6f} ms",
        f"- Quantized normal baseline: {q0:.6f} ms",
        f"- Baseline quantization speedup: {qspeed:.3f}x",
        f"- BF16 P=1 heads: {bheads:.6f} ms",
        f"- Quantized P=1 heads: {qheads:.6f} ms",
        "",
        "| N | BF16 target ms | BF16 Medusa ms | Quant target ms | Quant Medusa ms | Quant vs BF16 Medusa | Quant break-even accepted |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for point in payload["points"]:
        lines.append(
            f"| {point['tree_nodes']} | {point['bf16_target_ms']:.6f} | "
            f"{point['bf16_medusa_ms']:.6f} | {point['quant_target_ms']:.6f} | "
            f"{point['quant_medusa_ms']:.6f} | "
            f"{point['medusa_quantization_speedup']:.3f}x | "
            f"{point['quant_break_even_accepted_tokens']:.3f} |"
        )
    lines += [
        "",
        "Medusa rows include all five heads at P=1. Break-even accepted tokens",
        "is `Medusa step latency / matching normal baseline latency`. Dynamic",
        "candidate construction, selection, KV compaction, and controller work",
        "remain excluded. No quantized acceptance measurement is assumed.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    nodes = sorted({int(value) for value in args.nodes.split(",") if value.strip()})
    if not nodes or nodes[0] < 1 or nodes[-1] > 128:
        raise ValueError("--nodes must contain values within 1..128")
    if 1 not in nodes:
        raise ValueError("--nodes must include 1 so the normal-decode baseline is defined")
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = (
        args.output_dir
        or ROOT
        / "voyager_out"
        / f"sphinx_quantized_selected_comparison_ctx{args.context_length}_{timestamp}"
    ).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=False)
    provenance_workload = {
        "kind": "sphinx_quantized_selected_comparison",
        "nodes": nodes,
        "context_length": args.context_length,
    }
    write_run_provenance(
        output_dir,
        args,
        voyager_root=args.voyager_root,
        status="running",
        workload=provenance_workload,
    )

    target_results: list[dict[str, Any]] = []
    for index, n in enumerate(nodes, start=1):
        probes: dict[int, dict[str, Any]] = {}
        for layers in (1, 2):
            print(
                f"[{index}/{len(nodes)}] quantized target N={n}, L={layers}...",
                flush=True,
            )
            probe_dir = output_dir / "target_probes" / f"N{n:03d}" / f"L{layers}"
            command = [
                sys.executable,
                str(ROOT / "tools" / "voyager_milestone1_decode_sweep.py"),
                "--nodes",
                str(n),
                "--num_layers",
                str(layers),
                "--context_length",
                str(args.context_length),
                "--output_dir",
                str(probe_dir),
                "--voyager_root",
                str(args.voyager_root),
            ]
            run_child(command, probe_dir / "run.log")
            probes[layers] = read_one_csv(probe_dir / "decode_sweep.csv")
        full = affine_full_model(probes[1], probes[2])
        target_results.append(full)
        print(f"N={n}: quantized target={full['ms']:.6f} ms", flush=True)

    print("Compiling all five Sphinx-quantized Medusa heads at P=1...", flush=True)
    heads_dir = output_dir / "heads_p1"
    heads_command = [
        sys.executable,
        str(ROOT / "tools" / "voyager_milestone3_medusa_heads.py"),
        "--positions",
        "1",
        "--output_dir",
        str(heads_dir),
        "--voyager_root",
        str(args.voyager_root),
    ]
    run_child(heads_command, heads_dir / "run.log")
    quant_heads = read_one_csv(heads_dir / "heads_sweep.csv")

    bf16_points = {n: read_bf16_point(args.bf16_results, n) for n in nodes}
    bf16_baseline = float(bf16_points[1]["target_ms"])
    quant_baseline = float(next(row["ms"] for row in target_results if row["tree_nodes"] == 1))
    bf16_heads = float(bf16_points[1]["heads_ms"])
    quant_heads_ms = float(quant_heads["ms"])

    points = []
    for target in target_results:
        n = target["tree_nodes"]
        bf16 = bf16_points[n]
        quant_medusa = target["ms"] + quant_heads_ms
        bf16_medusa = float(bf16["static_total_ms"])
        points.append(
            {
                "tree_nodes": n,
                "bf16_target_ms": float(bf16["target_ms"]),
                "bf16_medusa_ms": bf16_medusa,
                "quant_target_ms": target["ms"],
                "quant_medusa_ms": quant_medusa,
                "medusa_quantization_speedup": bf16_medusa / quant_medusa,
                "bf16_break_even_accepted_tokens": bf16_medusa / bf16_baseline,
                "quant_break_even_accepted_tokens": quant_medusa / quant_baseline,
                "quant_target_cycles": target["cycles"],
                "quant_target_dram_total_bytes": target["dram_total_bytes"],
            }
        )

    payload = {
        "status": "complete",
        "context_length": args.context_length,
        "tree_nodes": nodes,
        "voyager_compiler": git_repository_metadata(args.voyager_root),
        "quantization": {
            "linear_inputs_and_weights": "nf4_6 microscaling bs=64 scale=fp8_e5m3",
            "attention_matmuls": "int6 microscaling bs=64 scale=fp8_e5m3",
            "kv_cache": "bf16",
            "attention_mask": "int1",
        },
        "baselines": {
            "bf16_ms": bf16_baseline,
            "sphinx_quantized_ms": quant_baseline,
            "quantization_speedup": bf16_baseline / quant_baseline,
        },
        "heads": {
            "bf16_ms": bf16_heads,
            "sphinx_quantized_ms": quant_heads_ms,
            "quantization_speedup": bf16_heads / quant_heads_ms,
        },
        "points": points,
        "quantized_target_details": target_results,
    }
    write_json(output_dir / "comparison.json", payload)
    write_summary(output_dir / "summary.md", payload)
    write_run_provenance(
        output_dir,
        args,
        voyager_root=args.voyager_root,
        status="complete",
        workload={
            **provenance_workload,
            "comparison": str((output_dir / "comparison.json").resolve()),
        },
    )
    print(f"Comparison complete: {output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
