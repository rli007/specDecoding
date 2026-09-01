#!/usr/bin/env python3
"""Run resumable one-point-per-process Voyager layer-scaling probes."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = "meta-llama/Meta-Llama-3.1-8B"
METRICS = (
    "cycles",
    "ms",
    "dram_read_bytes",
    "dram_write_bytes",
    "dram_weight_bytes",
    "dram_activation_bytes",
    "dram_kv_bytes",
)


def parse_ints(value: str) -> list[int]:
    return sorted({int(item) for item in value.split(",") if item.strip()})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--context", type=int, default=512)
    parser.add_argument("--nodes", default="1,6,60")
    parser.add_argument("--layers", default="1,2,4")
    parser.add_argument("--precisions", default="bf16,sphinx_quantized")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cooldown-seconds", type=int, default=60)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_result(path: Path) -> dict[str, Any]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != 1:
        raise ValueError(f"Expected one row in {path}, found {len(rows)}")
    return rows[0]


def run_point(
    *,
    args: argparse.Namespace,
    precision: str,
    nodes: int,
    layers: int,
) -> dict[str, Any]:
    leaf = args.output_dir / precision / f"N{nodes:03d}" / f"L{layers:02d}"
    result_path = leaf / "decode_sweep.csv"
    config_path = leaf / "run_config.json"
    if args.resume and result_path.is_file():
        result = read_result(result_path)
        status = "reused"
    else:
        leaf.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            str(ROOT / "tools/voyager_milestone1_decode_sweep.py"),
            "--model_name_or_path",
            args.model,
            "--context_length",
            str(args.context),
            "--nodes",
            str(nodes),
            "--num_layers",
            str(layers),
            "--output_dir",
            str(leaf),
        ]
        if precision == "bf16":
            command += ["--no-enable_mixed_precision", "--no-quantize_attention_mask"]
        elif precision == "sphinx_quantized":
            command += ["--enable_mixed_precision", "--quantize_attention_mask"]
        else:
            raise ValueError(f"Unsupported precision: {precision}")

        config: dict[str, Any] = {
            "status": "running",
            "model": args.model,
            "precision": precision,
            "context_length": args.context,
            "nodes": nodes,
            "num_layers": layers,
            "argv": command,
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        env = dict(os.environ)
        env["HF_HUB_OFFLINE"] = "1"
        env["TRANSFORMERS_OFFLINE"] = "1"
        with (leaf / "run.log").open("w") as log:
            completed = subprocess.run(
                command,
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if completed.returncode:
            config["status"] = "failed"
            config["returncode"] = completed.returncode
            config_path.write_text(json.dumps(config, indent=2) + "\n")
            raise RuntimeError(f"Probe failed; see {leaf / 'run.log'}")
        result = read_result(result_path)
        status = "complete"
        config["status"] = status
        config["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        config["result"] = result
        config_path.write_text(json.dumps(config, indent=2) + "\n")

    return {
        "precision": precision,
        "nodes": nodes,
        "layers": layers,
        **{metric: result[metric] for metric in METRICS},
        "status": status,
        "artifact": str(result_path.relative_to(args.output_dir)),
    }


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    fieldnames = ("precision", "nodes", "layers", *METRICS, "status", "artifact")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    nodes = parse_ints(args.nodes)
    layers = parse_ints(args.layers)
    precisions = [value.strip() for value in args.precisions.split(",") if value.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "campaign_config.json"
    campaign_config = {
        "status": "running",
        "model": args.model,
        "context_length": args.context,
        "nodes": nodes,
        "layers": layers,
        "precisions": precisions,
        "cooldown_seconds": args.cooldown_seconds,
        "memory_policy": "one point per subprocess; no parallel compiler jobs",
    }
    config_path.write_text(json.dumps(campaign_config, indent=2) + "\n")

    rows: list[dict[str, Any]] = []
    total = len(precisions) * len(nodes) * len(layers)
    point = 0
    for precision in precisions:
        for node_count in nodes:
            for layer_count in layers:
                point += 1
                print(
                    f"[{point}/{total}] {precision} N={node_count} L={layer_count}",
                    flush=True,
                )
                rows.append(
                    run_point(
                        args=args,
                        precision=precision,
                        nodes=node_count,
                        layers=layer_count,
                    )
                )
                write_summary(args.output_dir / "layer_scaling.csv", rows)
                if point != total and args.cooldown_seconds:
                    print(f"[cooldown] {args.cooldown_seconds}s", flush=True)
                    time.sleep(args.cooldown_seconds)

    campaign_config["status"] = "complete"
    campaign_config["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    config_path.write_text(json.dumps(campaign_config, indent=2) + "\n")
    print(f"[complete] {args.output_dir / 'layer_scaling.csv'}")


if __name__ == "__main__":
    main()
