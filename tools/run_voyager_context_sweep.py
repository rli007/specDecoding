#!/usr/bin/env python3
"""Run low-memory, resumable Voyager context-length probes.

Each (precision, context, N) point runs in its own subprocess so the model and
compiler graph are released before the next point. This is intentionally slower
than a multi-point process but is safe for a 24 GB development machine.
"""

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
FIELDNAMES = (
    "precision",
    "context_length",
    "nodes",
    "cycles",
    "ms",
    "dram_read_bytes",
    "dram_write_bytes",
    "dram_weight_bytes",
    "dram_activation_bytes",
    "dram_kv_bytes",
    "status",
    "artifact",
)


def parse_ints(value: str) -> list[int]:
    return sorted({int(item) for item in value.split(",") if item.strip()})


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--contexts", default="128,1024,2048")
    parser.add_argument("--nodes", default="1,6,60")
    parser.add_argument("--precisions", default="bf16,sphinx_quantized")
    parser.add_argument("--num-layers", type=int, default=1)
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


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def run_point(
    *,
    model: str,
    precision: str,
    context: int,
    nodes: int,
    num_layers: int,
    output_root: Path,
    resume: bool,
) -> dict[str, Any]:
    leaf = output_root / precision / f"ctx{context:04d}" / f"N{nodes:03d}"
    result_path = leaf / "decode_sweep.csv"
    config_path = leaf / "run_config.json"
    if resume and result_path.is_file():
        result = read_result(result_path)
        return {
            "precision": precision,
            "context_length": context,
            "nodes": nodes,
            **{name: result[name] for name in FIELDNAMES[3:10]},
            "status": "reused",
            "artifact": str(result_path.relative_to(output_root)),
        }

    leaf.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(ROOT / "tools/voyager_milestone1_decode_sweep.py"),
        "--model_name_or_path",
        model,
        "--context_length",
        str(context),
        "--nodes",
        str(nodes),
        "--num_layers",
        str(num_layers),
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
        "model": model,
        "precision": precision,
        "context_length": context,
        "nodes": nodes,
        "num_layers": num_layers,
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
    config["status"] = "complete"
    config["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    config["result"] = result
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    return {
        "precision": precision,
        "context_length": context,
        "nodes": nodes,
        **{name: result[name] for name in FIELDNAMES[3:10]},
        "status": "complete",
        "artifact": str(result_path.relative_to(output_root)),
    }


def main() -> None:
    args = parse_args()
    contexts = parse_ints(args.contexts)
    nodes = parse_ints(args.nodes)
    precisions = [value.strip() for value in args.precisions.split(",") if value.strip()]
    # The shell wrapper may create the root first so it can place campaign.log
    # there before this process starts. Leaf result reuse is still controlled
    # explicitly by --resume.
    args.output_dir.mkdir(parents=True, exist_ok=True)
    campaign_config = {
        "status": "running",
        "model": args.model,
        "contexts": contexts,
        "nodes": nodes,
        "precisions": precisions,
        "num_layers": args.num_layers,
        "cooldown_seconds": args.cooldown_seconds,
        "memory_policy": "one point per subprocess; no parallel compiler jobs",
    }
    config_path = args.output_dir / "campaign_config.json"
    config_path.write_text(json.dumps(campaign_config, indent=2) + "\n")

    rows: list[dict[str, Any]] = []
    total = len(precisions) * len(contexts) * len(nodes)
    point = 0
    for precision in precisions:
        for context in contexts:
            for node_count in nodes:
                point += 1
                print(
                    f"[{point}/{total}] {precision} context={context} N={node_count}",
                    flush=True,
                )
                rows.append(
                    run_point(
                        model=args.model,
                        precision=precision,
                        context=context,
                        nodes=node_count,
                        num_layers=args.num_layers,
                        output_root=args.output_dir,
                        resume=args.resume,
                    )
                )
                write_summary(args.output_dir / "context_sweep.csv", rows)
                if point != total and args.cooldown_seconds:
                    print(f"[cooldown] {args.cooldown_seconds}s", flush=True)
                    time.sleep(args.cooldown_seconds)

    campaign_config["status"] = "complete"
    campaign_config["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    config_path.write_text(json.dumps(campaign_config, indent=2) + "\n")
    print(f"[complete] {args.output_dir / 'context_sweep.csv'}")


if __name__ == "__main__":
    main()
