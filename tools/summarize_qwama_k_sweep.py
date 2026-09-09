#!/usr/bin/env python3
"""Combine Qwama acceptance traces with Voyager costs and select K."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_llama_assisted_sphinx_comparison import (  # noqa: E402
    DEFAULT_VOYAGER_ROOT,
    affine,
    run_probe,
)
from tools.voyager_common import git_repository_metadata, write_run_provenance  # noqa: E402


TARGET = "meta-llama/Meta-Llama-3.1-8B"
DRAFT = "turboderp/Qwama-0.5B-Instruct"
DRAFT_LAYERS = 24
DEFAULT_TARGET_COSTS = (
    ROOT / "voyager_out/llama_assisted_k_sweep_ctx512_20260814/comparison.json"
)
DEFAULT_OUTPUT = ROOT / "voyager_out/qwama_llama31_k_sweep_ctx512_20260908"
DEFAULT_KS = (3, 5, 7, 8, 9, 10, 11, 12, 13, 14, 15, 18, 32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ks", default=",".join(map(str, DEFAULT_KS)))
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--target-costs", type=Path, default=DEFAULT_TARGET_COSTS)
    parser.add_argument("--log-root", type=Path, default=ROOT / "run_logs/modal")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--voyager-root", type=Path, default=DEFAULT_VOYAGER_ROOT)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def acceptance(log_root: Path, question_set: str, k: int) -> dict[str, Any]:
    folder = log_root / f"qwama_llama31_8b_{question_set}_k{k}"
    steps_path = folder / "answers.steps.csv"
    components_path = folder / "answers.components.csv"
    config_path = folder / "answers.run_config.json"
    steps = read_csv(steps_path)
    components = read_csv(components_path)
    config = json.loads(config_path.read_text())["args"]
    if config["target_model"] != TARGET or config["assistant_model"] != DRAFT:
        raise ValueError(f"model mismatch in {config_path}")
    if config["mode"] != "greedy" or config["assistant_schedule"] != "constant":
        raise ValueError(f"non-greedy or non-constant source in {config_path}")
    if int(config["num_assistant_tokens"]) != k:
        raise ValueError(f"K mismatch in {config_path}")

    width_histogram = Counter(int(row["draft_calls"]) + 1 for row in steps)
    component_histogram = Counter(
        int(row["input_positions"])
        for row in components
        if row["component"] == "target_verify"
    )
    if width_histogram != component_histogram:
        raise ValueError(f"target width mismatch for {question_set}/K={k}")
    tokens = sum(int(row["appended_tokens"]) for row in steps)
    accepted = sum(int(row["accepted_assistant_tokens"]) for row in steps)
    calls = sum(int(row["draft_calls"]) for row in steps)
    if tokens != accepted + len(steps):
        raise ValueError(f"greedy token invariant failed for {question_set}/K={k}")
    return {
        "question_set": question_set,
        "k": k,
        "steps": len(steps),
        "output_tokens": tokens,
        "accepted_assistant_tokens": accepted,
        "draft_calls": calls,
        "tokens_per_step": tokens / len(steps),
        "accepted_tokens_per_step": accepted / len(steps),
        "draft_calls_per_step": calls / len(steps),
        "target_width_histogram": dict(sorted(width_histogram.items())),
        "full_width_step_fraction": width_histogram[k + 1] / len(steps),
        "step_rows": steps,
        "sources": {
            "steps": str(steps_path.resolve()),
            "components": str(components_path.resolve()),
            "run_config": str(config_path.resolve()),
        },
    }


def interpolate(width: int, anchors: dict[int, float]) -> tuple[float, bool]:
    if width in anchors:
        return anchors[width], False
    lower = max(value for value in anchors if value < width)
    upper = min(value for value in anchors if value > width)
    ratio = (width - lower) / (upper - lower)
    return anchors[lower] + ratio * (anchors[upper] - anchors[lower]), True


def main() -> None:
    args = parse_args()
    ks = sorted({int(part) for part in args.ks.split(",") if part.strip()})
    if not ks or any(k < 1 or k > 32 for k in ks):
        raise ValueError("--ks must contain values in 1..32")
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=args.resume)
    workload = {
        "kind": "qwama_llama31_k_sweep",
        "question_sets": ["writing5", "diverse5"],
        "draft_budgets": ks,
        "context_length": args.context_length,
    }
    write_run_provenance(
        output,
        args,
        voyager_root=args.voyager_root,
        status="running",
        workload=workload,
    )

    target_source = json.loads(args.target_costs.read_text())
    costs: dict[str, dict[str, Any]] = {}
    for precision in ("bf16", "sphinx_quantized"):
        probes = {
            layers: run_probe(
                model=DRAFT,
                role="draft",
                precision=precision,
                positions=1,
                layers=layers,
                context_length=args.context_length,
                tokenizer_model=TARGET,
                num_attention_heads=None,
                output_dir=output,
                resume=args.resume,
                voyager_root=args.voyager_root,
            )
            for layers in (1, 2)
        }
        draft_cost = affine(probes[1], probes[2], DRAFT_LAYERS)
        target_anchors = target_source["costs"][precision]["target_anchors"]
        costs[precision] = {
            "draft_one_token": draft_cost,
            "target_anchors": target_anchors,
        }
        print(f"[done] Qwama {precision}: {draft_cost['ms']:.6f} ms/token")

    measured = {
        question_set: {
            str(k): acceptance(args.log_root, question_set, k) for k in ks
        }
        for question_set in ("writing5", "diverse5")
    }
    results: list[dict[str, Any]] = []
    for question_set, by_k in measured.items():
        for key, run in by_k.items():
            k = int(key)
            for precision in ("bf16", "sphinx_quantized"):
                anchors = {
                    int(width): float(cost["ms"])
                    for width, cost in costs[precision]["target_anchors"].items()
                }
                draft_ms = float(costs[precision]["draft_one_token"]["ms"])
                target_total = 0.0
                draft_total = 0.0
                interpolated = 0
                for row in run["step_rows"]:
                    calls = int(row["draft_calls"])
                    target_ms, was_interpolated = interpolate(calls + 1, anchors)
                    target_total += target_ms
                    draft_total += calls * draft_ms
                    interpolated += int(was_interpolated)
                total_ms = target_total + draft_total
                baseline_ms = anchors[1]
                results.append(
                    {
                        "question_set": question_set,
                        "k": k,
                        "precision": precision,
                        "steps": run["steps"],
                        "output_tokens": run["output_tokens"],
                        "tokens_per_step": run["tokens_per_step"],
                        "draft_calls_per_step": run["draft_calls_per_step"],
                        "weighted_target_ms": target_total / run["steps"],
                        "weighted_draft_ms": draft_total / run["steps"],
                        "step_latency_ms": total_ms / run["steps"],
                        "latency_per_output_token_ms": total_ms / run["output_tokens"],
                        "tokens_per_second": 1000 * run["output_tokens"] / total_ms,
                        "speedup_vs_normal": baseline_ms * run["output_tokens"] / total_ms,
                        "full_width_step_fraction": run["full_width_step_fraction"],
                        "interpolated_step_fraction": interpolated / run["steps"],
                    }
                )

    for by_k in measured.values():
        for run in by_k.values():
            run.pop("step_rows")
    combined_results = []
    for k in ks:
        for precision in ("bf16", "sphinx_quantized"):
            rows = [
                row
                for row in results
                if row["k"] == k and row["precision"] == precision
            ]
            output_tokens = sum(row["output_tokens"] for row in rows)
            total_ms = sum(
                row["latency_per_output_token_ms"] * row["output_tokens"]
                for row in rows
            )
            combined_results.append(
                {
                    "k": k,
                    "precision": precision,
                    "output_tokens": output_tokens,
                    "modeled_time_ms": total_ms,
                    "tokens_per_second": 1000 * output_tokens / total_ms,
                }
            )
    winners = {
        question_set: {
            precision: max(
                (
                    row
                    for row in results
                    if row["question_set"] == question_set
                    and row["precision"] == precision
                ),
                key=lambda row: row["tokens_per_second"],
            )["k"]
            for precision in ("bf16", "sphinx_quantized")
        }
        for question_set in ("writing5", "diverse5")
    }
    winners["combined"] = {
        precision: max(
            (row for row in combined_results if row["precision"] == precision),
            key=lambda row: row["tokens_per_second"],
        )["k"]
        for precision in ("bf16", "sphinx_quantized")
    }
    payload = {
        "status": "complete",
        "models": {"target": TARGET, "draft": DRAFT},
        "context_length": args.context_length,
        "draft_budgets": ks,
        "voyager_compiler": git_repository_metadata(args.voyager_root),
        "target_cost_source": str(args.target_costs.resolve()),
        "acceptance": measured,
        "costs": costs,
        "results": results,
        "combined_results": combined_results,
        "winner_k": winners,
        "methodology": {
            "target_cost": "reused matching Llama-3.1-8B width anchors",
            "draft_cost": "Qwama one-token L1/L2 probes affine-extrapolated to 24 layers",
            "rare_width_policy": "linear interpolation between directly compiled target anchors",
            "algorithm": "fixed-K greedy lossless standard speculative decoding",
            "combined_result": "sum output tokens divided by summed modeled time across both sets",
        },
        "caveats": [
            "Voyager values are compiler schedule estimates, not silicon measurements.",
            "Acceptance was measured in FP16 on A10 GPUs and applied to both BF16 and Sphinx-quantized schedules.",
            "The target and draft graph scope omits token embedding lookup; both include decoder layers, final norm, lm_head, and warm BF16 KV attention.",
            "Voyager reports zero classified KV DRAM bytes for these cached-attention graphs.",
            "Five questions per set are a directional screen and long base-model tails are repetitive.",
            "FP16 batched verification caused width-dependent generation-length divergence on one writing turn and one math turn; treat close K rankings as directional.",
        ],
    }
    comparison = output / "comparison.json"
    comparison.write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# Qwama / Llama-3.1-8B K sweep",
        "",
        "| Set | K | Precision | tok/step | target ms | draft ms | step ms | tok/s | speedup |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['question_set']} | {row['k']} | {row['precision']} | "
            f"{row['tokens_per_step']:.3f} | {row['weighted_target_ms']:.3f} | "
            f"{row['weighted_draft_ms']:.3f} | {row['step_latency_ms']:.3f} | "
            f"{row['tokens_per_second']:.2f} | {row['speedup_vs_normal']:.3f}x |"
        )
    lines.extend(
        [
            "",
            "## Combined workload",
            "",
            "| K | Precision | Output tokens | Modeled tok/s |",
            "|---:|---|---:|---:|",
        ]
    )
    for row in combined_results:
        lines.append(
            f"| {row['k']} | {row['precision']} | {row['output_tokens']} | "
            f"{row['tokens_per_second']:.2f} |"
        )
    (output / "summary.md").write_text("\n".join(lines) + "\n")
    write_run_provenance(
        output,
        args,
        voyager_root=args.voyager_root,
        status="complete",
        workload={**workload, "comparison": str(comparison)},
    )
    print(f"Wrote {comparison}")


if __name__ == "__main__":
    main()
