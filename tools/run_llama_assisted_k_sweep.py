#!/usr/bin/env python
"""Assemble a sparse standard-SD K sweep from measured acceptance and Voyager.

The GPU runs use constant draft budgets K={5,8,10,12,18,32}.  Nearly every target
verification has width K+1; final/EOS steps can be shorter.  To avoid dozens of
low-value compiles, this script directly compiles the dominant new widths
N={9,11,13,19,33}, reuses the existing exact N=1..6 costs, and linearly
interpolates only the rare intermediate widths.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_llama_assisted_sphinx_comparison import (
    DEFAULT_VOYAGER_ROOT,
    DRAFT_MODEL,
    TARGET_MODEL,
    affine,
    run_probe,
)
from tools.voyager_common import git_repository_metadata, write_run_provenance


EXISTING_COMPARISON = (
    ROOT
    / "voyager_out"
    / "llama_assisted_sphinx_ctx512_20260814-004300"
    / "comparison.json"
)
RUNS = {
    5: (
        ROOT / "run_logs/modal/gpu_suite_limit20_llama31/assisted_k5_answers.steps.csv",
        ROOT / "run_logs/modal/gpu_suite_limit20_llama31/assisted_k5_answers.components.csv",
        5,
    ),
    8: (
        ROOT / "run_logs/modal/gpu_suite_limit5_llama31/assisted_k8_answers.steps.csv",
        ROOT / "run_logs/modal/gpu_suite_limit5_llama31/assisted_k8_answers.components.csv",
        None,
    ),
    10: (
        ROOT / "run_logs/modal/gpu_suite_limit5_llama31/assisted_k10_answers.steps.csv",
        ROOT / "run_logs/modal/gpu_suite_limit5_llama31/assisted_k10_answers.components.csv",
        None,
    ),
    12: (
        ROOT / "run_logs/modal/gpu_suite_limit5_llama31/assisted_k12_answers.steps.csv",
        ROOT / "run_logs/modal/gpu_suite_limit5_llama31/assisted_k12_answers.components.csv",
        None,
    ),
    18: (
        ROOT / "run_logs/modal/gpu_suite_limit5_llama31/assisted_k18_answers.steps.csv",
        ROOT / "run_logs/modal/gpu_suite_limit5_llama31/assisted_k18_answers.components.csv",
        None,
    ),
    32: (
        ROOT / "run_logs/modal/gpu_suite_limit5_llama31/assisted_k32_answers.steps.csv",
        ROOT / "run_logs/modal/gpu_suite_limit5_llama31/assisted_k32_answers.components.csv",
        None,
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--existing-comparison", type=Path, default=EXISTING_COMPARISON)
    parser.add_argument("--voyager-root", type=Path, default=DEFAULT_VOYAGER_ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def first_question_ids(rows: list[dict[str, str]], count: int) -> list[str]:
    result: list[str] = []
    for row in rows:
        question_id = row["question_id"]
        if question_id not in result:
            result.append(question_id)
        if len(result) == count:
            return result
    raise ValueError(f"Only found {len(result)} question IDs; needed {count}")


def acceptance_for(k: int, steps_path: Path, components_path: Path, limit: int | None) -> dict[str, Any]:
    steps = read_rows(steps_path)
    components = read_rows(components_path)
    if limit is not None:
        selected = set(first_question_ids(steps, limit))
        steps = [row for row in steps if row["question_id"] in selected]
        components = [row for row in components if row["question_id"] in selected]

    question_ids = first_question_ids(steps, 5)
    if set(question_ids) != {"81", "82", "83", "84", "85"}:
        raise ValueError(f"K={k}: expected questions 81..85, got {question_ids}")

    width_histogram = Counter(int(row["draft_calls"]) + 1 for row in steps)
    component_histogram = Counter(
        int(row["input_positions"])
        for row in components
        if row["component"] == "target_verify"
    )
    if width_histogram != component_histogram:
        raise ValueError(
            f"K={k}: target width mismatch: steps={width_histogram}, components={component_histogram}"
        )

    total_steps = len(steps)
    total_tokens = sum(int(row["appended_tokens"]) for row in steps)
    total_accepted = sum(int(row["accepted_assistant_tokens"]) for row in steps)
    total_calls = sum(int(row["draft_calls"]) for row in steps)
    if total_tokens != total_accepted + total_steps:
        raise ValueError(f"K={k}: greedy append invariant failed")

    return {
        "k": k,
        "question_ids": question_ids,
        "steps": total_steps,
        "appended_tokens": total_tokens,
        "accepted_assistant_tokens": total_accepted,
        "tokens_per_step": total_tokens / total_steps,
        "accepted_assistant_tokens_per_step": total_accepted / total_steps,
        "draft_calls_per_step": total_calls / total_steps,
        "target_width_histogram": dict(sorted(width_histogram.items())),
        "full_width_step_fraction": width_histogram[k + 1] / total_steps,
        "step_rows": steps,
    }


def interpolate(width: int, anchors: dict[int, float]) -> tuple[float, bool]:
    if width in anchors:
        return anchors[width], False
    sizes = sorted(anchors)
    lower = max(size for size in sizes if size < width)
    upper = min(size for size in sizes if size > width)
    fraction = (width - lower) / (upper - lower)
    return anchors[lower] + fraction * (anchors[upper] - anchors[lower]), True


def main() -> None:
    args = parse_args()
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = (
        args.output_dir
        or ROOT / "voyager_out" / f"llama_assisted_k_sweep_ctx{args.context_length}_{timestamp}"
    ).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=args.resume)
    provenance_workload = {
        "kind": "llama_assisted_k_sweep",
        "draft_budgets": sorted(RUNS),
        "context_length": args.context_length,
    }
    write_run_provenance(
        output_dir,
        args,
        voyager_root=args.voyager_root,
        status="running",
        workload=provenance_workload,
    )

    with args.existing_comparison.open() as handle:
        existing = json.load(handle)

    acceptance = {
        k: acceptance_for(k, steps, components, limit)
        for k, (steps, components, limit) in RUNS.items()
    }

    costs: dict[str, dict[str, Any]] = {}
    for precision in ("bf16", "sphinx_quantized"):
        existing_precision = existing["costs"][precision]
        target_costs = {
            int(width): dict(cost)
            for width, cost in existing_precision["target_by_positions"].items()
        }
        for width in (9, 11, 13, 19, 33):
            probes = {
                layers: run_probe(
                    model=TARGET_MODEL,
                    role="target",
                    precision=precision,
                    positions=width,
                    layers=layers,
                    context_length=args.context_length,
                    tokenizer_model=None,
                    num_attention_heads=None,
                    output_dir=output_dir,
                    resume=args.resume,
                    voyager_root=args.voyager_root,
                )
                for layers in (1, 2)
            }
            target_costs[width] = affine(probes[1], probes[2], 32)
            print(f"[done] target {precision} N={width}: {target_costs[width]['ms']:.6f} ms")

        costs[precision] = {
            "draft_one_token": existing_precision["draft_one_token"],
            "target_anchors": {str(width): target_costs[width] for width in sorted(target_costs)},
        }

    baselines = {
        row["precision"]: row
        for row in existing["results"]
        if row["method"] == "normal_decode"
    }
    results: list[dict[str, Any]] = []
    for k, measured in acceptance.items():
        for precision in ("bf16", "sphinx_quantized"):
            target_anchors = {
                int(width): cost["ms"]
                for width, cost in costs[precision]["target_anchors"].items()
            }
            draft_ms = float(costs[precision]["draft_one_token"]["ms"])
            total_ms = 0.0
            interpolated_steps = 0
            target_ms_total = 0.0
            draft_ms_total = 0.0
            for row in measured["step_rows"]:
                calls = int(row["draft_calls"])
                target_ms, was_interpolated = interpolate(calls + 1, target_anchors)
                target_ms_total += target_ms
                draft_ms_total += calls * draft_ms
                total_ms += target_ms + calls * draft_ms
                interpolated_steps += int(was_interpolated)

            steps = measured["steps"]
            tokens = measured["appended_tokens"]
            step_ms = total_ms / steps
            latency_per_token = total_ms / tokens
            baseline_ms = float(baselines[precision]["step_latency_ms"])
            results.append(
                {
                    "k": k,
                    "precision": precision,
                    "steps": steps,
                    "appended_tokens": tokens,
                    "tokens_per_step": measured["tokens_per_step"],
                    "draft_calls_per_step": measured["draft_calls_per_step"],
                    "weighted_target_ms": target_ms_total / steps,
                    "weighted_draft_ms": draft_ms_total / steps,
                    "step_latency_ms": step_ms,
                    "latency_per_output_token_ms": latency_per_token,
                    "tokens_per_second": 1000.0 / latency_per_token,
                    "speedup_vs_normal": baseline_ms / latency_per_token,
                    "full_width_step_fraction": measured["full_width_step_fraction"],
                    "interpolated_step_fraction": interpolated_steps / steps,
                }
            )

    for measured in acceptance.values():
        measured.pop("step_rows")

    payload = {
        "status": "complete",
        "models": {"target": TARGET_MODEL, "draft": DRAFT_MODEL},
        "context_length": args.context_length,
        "voyager_compiler": git_repository_metadata(args.voyager_root),
        "question_limit": 5,
        "max_new_tokens_per_turn": 512,
        "draft_budgets": sorted(RUNS),
        "acceptance": acceptance,
        "costs": costs,
        "results": results,
        "methodology": {
            "direct_target_width_anchors": sorted(
                int(width) for width in costs["bf16"]["target_anchors"]
            ),
            "sweep_specific_compiled_widths": [9, 11, 13, 19, 33],
            "rare_width_policy": "linear interpolation in scheduled ms between directly compiled anchors",
            "draft_cost": "actual draft calls per step times directly compiled one-token draft latency",
            "target_cost": "actual verification width (draft calls + 1)",
        },
        "caveats": [
            "Only five MT-Bench writing questions (IDs 81..85) were used; this is a cheap directional sweep.",
            "K=5 reuses the first five questions from the prior 20-question run.",
            "Rare EOS-shortened verification widths are interpolated; dominant K+1 widths are directly compiled.",
            "FP16 GPU acceptance is applied to BF16 and Sphinx-quantized Voyager latency.",
            "Different K values produced a small generation-length divergence on one turn under FP16 batched verification.",
        ],
    }

    comparison_path = output_dir / "comparison.json"
    comparison_path.write_text(json.dumps(payload, indent=2) + "\n")

    lines = [
        "# Llama standard speculative-decoding K sweep",
        "",
        "| K | Precision | tok/step | draft calls/step | target ms | draft ms | step ms | ms/output | tok/s | speedup |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results:
        lines.append(
            f"| {row['k']} | {row['precision']} | {row['tokens_per_step']:.4f} | "
            f"{row['draft_calls_per_step']:.4f} | {row['weighted_target_ms']:.3f} | "
            f"{row['weighted_draft_ms']:.3f} | {row['step_latency_ms']:.3f} | "
            f"{row['latency_per_output_token_ms']:.3f} | {row['tokens_per_second']:.3f} | "
            f"{row['speedup_vs_normal']:.3f}x |"
        )
    lines += ["", "See `comparison.json` for histograms, interpolation fractions, and caveats."]
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    write_run_provenance(
        output_dir,
        args,
        voyager_root=args.voyager_root,
        status="complete",
        workload={**provenance_workload, "comparison": str(comparison_path.resolve())},
    )
    print(f"Wrote {comparison_path}")


if __name__ == "__main__":
    main()
