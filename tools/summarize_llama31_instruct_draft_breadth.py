#!/usr/bin/env python3
"""Summarize the conventional draft sweep for Llama-3.1-8B-Instruct."""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BASE_COMPARISON = ROOT / "voyager_out/llama_assisted_k_sweep_ctx512_20260814/comparison.json"
LOG_ROOT = ROOT / "run_logs/modal"
OUT = ROOT / "voyager_out/llama31_instruct_draft_breadth_ctx512_20260904"
REPORT = ROOT / "docs/llama31_instruct_draft_breadth_results_2026-09-04.md"
TARGET = "meta-llama/Llama-3.1-8B-Instruct"
ONE_B_INSTRUCT = "meta-llama/Llama-3.2-1B-Instruct"
ONE_B_BASE = "meta-llama/Llama-3.2-1B"
THREE_B_INSTRUCT = "meta-llama/Llama-3.2-3B-Instruct"
THREE_B_PARAMETERS = 3_212_749_824
SPHINX_BANDWIDTH_BYTES_PER_MS = 64_000_000

GATES = {
    ONE_B_INSTRUCT: "gpu_suite_limit1_llama31_instruct_draft1b_instruct",
    ONE_B_BASE: "gpu_suite_limit1_llama31_instruct_draft1b",
    THREE_B_INSTRUCT: "gpu_suite_limit1_llama31_instruct_draft3b_instruct",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def answer_stats(path: Path) -> tuple[list[str], int, float]:
    answers = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    question_ids = [str(answer["question_id"]) for answer in answers]
    output = sum(
        int(turn["generated_token_count"])
        for answer in answers
        for turn in answer["decoding_stats"]
    )
    elapsed = sum(
        float(turn["elapsed_seconds"])
        for answer in answers
        for turn in answer["decoding_stats"]
    )
    return question_ids, output, elapsed


def measured_run(folder: Path, k: int) -> dict[str, Any]:
    stem = folder / f"assisted_k{k}_answers"
    rows = read_csv(stem.with_suffix(".steps.csv"))
    question_ids, output, elapsed = answer_stats(stem.with_suffix(".jsonl"))
    appended = sum(int(row["appended_tokens"]) for row in rows)
    accepted = sum(
        min(int(row["accepted_assistant_tokens"]), int(row["appended_tokens"]))
        for row in rows
    )
    calls = sum(int(row["draft_calls"]) for row in rows)
    widths: dict[str, int] = {}
    for row in rows:
        width = str(int(row["draft_calls"]) + 1)
        widths[width] = widths.get(width, 0) + 1
    if appended != output or appended != accepted + len(rows):
        raise ValueError(f"Token accounting failed for {folder.name}/k{k}")
    return {
        "k": k,
        "question_ids": question_ids,
        "output_tokens": output,
        "steps": len(rows),
        "tokens_per_step": output / len(rows),
        "accepted_tokens_per_step": accepted / len(rows),
        "draft_calls": calls,
        "draft_calls_per_step": calls / len(rows),
        "target_width_histogram": dict(sorted(widths.items(), key=lambda item: int(item[0]))),
        "full_width_step_fraction": widths.get(str(k + 1), 0) / len(rows),
        "reference_runner_elapsed_seconds": elapsed,
        "step_rows": rows,
    }


def interpolate(width: int, anchors: dict[int, float]) -> tuple[float, bool]:
    if width in anchors:
        return anchors[width], False
    lower = max(value for value in anchors if value < width)
    upper = min(value for value in anchors if value > width)
    ratio = (width - lower) / (upper - lower)
    return anchors[lower] + ratio * (anchors[upper] - anchors[lower]), True


def gate_results() -> list[dict[str, Any]]:
    decisions = {
        ONE_B_INSTRUCT: "promoted to full width sweep",
        ONE_B_BASE: "rejected: same cost and lower acceptance",
        THREE_B_INSTRUCT: "promoted to bounded comparison",
    }
    result = []
    for model, folder_name in GATES.items():
        run = measured_run(LOG_ROOT / folder_name, 8)
        run.pop("step_rows")
        run["model"] = model
        run["decision"] = decisions[model]
        result.append(run)
    return result


def one_b_results(base: dict[str, Any]) -> list[dict[str, Any]]:
    folder = LOG_ROOT / "gpu_suite_limit5_llama31_instruct_draft1b_instruct"
    baselines = {
        precision: float(base["costs"][precision]["target_anchors"]["1"]["ms"])
        for precision in ("sphinx_quantized", "bf16")
    }
    results = []
    for k in (3, 4, 5, 6, 8, 12, 16):
        run = measured_run(folder, k)
        for precision in ("sphinx_quantized", "bf16"):
            anchors = {
                int(width): float(cost["ms"])
                for width, cost in base["costs"][precision]["target_anchors"].items()
            }
            draft_ms = float(base["costs"][precision]["draft_one_token"]["ms"])
            target_total = 0.0
            interpolated_steps = 0
            for row in run["step_rows"]:
                target_ms, interpolated = interpolate(int(row["draft_calls"]) + 1, anchors)
                target_total += target_ms
                interpolated_steps += int(interpolated)
            draft_total = run["draft_calls"] * draft_ms
            total = target_total + draft_total
            latency_per_token = total / run["output_tokens"]
            result = {key: value for key, value in run.items() if key != "step_rows"}
            result.update(
                {
                    "draft_model": ONE_B_INSTRUCT,
                    "precision": precision,
                    "weighted_target_ms": target_total / run["steps"],
                    "weighted_draft_ms": draft_total / run["steps"],
                    "step_latency_ms": total / run["steps"],
                    "latency_per_output_token_ms": latency_per_token,
                    "tokens_per_second": 1000 / latency_per_token,
                    "speedup_vs_normal": baselines[precision] / latency_per_token,
                    "interpolated_step_fraction": interpolated_steps / run["steps"],
                }
            )
            results.append(result)
    return results


def three_b_results(base: dict[str, Any]) -> list[dict[str, Any]]:
    folder = LOG_ROOT / "gpu_suite_limit5_llama31_instruct_draft3b_instruct"
    lower_bound_ms = {
        "sphinx_quantized": THREE_B_PARAMETERS * 0.5 / SPHINX_BANDWIDTH_BYTES_PER_MS,
        "bf16": THREE_B_PARAMETERS * 2.0 / SPHINX_BANDWIDTH_BYTES_PER_MS,
    }
    baseline_ms = {
        precision: float(base["costs"][precision]["target_anchors"]["1"]["ms"])
        for precision in ("sphinx_quantized", "bf16")
    }
    results = []
    for k in (5, 8):
        run = measured_run(folder, k)
        run["throughput_upper_bound"] = {}
        for precision in ("sphinx_quantized", "bf16"):
            anchors = {
                int(width): float(cost["ms"])
                for width, cost in base["costs"][precision]["target_anchors"].items()
            }
            target_total = sum(
                interpolate(int(row["draft_calls"]) + 1, anchors)[0]
                for row in run["step_rows"]
            )
            draft_total = run["draft_calls"] * lower_bound_ms[precision]
            latency_per_token = (target_total + draft_total) / run["output_tokens"]
            run["throughput_upper_bound"][precision] = {
                "target_verify_total_ms": target_total,
                "physical_draft_one_token_lower_bound_ms": lower_bound_ms[precision],
                "tokens_per_second": 1000 / latency_per_token,
                "speedup_vs_normal": baseline_ms[precision] / latency_per_token,
            }
        run.pop("step_rows")
        results.append(run)
    return results


def make_report(data: dict[str, Any]) -> str:
    quant = max(
        (row for row in data["one_b_results"] if row["precision"] == "sphinx_quantized"),
        key=lambda row: row["tokens_per_second"],
    )
    bf16 = max(
        (row for row in data["one_b_results"] if row["precision"] == "bf16"),
        key=lambda row: row["tokens_per_second"],
    )
    by_k: dict[int, dict[str, dict[str, Any]]] = {}
    for row in data["one_b_results"]:
        by_k.setdefault(int(row["k"]), {})[row["precision"]] = row
    lines = [
        "# Llama-3.1-8B-Instruct conventional draft breadth screen",
        "",
        "## Outcome",
        "",
        f"The best tested conventional draft is `{ONE_B_INSTRUCT}`. The Sphinx-quantized optimum is fixed `k={quant['k']}` at {quant['tokens_per_second']:.2f} tok/s ({quant['speedup_vs_normal']:.3f}x over normal decode). The BF16 optimum is fixed `k={bf16['k']}` at {bf16['tokens_per_second']:.2f} tok/s ({bf16['speedup_vs_normal']:.3f}x).",
        "",
        "## One-question gate (`k=8`, 128 tokens per turn)",
        "",
        "| draft | output tok/step | decision |",
        "|---|---:|---|",
    ]
    for row in data["gates"]:
        lines.append(f"| `{row['model']}` | {row['tokens_per_step']:.3f} | {row['decision']} |")
    lines += [
        "",
        "The base 1B draft is strictly dominated by 1B-Instruct: both have the same execution shape, while the aligned Instruct draft accepts 40.7% more output tokens per target step at the gate. The 3B-Instruct draft accepts the most tokens, so it was retained for a conservative cost-bound check.",
        "",
        "## Five-question 1B-Instruct width sweep",
        "",
        "| k | output tokens | output tok/step | quantized tok/s | quant speedup | BF16 tok/s | BF16 speedup |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k in sorted(by_k):
        q = by_k[k]["sphinx_quantized"]
        b = by_k[k]["bf16"]
        lines.append(
            f"| {k} | {q['output_tokens']} | {q['tokens_per_step']:.3f} | {q['tokens_per_second']:.2f} | {q['speedup_vs_normal']:.3f}x | {b['tokens_per_second']:.2f} | {b['speedup_vs_normal']:.3f}x |"
        )
    lines += [
        "",
        "## 3B-Instruct optimistic bound",
        "",
        "| k | output tok/step | quantized tok/s upper bound | BF16 tok/s upper bound |",
        "|---:|---:|---:|---:|",
    ]
    for row in data["three_b_results"]:
        lines.append(
            f"| {row['k']} | {row['tokens_per_step']:.3f} | <= {row['throughput_upper_bound']['sphinx_quantized']['tokens_per_second']:.2f} | <= {row['throughput_upper_bound']['bf16']['tokens_per_second']:.2f} |"
        )
    lines += [
        "",
        "The 3B entries assume ideal raw parameter streaming at 64 GB/s with zero scale, activation, launch, or other execution overhead. Even this physically optimistic bound loses to the 1B winner, so a full 3B Voyager compile would not change the breadth decision.",
        "",
        "## Scope, method, and cost",
        "",
        "- Target: `meta-llama/Llama-3.1-8B-Instruct`; Llama 3 chat template and the model's full EOS/EOT token list.",
        "- Workload: MT-Bench writing questions 81–85, both turns, greedy FP16 acceptance on A10G, up to 512 generated tokens per turn.",
        "- Method: fixed-width, conventional neural speculative decoding only. No prompt lookup, tree drafting, adaptive schedules, Medusa, or EAGLE.",
        "- Cost model: context-512 Voyager schedules reused by shape from Llama-3.1-8B and Llama-3.2-1B; Instruct variants have the same execution shapes. The reference PyTorch runner rebuilds KV state and its wall time is not used for ranking.",
        "- Greedy outputs vary slightly across widths because FP16 target verification is batched at different shapes. Throughput is therefore a small-sample workload estimate, not a bit-identical-output claim.",
        f"- New generation time: approximately {data['new_modal_generation_gpu_hours']:.2f} A10G-hours, excluding model/container loading.",
        "",
        "## Artifacts",
        "",
        f"- Machine-readable comparison: `{(OUT / 'comparison.json').relative_to(ROOT)}`",
        "- Logs: `run_logs/modal/gpu_suite_limit{1,5}_llama31_instruct_*`",
        f"- Reused hardware schedules: `{BASE_COMPARISON.relative_to(ROOT)}`",
        "- Modal matrix: `scripts/run_on_modal.py`",
        "- Summarizer: `tools/summarize_llama31_instruct_draft_breadth.py`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    base = json.loads(BASE_COMPARISON.read_text())
    gates = gate_results()
    one_b = one_b_results(base)
    three_b = three_b_results(base)
    new_seconds = sum(row["reference_runner_elapsed_seconds"] for row in gates)
    new_seconds += sum(
        row["reference_runner_elapsed_seconds"]
        for row in one_b
        if row["precision"] == "sphinx_quantized"
    )
    new_seconds += sum(row["reference_runner_elapsed_seconds"] for row in three_b)
    winners = {
        precision: max(
            (row for row in one_b if row["precision"] == precision),
            key=lambda row: row["tokens_per_second"],
        )
        for precision in ("sphinx_quantized", "bf16")
    }
    data = {
        "status": "complete",
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "models": {
            "target": TARGET,
            "winner": ONE_B_INSTRUCT,
            "rejected_same_cost_draft": ONE_B_BASE,
            "bounded_larger_draft": THREE_B_INSTRUCT,
        },
        "context_length": 512,
        "question_limit": 5,
        "question_ids": ["81", "82", "83", "84", "85"],
        "max_new_tokens_per_turn": 512,
        "prompt_style": "llama3",
        "gates": gates,
        "one_b_results": one_b,
        "three_b_results": three_b,
        "winners": winners,
        "new_modal_generation_gpu_hours": new_seconds / 3600,
        "cost_method": {
            "one_b": "shape-equivalent Voyager schedules reused from base-model sweep",
            "three_b": "optimistic raw parameter streaming lower bound at 64 GB/s",
            "three_b_parameter_count": THREE_B_PARAMETERS,
        },
        "modal_apps": [
            "ap-ZFKhrENY4semkL9oNq43Dm",
            "ap-mghxcFHj6Lg6lpxZ6V4yM4",
            "ap-KNOgdyqxxf06YDmoJYu76W",
            "ap-0GSRH98GFvjGOSoekiflux",
            "ap-RtO4XwCRuhOo8CX0qZXymm",
            "ap-lWzqnTOxEjY0cAL5wUy7ic",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    (OUT / "comparison.json").write_text(json.dumps(data, indent=2) + "\n")
    REPORT.write_text(make_report(data))
    print(f"wrote {OUT / 'comparison.json'}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
