#!/usr/bin/env python3
"""Summarize the conventional neural-draft breadth screen for Llama-3.1-8B."""

from __future__ import annotations

import csv
from datetime import datetime
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
BASE_COMPARISON = ROOT / "voyager_out/llama_assisted_k_sweep_ctx512_20260814/comparison.json"
LOG_ROOT = ROOT / "run_logs/modal"
OUT = ROOT / "voyager_out/llama31_draft_breadth_ctx512_20260904"
REPORT = ROOT / "docs/llama31_draft_breadth_results_2026-09-04.md"
TARGET = "meta-llama/Meta-Llama-3.1-8B"
THREE_B = "meta-llama/Llama-3.2-3B"
THREE_B_PARAMETERS = 3_212_749_824
SPHINX_BANDWIDTH_BYTES_PER_MS = 64_000_000

GATES = {
    "meta-llama/Llama-3.2-1B": "gpu_suite_limit1_llama31",
    "meta-llama/Llama-3.2-1B-Instruct": "gpu_suite_limit1_llama31_draft1b_instruct",
    "meta-llama/Llama-3.2-3B": "gpu_suite_limit1_llama31_draft3b",
    "Axcel7766/Llama3.1-8b-drafter-340m": "gpu_suite_limit1_llama31_draft340",
    "Axcel7766/Llama3.1-8b-drafter-500m": "gpu_suite_limit1_llama31_draft500",
    "Axcel7766/Llama3.1-8b-drafter-500m-from-Llama3.2-1b": "gpu_suite_limit1_llama31_draft500_from1b",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def answer_stats(path: Path) -> tuple[int, int, float]:
    answers = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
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
    return len(answers), output, elapsed


def measured_run(folder: Path, k: int) -> dict[str, Any]:
    stem = folder / f"assisted_k{k}_answers"
    rows = read_csv(stem.with_suffix(".steps.csv"))
    questions, output, elapsed = answer_stats(stem.with_suffix(".jsonl"))
    appended = sum(int(row["appended_tokens"]) for row in rows)
    accepted = sum(
        min(int(row["accepted_assistant_tokens"]), int(row["appended_tokens"]))
        for row in rows
    )
    calls = sum(int(row["draft_calls"]) for row in rows)
    if appended != output or appended != accepted + len(rows):
        raise ValueError(f"Token accounting failed for {folder.name}/k{k}")
    return {
        "k": k,
        "questions": questions,
        "output_tokens": output,
        "steps": len(rows),
        "tokens_per_step": output / len(rows),
        "accepted_tokens_per_step": accepted / len(rows),
        "draft_calls": calls,
        "draft_calls_per_step": calls / len(rows),
        "reference_runner_elapsed_seconds": elapsed,
        "step_rows": rows,
    }


def interpolate(width: int, anchors: dict[int, float]) -> float:
    if width in anchors:
        return anchors[width]
    lower = max(value for value in anchors if value < width)
    upper = min(value for value in anchors if value > width)
    ratio = (width - lower) / (upper - lower)
    return anchors[lower] + ratio * (anchors[upper] - anchors[lower])


def gate_results() -> list[dict[str, Any]]:
    result = []
    for model, folder_name in GATES.items():
        run = measured_run(LOG_ROOT / folder_name, 8)
        run.pop("step_rows")
        run["model"] = model
        if model == "meta-llama/Llama-3.2-1B":
            run["decision"] = "winner; existing five-question K sweep reused"
        elif model == THREE_B:
            run["decision"] = "graduated to five-question K={3,5,8} sweep"
        else:
            run["decision"] = "rejected at gate"
        result.append(run)
    return result


def three_b_results(base: dict[str, Any]) -> list[dict[str, Any]]:
    folder = LOG_ROOT / "gpu_suite_limit5_llama31_draft3b"
    best_tps = {
        precision: max(
            row["tokens_per_second"]
            for row in base["results"]
            if row["precision"] == precision
        )
        for precision in ("sphinx_quantized", "bf16")
    }
    # These are deliberately optimistic physical lower bounds: raw parameter
    # payload only, with no quantization scales, activations, or inefficiency.
    lower_bound_ms = {
        "sphinx_quantized": THREE_B_PARAMETERS * 0.5 / SPHINX_BANDWIDTH_BYTES_PER_MS,
        "bf16": THREE_B_PARAMETERS * 2.0 / SPHINX_BANDWIDTH_BYTES_PER_MS,
    }
    results = []
    for k in (3, 5, 8):
        run = measured_run(folder, k)
        run["throughput_upper_bound"] = {}
        for precision in ("sphinx_quantized", "bf16"):
            anchors = {
                int(width): float(cost["ms"])
                for width, cost in base["costs"][precision]["target_anchors"].items()
            }
            target_ms = sum(
                interpolate(int(row["draft_calls"]) + 1, anchors)
                for row in run["step_rows"]
            )
            allowed_ms = 1000 * run["output_tokens"] / best_tps[precision]
            break_even = (allowed_ms - target_ms) / run["draft_calls"]
            optimistic_total = target_ms + run["draft_calls"] * lower_bound_ms[precision]
            run["throughput_upper_bound"][precision] = {
                "target_verify_total_ms": target_ms,
                "break_even_draft_one_token_ms_vs_1b_winner": break_even,
                "physical_draft_one_token_lower_bound_ms": lower_bound_ms[precision],
                "tokens_per_second": 1000 * run["output_tokens"] / optimistic_total,
            }
        run.pop("step_rows")
        results.append(run)
    return results


def make_report(data: dict[str, Any]) -> str:
    base_quant = max(
        (row for row in data["one_b_results"] if row["precision"] == "sphinx_quantized"),
        key=lambda row: row["tokens_per_second"],
    )
    base_bf16 = max(
        (row for row in data["one_b_results"] if row["precision"] == "bf16"),
        key=lambda row: row["tokens_per_second"],
    )
    lines = [
        "# Llama-3.1-8B conventional draft-model breadth screen",
        "",
        "## Outcome",
        "",
        "`meta-llama/Llama-3.2-1B` remains the best conventional neural draft. "
        f"The Sphinx-quantized optimum is fixed `k={base_quant['k']}` at "
        f"{base_quant['tokens_per_second']:.2f} tok/s ({base_quant['speedup_vs_normal']:.3f}x). "
        f"The BF16 optimum is `k={base_bf16['k']}` at {base_bf16['tokens_per_second']:.2f} tok/s "
        f"({base_bf16['speedup_vs_normal']:.3f}x).",
        "",
        "## Candidate gate (`k=8`, one question, 128 tokens/turn)",
        "",
        "| draft | parameters | output tok/step | decision |",
        "|---|---:|---:|---|",
    ]
    params = {
        "meta-llama/Llama-3.2-1B": "1.24B",
        "meta-llama/Llama-3.2-1B-Instruct": "1.24B",
        "meta-llama/Llama-3.2-3B": "3.21B",
        "Axcel7766/Llama3.1-8b-drafter-340m": "338M",
        "Axcel7766/Llama3.1-8b-drafter-500m": "494M",
        "Axcel7766/Llama3.1-8b-drafter-500m-from-Llama3.2-1b": "494M",
    }
    for row in data["gates"]:
        lines.append(
            f"| `{row['model']}` | {params[row['model']]} | {row['tokens_per_step']:.3f} | {row['decision']} |"
        )
    lines += [
        "",
        "## Five-question comparison",
        "",
        "| draft | k | output tok/step | quantized tok/s | BF16 tok/s |",
        "|---|---:|---:|---:|---:|",
    ]
    one_b_by_k: dict[int, dict[str, dict[str, Any]]] = {}
    for row in data["one_b_results"]:
        one_b_by_k.setdefault(int(row["k"]), {})[row["precision"]] = row
    for k in sorted(one_b_by_k):
        group = one_b_by_k[k]
        lines.append(
            f"| Llama-3.2-1B | {k} | {group['sphinx_quantized']['tokens_per_step']:.3f} | "
            f"{group['sphinx_quantized']['tokens_per_second']:.2f} | {group['bf16']['tokens_per_second']:.2f} |"
        )
    for row in data["three_b_results"]:
        lines.append(
            f"| Llama-3.2-3B | {row['k']} | {row['tokens_per_step']:.3f} | "
            f"<={row['throughput_upper_bound']['sphinx_quantized']['tokens_per_second']:.2f} | "
            f"<={row['throughput_upper_bound']['bf16']['tokens_per_second']:.2f} |"
        )
    lines += [
        "",
        "The 3B entries are strict optimistic upper bounds, not scheduled estimates. Even assuming ideal 4-bit/BF16 parameter streaming at 64 GB/s and zero scale, activation, or execution overhead, the 3B model cannot reach the 1B winner. This makes a full 3B Voyager compile unnecessary for the breadth decision.",
        "",
        "## Interpretation",
        "",
        "- The official 3B model improves `k=8` acceptance from 5.894 to 6.547 output tokens/step, only 11.1%, while containing 2.59x as many parameters.",
        "- The official 1B-Instruct variant is the same size as the 1B base draft but has lower acceptance against the base 8B target, so it is dominated.",
        "- The community 340M/500M checkpoints are tokenizer-compatible and loadable, but their near-one-token-per-step gate results make them unusable here.",
        "- No prompt lookup, tree drafting, adaptive schedule, or other hybrid method was used. Every ranked run is fixed-length, lossless neural speculative decoding.",
        "",
        "## Scope and cost",
        "",
        "The full comparisons use MT-Bench questions 81–85, both turns, greedy FP16 acceptance on A10G, and up to 512 generated tokens per turn. Gate runs use question 81 and 128 tokens per turn. The five-question Llama-3.2-1B results and Voyager schedules were reused from the prior sweep.",
        "",
        f"New generation time was approximately {data['new_modal_generation_gpu_hours']:.2f} A10G-hours, excluding model/container loading. "
        "Throughput combines measured acceptance with context-512 Voyager schedules; the 3B values are physical upper bounds as described above.",
        "",
        "## Artifacts",
        "",
        f"- Machine-readable comparison: `{(OUT / 'comparison.json').relative_to(ROOT)}`",
        "- New logs: `run_logs/modal/gpu_suite_limit{1,5}_llama31_*`",
        f"- Reused 1B comparison: `{BASE_COMPARISON.relative_to(ROOT)}`",
        "- Modal matrix: `scripts/run_on_modal.py`",
        "- Summarizer: `tools/summarize_llama31_draft_breadth.py`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    base = json.loads(BASE_COMPARISON.read_text())
    gates = gate_results()
    three_b = three_b_results(base)
    new_seconds = sum(row["reference_runner_elapsed_seconds"] for row in gates)
    new_seconds += sum(row["reference_runner_elapsed_seconds"] for row in three_b)
    data = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "target_model": TARGET,
        "winner": "meta-llama/Llama-3.2-1B",
        "gates": gates,
        "one_b_results": base["results"],
        "three_b_results": three_b,
        "new_modal_generation_gpu_hours": new_seconds / 3600,
        "three_b_parameter_count": THREE_B_PARAMETERS,
        "three_b_cost_method": "optimistic raw parameter streaming lower bound at 64 GB/s",
    }
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    (OUT / "comparison.json").write_text(json.dumps(data, indent=2) + "\n")
    REPORT.write_text(make_report(data))
    print(f"wrote {OUT / 'comparison.json'}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
