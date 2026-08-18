#!/usr/bin/env python3
"""Summarize official EAGLE-1, Medusa-2, and EAGLE-3 follow-up runs."""

from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = ROOT / "run_logs/modal/followups_20260816"
OUTPUT = ROOT / "voyager_out/followups_steps1_3_ctx512_20260816"


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def answer_map(path: Path) -> dict[str, list[str]]:
    return {
        str(row["question_id"]): row["choices"][0]["turns"]
        for row in read_jsonl(path)
    }


def agreement(candidate: Path, baseline: Path) -> dict[str, Any]:
    left, right = answer_map(candidate), answer_map(baseline)
    exact_turns = 0
    exact_questions = 0
    total_turns = 0
    mismatches: list[dict[str, Any]] = []
    for question_id, candidate_turns in left.items():
        baseline_turns = right[question_id]
        question_exact = True
        for turn_index, (candidate_text, baseline_text) in enumerate(
            zip(candidate_turns, baseline_turns), start=1
        ):
            total_turns += 1
            if candidate_text == baseline_text:
                exact_turns += 1
            else:
                question_exact = False
                mismatches.append(
                    {
                        "question_id": question_id,
                        "turn_index": turn_index,
                        "candidate_characters": len(candidate_text),
                        "baseline_characters": len(baseline_text),
                    }
                )
        exact_questions += int(question_exact)
    return {
        "exact_turns": exact_turns,
        "total_turns": total_turns,
        "exact_turn_fraction": exact_turns / total_turns,
        "exact_questions": exact_questions,
        "total_questions": len(left),
        "first_mismatches": mismatches[:10],
    }


def trace_acceptance(path: Path) -> dict[str, Any]:
    turns = read_jsonl(path)
    widths = [int(width) for turn in turns for width in turn["appended_widths"]]
    carry = [int(width) for turn in turns for width in turn["appended_widths"][:-1]]
    return {
        "turns": len(turns),
        "steps": len(widths),
        "tokens": sum(widths),
        "tokens_per_step": sum(widths) / len(widths),
        "width_histogram": dict(sorted(Counter(widths).items())),
        "carry_width_histogram": dict(sorted(Counter(carry).items())),
        "carry_widths": carry,
    }


def drafter_costs(path: Path, mode: str | None = None) -> dict[int, float]:
    result: dict[int, float] = {}
    for row in read_csv(path):
        if mode is None or row.get("mode") == mode:
            result[int(row["size"])] = float(row["ms"])
    return result


def affine_target(one_path: Path, two_path: Path, layers: int = 32) -> float:
    one = read_csv(one_path)[0]
    two = read_csv(two_path)[0]
    return float(one["ms"]) + (layers - 1) * (float(two["ms"]) - float(one["ms"]))


def result_row(
    *,
    method: str,
    family: str,
    precision: str,
    nodes: int,
    baseline_ms: float,
    tokens_per_step: float,
    target_ms: float,
    auxiliary_ms: float,
    carry_ms: float = 0.0,
) -> dict[str, Any]:
    step_ms = target_ms + auxiliary_ms + carry_ms
    output_ms = step_ms / tokens_per_step
    return {
        "method": method,
        "model_family": family,
        "precision": precision,
        "verification_nodes": nodes,
        "tokens_per_step": tokens_per_step,
        "normal_baseline_ms": baseline_ms,
        "target_verify_ms": target_ms,
        "heads_or_frontier_ms": auxiliary_ms,
        "carry_or_other_draft_ms": carry_ms,
        "step_ms": step_ms,
        "ms_per_output_token": output_ms,
        "tokens_per_second": 1000.0 / output_ms,
        "speedup_vs_matching_normal": baseline_ms / output_ms,
        "break_even_tokens_per_step": step_ms / baseline_ms,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    eagle1 = trace_acceptance(RUN_ROOT / "eagle1_official_limit20/eagle_traces.jsonl")
    eagle1_differential = trace_acceptance(
        RUN_ROOT / "eagle1_official_limit20_max1024/eagle_traces.jsonl"
    )
    medusa_summary = read_json(RUN_ROOT / "medusa2_official_limit20/summary.json")
    medusa_tps = medusa_summary["results"][0]["tokens_per_step"]
    eagle3 = trace_acceptance(RUN_ROOT / "eagle3_official_limit20/eagle_traces.jsonl")

    eagle1_previous = read_json(
        ROOT / "voyager_out/eagle1_comparison_ctx512_20260816/comparison.json"
    )
    e1_costs = {row["precision"]: row for row in eagle1_previous["eagle_results"]}
    llama = read_json(
        ROOT / "voyager_out/llama_assisted_sphinx_ctx512_20260814-004300/comparison.json"
    )
    llama_normal = {
        row["precision"]: row["step_latency_ms"]
        for row in llama["results"]
        if row["method"] == "normal_decode"
    }
    llama_standard = {
        row["precision"]: row
        for row in llama["results"]
        if row["method"] == "standard_speculative_decode_k5"
    }

    medusa_costs = read_json(
        ROOT / "voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235830/comparison.json"
    )
    medusa_n64 = next(point for point in medusa_costs["points"] if point["tree_nodes"] == 64)
    vicuna_baselines = {
        "bf16": medusa_costs["baselines"]["bf16_ms"],
        "sphinx_quantized": medusa_costs["baselines"]["sphinx_quantized_ms"],
    }

    e3_bf16 = ROOT / "voyager_out/eagle3_drafter_bf16_ctx512_20260816/drafter_sweep.csv"
    e3_quant = ROOT / "voyager_out/eagle3_drafter_quant_ctx512_20260816/drafter_sweep.csv"
    e3_target_root = ROOT / "voyager_out/eagle3_target_ctx512_20260816/probes/target"

    rows: list[dict[str, Any]] = []
    for precision in ("bf16", "sphinx_quantized"):
        previous = e1_costs[precision]
        carry_costs = previous["drafter_cost_ms_by_width"]
        carry_ms = sum(float(carry_costs[str(width)]) if str(width) in carry_costs else float(carry_costs[width]) for width in eagle1["carry_widths"]) / eagle1["steps"]
        rows.append(
            result_row(
                method="official_eagle1",
                family="Vicuna-7B-v1.3",
                precision=precision,
                nodes=26,
                baseline_ms=float(previous["baseline_ms"]),
                tokens_per_step=eagle1["tokens_per_step"],
                target_ms=float(previous["target_verify_ms_per_step"]),
                auxiliary_ms=float(previous["tree_frontier_draft_ms_per_step"]),
                carry_ms=carry_ms,
            )
        )

        if precision == "bf16":
            target_ms = float(medusa_n64["bf16_target_ms"])
            step_ms = float(medusa_n64["bf16_medusa_ms"])
        else:
            target_ms = float(medusa_n64["quant_target_ms"])
            step_ms = float(medusa_n64["quant_medusa_ms"])
        rows.append(
            result_row(
                method="official_medusa2",
                family="Vicuna-7B-v1.5-Medusa2",
                precision=precision,
                nodes=64,
                baseline_ms=vicuna_baselines[precision],
                tokens_per_step=medusa_tps,
                target_ms=target_ms,
                auxiliary_ms=step_ms - target_ms,
            )
        )

        drafter_path = e3_bf16 if precision == "bf16" else e3_quant
        carry_cost = drafter_costs(drafter_path, "carry")
        frontier_cost = next(iter(drafter_costs(drafter_path, "frontier").values()))
        carry_ms = sum(carry_cost[width] for width in eagle3["carry_widths"]) / eagle3["steps"]
        target_ms = affine_target(
            e3_target_root / precision / "N60/L1/decode_sweep.csv",
            e3_target_root / precision / "N60/L2/decode_sweep.csv",
        )
        rows.append(
            result_row(
                method="official_eagle3",
                family="Llama-3.1-8B-Instruct",
                precision=precision,
                nodes=60,
                baseline_ms=float(llama_normal[precision]),
                tokens_per_step=eagle3["tokens_per_step"],
                target_ms=target_ms,
                auxiliary_ms=5 * frontier_cost,
                carry_ms=carry_ms,
            )
        )

    agreement_checks = {
        "eagle1_official_vs_own_baseline_512": agreement(
            RUN_ROOT / "eagle1_official_limit20/eagle_answers.jsonl",
            RUN_ROOT / "eagle1_official_limit20/baseline_answers.jsonl",
        ),
        "medusa2_vs_own_baseline": agreement(
            RUN_ROOT / "medusa2_official_limit20/medusa2_answers.jsonl",
            RUN_ROOT / "medusa2_official_limit20/baseline_answers.jsonl",
        ),
        "eagle3_vs_own_baseline": agreement(
            RUN_ROOT / "eagle3_official_limit20/eagle_answers.jsonl",
            RUN_ROOT / "eagle3_official_limit20/baseline_answers.jsonl",
        ),
        "eagle1_official_vs_local_implementation_1024": agreement(
            RUN_ROOT / "eagle1_official_limit20_max1024/eagle_answers.jsonl",
            ROOT / "run_logs/modal/limit20_eagle/eagle1_answers.jsonl",
        ),
    }

    payload = {
        "status": "complete",
        "context_length": 512,
        "official_revisions": {
            "eagle1": "996026ef8645b1205f51109c654c5d4a4b7922ab",
            "eagle3": "cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b",
            "medusa2": "e2a5d20c048a9b0a4092e6933c34313687422518",
        },
        "runs": {
            "official_eagle1_512": eagle1,
            "official_eagle1_1024_differential": eagle1_differential,
            "official_medusa2": medusa_summary,
            "official_eagle3": eagle3,
        },
        "results": rows,
        "agreement_checks": agreement_checks,
        "llama_standard_sd_reference": llama_standard,
        "caveats": [
            "Throughput is Voyager scheduled-cycle projection, not Sphinx RTL or silicon wall-clock measurement.",
            "Target costs use one-/two-layer affine extrapolation to 32 layers.",
            "All schedules use a fixed modeled KV/context length of 512; costs are not recompiled or weighted at each observed generation context.",
            "EAGLE-3 drafter weights are random with exact checkpoint tensor shapes; cycles depend on shapes, but calibration values can perturb quantization scales.",
            "Candidate selection, top-k, posterior checks, accepted-path KV compaction, and controller overhead are excluded.",
            "Voyager reports zero DRAM KV bytes for the EAGLE-3 and quantized target graphs, so KV traffic is missing or misclassified.",
            "Quantized throughput applies FP16 GPU acceptance; actual quantized acceptance and output quality were not measured.",
            "FP16 tree verification was not text-identical to sequential greedy decoding on every turn; exact-match counts are reported and require first-divergence debugging before lossless claims.",
        ],
    }
    for acceptance in (
        payload["runs"]["official_eagle1_512"],
        payload["runs"]["official_eagle1_1024_differential"],
        payload["runs"]["official_eagle3"],
    ):
        acceptance.pop("carry_widths", None)

    (OUTPUT / "comparison.json").write_text(json.dumps(payload, indent=2) + "\n")
    with (OUTPUT / "component_breakdown.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    lines = [
        "# Official follow-up results: steps 1–3",
        "",
        "| Method | Precision | tok/step | Step ms | tok/s | Speedup |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['method']} | {row['precision']} | {row['tokens_per_step']:.3f} | "
            f"{row['step_ms']:.3f} | {row['tokens_per_second']:.2f} | "
            f"{row['speedup_vs_matching_normal']:.2f}× |"
        )
    lines += [
        "",
        "## Output agreement",
        "",
        "| Check | Exact turns | Exact questions |",
        "|---|---:|---:|",
    ]
    for name, check in agreement_checks.items():
        lines.append(
            f"| {name} | {check['exact_turns']}/{check['total_turns']} | "
            f"{check['exact_questions']}/{check['total_questions']} |"
        )
    lines += ["", "## Caveats", ""] + [f"- {item}" for item in payload["caveats"]]
    (OUTPUT / "summary.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"output": str(OUTPUT), "results": rows}, indent=2))


if __name__ == "__main__":
    main()
