#!/usr/bin/env python3
"""Assemble a scope-matched Vicuna EAGLE-1 throughput projection.

This script performs no model compilation.  It combines:

* measured greedy EAGLE acceptance from the stored MT-Bench trace;
* an exact N=26 Vicuna target-verification estimate;
* Voyager EAGLE drafter estimates for the five static-tree frontiers; and
* one incremental drafter-cache carry forward between consecutive steps.

The full-prefix ``eagle_draft_warmup`` in the reference decoder is deliberately
not charged.  A deployable decoder carries the drafter KV cache and ingests only
the feature/token pairs appended by the previous step.  The final step of each
turn needs no carry forward, so the calculation uses the trace event-for-event
instead of simply assuming six draft calls per step.
"""

from __future__ import annotations

import argparse
import csv
from collections import Counter
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TRACE = ROOT / "run_logs/modal/limit20_eagle/eagle1_answers.traces.jsonl"
DEFAULT_BF16_TARGET = (
    ROOT / "voyager_out/eagle1_target_bf16_ctx512_20260816/latency_sweep.csv"
)
DEFAULT_QUANT_TARGET_L1 = (
    ROOT
    / "voyager_out/eagle1_target_quant_ctx512_20260816/N026/L1/decode_sweep.csv"
)
DEFAULT_QUANT_TARGET_L2 = (
    ROOT
    / "voyager_out/eagle1_target_quant_ctx512_20260816/N026/L2/decode_sweep.csv"
)
DEFAULT_BF16_BASELINE = (
    ROOT
    / "voyager_out/medusa_p1_bf16_selected_isolated_ctx512_20260813/N001/result.json"
)
DEFAULT_QUANT_COMPARISON = (
    ROOT
    / "voyager_out/sphinx_quantized_selected_comparison_ctx512_20260813-235830/comparison.json"
)
DEFAULT_BF16_DRAFTER = [
    ROOT / "voyager_out/eagle_drafter_fp16_ctx512_20260816/drafter_sweep.csv",
    ROOT / "voyager_out/eagle_drafter_fp16_p5p6_ctx512_20260816/drafter_sweep.csv",
]
DEFAULT_QUANT_DRAFTER = [
    ROOT / "voyager_out/eagle_drafter/drafter_sweep.csv",
    ROOT / "voyager_out/eagle_drafter_quant_p5p6_ctx512_20260816/drafter_sweep.csv",
]
DEFAULT_MEDUSA_TRACE_ROOT = ROOT / "run_logs/modal/gpu_suite_limit20"
DEFAULT_OUTPUT = ROOT / "voyager_out/eagle1_comparison_ctx512_20260816"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace-jsonl", type=Path, default=DEFAULT_TRACE)
    parser.add_argument("--bf16-target-csv", type=Path, default=DEFAULT_BF16_TARGET)
    parser.add_argument("--quant-target-l1-csv", type=Path, default=DEFAULT_QUANT_TARGET_L1)
    parser.add_argument("--quant-target-l2-csv", type=Path, default=DEFAULT_QUANT_TARGET_L2)
    parser.add_argument("--bf16-baseline-json", type=Path, default=DEFAULT_BF16_BASELINE)
    parser.add_argument("--quant-comparison-json", type=Path, default=DEFAULT_QUANT_COMPARISON)
    parser.add_argument(
        "--bf16-drafter-csv",
        type=Path,
        nargs="+",
        default=DEFAULT_BF16_DRAFTER,
    )
    parser.add_argument(
        "--quant-drafter-csv",
        type=Path,
        nargs="+",
        default=DEFAULT_QUANT_DRAFTER,
    )
    parser.add_argument("--medusa-trace-root", type=Path, default=DEFAULT_MEDUSA_TRACE_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_drafter_costs(paths: list[Path]) -> dict[int, float]:
    costs: dict[int, float] = {}
    for path in paths:
        for row in read_csv_rows(path):
            width = int(row["size"])
            latency = float(row["ms"])
            if width in costs and abs(costs[width] - latency) > 1e-9:
                raise ValueError(f"Conflicting P={width} costs across drafter CSVs")
            costs[width] = latency
    return costs


def read_bf16_target(path: Path, nodes: int) -> float:
    matches = [row for row in read_csv_rows(path) if int(row["tree_nodes"]) == nodes]
    if len(matches) != 1 or matches[0]["status"] != "complete":
        raise ValueError(f"Expected one complete N={nodes} row in {path}")
    return float(matches[0]["target_ms"])


def read_quant_probe(path: Path, nodes: int) -> dict[str, float]:
    matches = [row for row in read_csv_rows(path) if int(row["size"]) == nodes]
    if len(matches) != 1:
        raise ValueError(f"Expected one N={nodes} row in {path}")
    row = matches[0]
    return {"cycles": float(row["cycles"]), "ms": float(row["ms"])}


def affine_32(one: dict[str, float], two: dict[str, float]) -> dict[str, float]:
    return {name: one[name] + 31 * (two[name] - one[name]) for name in one}


def aggregate_eagle_trace(path: Path) -> dict[str, Any]:
    turns = read_jsonl(path)
    steps = [step for turn in turns for step in turn["trace"]]
    if not steps:
        raise ValueError(f"No EAGLE steps found in {path}")

    frontier_sequences = Counter(
        tuple(int(width) for width in step["draft_forward_positions"][1:])
        for step in steps
    )
    if len(frontier_sequences) != 1:
        raise ValueError(f"Expected one static frontier sequence, found {frontier_sequences}")
    frontier_widths = list(next(iter(frontier_sequences)))

    # A carry update is needed before the next step, not after the final step
    # of a turn.  Its width equals the number of feature/token pairs appended
    # by the preceding step.
    carry_widths = [
        int(step["tokens_per_step"])
        for turn in turns
        for step in turn["trace"][:-1]
    ]
    appended = sum(int(step["tokens_per_step"]) for step in steps)
    return {
        "turns": len(turns),
        "steps": len(steps),
        "appended_tokens": appended,
        "tokens_per_step": appended / len(steps),
        "tree_nodes": sorted({int(step["tree_node_count"]) for step in steps}),
        "frontier_widths": frontier_widths,
        "carry_width_histogram": dict(sorted(Counter(carry_widths).items())),
        "carry_widths": carry_widths,
        "output_tokens_per_step_histogram": dict(
            sorted(Counter(int(step["tokens_per_step"]) for step in steps).items())
        ),
    }


def assemble_precision(
    name: str,
    baseline_ms: float,
    target_ms: float,
    drafter_costs: dict[int, float],
    trace: dict[str, Any],
) -> dict[str, Any]:
    required = set(trace["frontier_widths"]) | set(trace["carry_widths"])
    missing = sorted(required - set(drafter_costs))
    if missing:
        raise ValueError(f"{name} drafter CSVs are missing widths {missing}")

    frontier_ms = sum(drafter_costs[width] for width in trace["frontier_widths"])
    carry_total_ms = sum(drafter_costs[width] for width in trace["carry_widths"])
    total_ms = (
        trace["steps"] * (target_ms + frontier_ms)
        + carry_total_ms
    )
    step_ms = total_ms / trace["steps"]
    ms_per_output = total_ms / trace["appended_tokens"]
    return {
        "precision": name,
        "baseline_ms": baseline_ms,
        "target_verify_ms_per_step": target_ms,
        "tree_frontier_draft_ms_per_step": frontier_ms,
        "carry_draft_ms_total": carry_total_ms,
        "carry_draft_ms_amortized_per_step": carry_total_ms / trace["steps"],
        "draft_ms_amortized_per_step": frontier_ms + carry_total_ms / trace["steps"],
        "step_ms": step_ms,
        "tokens_per_step": trace["tokens_per_step"],
        "ms_per_output_token": ms_per_output,
        "tokens_per_second": 1000.0 / ms_per_output,
        "speedup_vs_matching_normal": baseline_ms / ms_per_output,
        "break_even_tokens_per_step": step_ms / baseline_ms,
        "drafter_cost_ms_by_width": dict(sorted(drafter_costs.items())),
    }


def medusa_acceptance(trace_root: Path, nodes: int) -> float | None:
    path = trace_root / f"medusa_tree{nodes}_answers.traces.jsonl"
    if not path.exists():
        return None
    steps = [step for row in read_jsonl(path) for step in row["trace"]]
    if not steps:
        return None
    return sum(int(step["tokens_per_step"]) for step in steps) / len(steps)


def medusa_rows(comparison: dict[str, Any], trace_root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for point in comparison["points"]:
        nodes = int(point["tree_nodes"])
        tokens_per_step = medusa_acceptance(trace_root, nodes)
        if tokens_per_step is None:
            continue
        for precision, step_key, baseline_key in (
            ("bf16", "bf16_medusa_ms", "bf16_ms"),
            ("sphinx_quantized", "quant_medusa_ms", "sphinx_quantized_ms"),
        ):
            step_ms = float(point[step_key])
            baseline_ms = float(comparison["baselines"][baseline_key])
            ms_per_output = step_ms / tokens_per_step
            rows.append(
                {
                    "method": "medusa_1_p1_projection",
                    "precision": precision,
                    "tree_nodes": nodes,
                    "tokens_per_step": tokens_per_step,
                    "step_ms": step_ms,
                    "ms_per_output_token": ms_per_output,
                    "tokens_per_second": 1000.0 / ms_per_output,
                    "speedup_vs_matching_normal": baseline_ms / ms_per_output,
                }
            )
    return rows


def write_component_csv(path: Path, results: list[dict[str, Any]]) -> None:
    fields = [
        "precision",
        "baseline_ms",
        "target_verify_ms_per_step",
        "tree_frontier_draft_ms_per_step",
        "carry_draft_ms_amortized_per_step",
        "draft_ms_amortized_per_step",
        "step_ms",
        "tokens_per_step",
        "ms_per_output_token",
        "tokens_per_second",
        "speedup_vs_matching_normal",
        "break_even_tokens_per_step",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            writer.writerow({field: result[field] for field in fields})


def write_summary(path: Path, payload: dict[str, Any]) -> None:
    trace = payload["acceptance"]
    results = payload["eagle_results"]
    medusa_best = payload["best_measured_medusa_by_precision"]
    lines = [
        "# Vicuna-7B EAGLE-1 Sphinx projection",
        "",
        f"- Measured workload: {trace['turns']} turns, {trace['appended_tokens']} output tokens, {trace['steps']} EAGLE steps",
        f"- Measured output yield: **{trace['tokens_per_step']:.6f} tokens/step**",
        f"- Target verification: N={trace['tree_nodes'][0]} dense tree-cost proxy",
        f"- Tree frontiers: `{trace['frontier_widths']}` plus one incremental cache-carry forward between steps",
        "- Context/KV length: 512; KV cache remains BF16",
        "",
        "| Precision | Normal ms/token | Target ms/step | Tree draft ms/step | Carry ms/step | Total ms/step | ms/output | tok/s | Speedup |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result['precision']} | {result['baseline_ms']:.6f} | "
            f"{result['target_verify_ms_per_step']:.6f} | "
            f"{result['tree_frontier_draft_ms_per_step']:.6f} | "
            f"{result['carry_draft_ms_amortized_per_step']:.6f} | "
            f"{result['step_ms']:.6f} | {result['ms_per_output_token']:.6f} | "
            f"**{result['tokens_per_second']:.3f}** | "
            f"**{result['speedup_vs_matching_normal']:.3f}x** |"
        )

    lines += [
        "",
        "## Matched Vicuna snapshot",
        "",
        "| Precision | Method | N | tokens/step | tok/s | Speedup |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f"| {result['precision']} | EAGLE-1 | {trace['tree_nodes'][0]} | "
            f"{result['tokens_per_step']:.4f} | {result['tokens_per_second']:.3f} | "
            f"{result['speedup_vs_matching_normal']:.3f}x |"
        )
        medusa = medusa_best.get(result["precision"])
        if medusa is not None:
            lines.append(
                f"| {result['precision']} | Medusa-1 P=1 projection | {medusa['tree_nodes']} | "
                f"{medusa['tokens_per_step']:.4f} | {medusa['tokens_per_second']:.3f} | "
                f"{medusa['speedup_vs_matching_normal']:.3f}x |"
            )

    lines += [
        "",
        "The existing Vicuna-160M standard-SD run has measured acceptance but not yet a scope-matched compiled draft cost, so it is intentionally absent from this latency table.",
        "",
        "## Important caveats",
        "",
    ]
    lines.extend(f"- {caveat}" for caveat in payload["caveats"])
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    trace = aggregate_eagle_trace(args.trace_jsonl)
    if trace["tree_nodes"] != [26]:
        raise ValueError(f"Expected an N=26 EAGLE trace, found {trace['tree_nodes']}")

    bf16_baseline_payload = read_json(args.bf16_baseline_json)
    bf16_baseline = float(bf16_baseline_payload["points"][0]["target_ms"])
    comparison = read_json(args.quant_comparison_json)
    quant_baseline = float(comparison["baselines"]["sphinx_quantized_ms"])

    bf16_target = read_bf16_target(args.bf16_target_csv, 26)
    quant_one = read_quant_probe(args.quant_target_l1_csv, 26)
    quant_two = read_quant_probe(args.quant_target_l2_csv, 26)
    quant_target = affine_32(quant_one, quant_two)

    results = [
        assemble_precision(
            "bf16",
            bf16_baseline,
            bf16_target,
            read_drafter_costs(args.bf16_drafter_csv),
            trace,
        ),
        assemble_precision(
            "sphinx_quantized",
            quant_baseline,
            quant_target["ms"],
            read_drafter_costs(args.quant_drafter_csv),
            trace,
        ),
    ]

    medusa = medusa_rows(comparison, args.medusa_trace_root)
    best_medusa: dict[str, dict[str, Any]] = {}
    for precision in ("bf16", "sphinx_quantized"):
        candidates = [row for row in medusa if row["precision"] == precision]
        if candidates:
            best_medusa[precision] = max(candidates, key=lambda row: row["tokens_per_second"])

    payload = {
        "status": "complete",
        "model": "lmsys/vicuna-7b-v1.3",
        "context_length": 512,
        "acceptance": {key: value for key, value in trace.items() if key != "carry_widths"},
        "eagle_results": results,
        "medusa_points_with_measured_acceptance": medusa,
        "best_measured_medusa_by_precision": best_medusa,
        "quantized_target_affine_probes": {"one_layer": quant_one, "two_layers": quant_two},
        "sources": {
            "trace_jsonl": str(args.trace_jsonl.resolve()),
            "bf16_target_csv": str(args.bf16_target_csv.resolve()),
            "quant_target_l1_csv": str(args.quant_target_l1_csv.resolve()),
            "quant_target_l2_csv": str(args.quant_target_l2_csv.resolve()),
            "bf16_drafter_csv": [str(path.resolve()) for path in args.bf16_drafter_csv],
            "quant_drafter_csv": [str(path.resolve()) for path in args.quant_drafter_csv],
        },
        "caveats": [
            "These are Voyager latency projections plus FP16 GPU-measured acceptance, not measured Sphinx wall-clock throughput.",
            "The BF16 N=26 target and the quantized N=26 target are 1-/2-layer affine extrapolations to 32 decoder layers.",
            "The quantized target wrapper omits embedding lookup and is not perfectly scope-matched to the full-HF BF16 target graph.",
            "Quantized acceptance is assumed equal to the measured FP16 acceptance; quantization quality is deliberately deferred.",
            "Candidate construction, top-k selection, posterior evaluation, accepted-path KV compaction, and controller overhead remain excluded.",
            "Voyager reports dram_kv_bytes=0 for the quantized cached-attention graphs, so KV traffic is absent or misclassified.",
            "The incremental EAGLE carry cost assumes a deployable persistent drafter cache; the current reference decoder rebuilds that cache from the full prefix for inspectability.",
        ],
    }

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "comparison.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n"
    )
    write_component_csv(output_dir / "component_breakdown.csv", results)
    write_summary(output_dir / "summary.md", payload)
    print(f"Wrote {output_dir / 'comparison.json'}")
    print(f"Wrote {output_dir / 'component_breakdown.csv'}")
    print(f"Wrote {output_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
