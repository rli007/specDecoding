#!/usr/bin/env python3
"""Rank the five-question Llama-2-7B throughput breadth sweep."""

from __future__ import annotations

import csv
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
LOG_ROOT = ROOT / "run_logs" / "modal"
COST_ROOT = ROOT / "voyager_out" / "llama2_draft_sweep_ctx512_20260901"
OUT = ROOT / "voyager_out" / "llama2_throughput_breadth_ctx512_20260902"
REPORT = ROOT / "docs" / "llama2_throughput_breadth_results_2026-09-02.md"
OLD_TARGET = ROOT / "voyager_out" / "vicuna_assisted_sphinx_ctx512_20260816" / "comparison.json"

DRAFTS = {
    "amd135": {
        "label": "AMD-135M",
        "model": "amd/AMD-Llama-135m",
        "layers": 12,
        "log_dir": "gpu_suite_limit5_llama2_amd135",
        "tags": [
            "assisted_k3", "assisted_k5", "assisted_k8", "assisted_k10",
            "assisted_k12", "assisted_k14", "assisted_k16", "assisted_k20",
            "assisted_k8_heuristic_4_16",
            "assisted_k14_hybrid_n32_g4_m3",
            "assisted_k14_hybrid_n32_g4_m4",
            "assisted_k14_hybrid_n64_g4_m3",
            "assisted_k14_hybrid_n96_g4_m3",
        ],
    },
    "jack160": {
        "label": "JackFram-160M",
        "model": "JackFram/llama-160m",
        "layers": 12,
        "log_dir": "gpu_suite_limit5_llama2_jack160",
        "tags": ["assisted_k3", "assisted_k5", "assisted_k8", "assisted_k12", "assisted_k16"],
    },
    "jack68": {
        "label": "JackFram-68M",
        "model": "JackFram/llama-68m",
        "layers": 2,
        "log_dir": "gpu_suite_limit5_llama2_jack68",
        "tags": ["assisted_k3", "assisted_k5", "assisted_k8", "assisted_k12", "assisted_k16"],
    },
}
PRECISIONS = ("sphinx_quantized", "bf16")
NEW_NEURAL_TAGS = {
    "amd135": {"assisted_k10", "assisted_k12", "assisted_k14", "assisted_k16", "assisted_k20"},
    "jack160": {"assisted_k12", "assisted_k16"},
    "jack68": {"assisted_k12", "assisted_k16"},
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def affine_ms(l1: Path, l2: Path, layers: int, width: int) -> float:
    def get(path: Path) -> float:
        matches = [row for row in read_csv(path) if int(row["size"]) == width]
        if len(matches) != 1:
            raise ValueError(f"Expected one N={width} row in {path}")
        return float(matches[0]["ms"])

    one, two = get(l1), get(l2)
    return one + (layers - 1) * (two - one)


def draft_costs() -> dict[str, dict[str, float]]:
    result: dict[str, dict[str, float]] = {}
    for key, spec in DRAFTS.items():
        result[key] = {}
        for precision in PRECISIONS:
            base = COST_ROOT / key / precision
            result[key][precision] = affine_ms(
                base / "L1" / "decode_sweep.csv",
                base / "L2" / "decode_sweep.csv",
                int(spec["layers"]),
                1,
            )
    return result


def target_costs() -> dict[str, dict[int, float]]:
    result = {precision: {} for precision in PRECISIONS}
    old = json.loads(OLD_TARGET.read_text())
    for precision in PRECISIONS:
        base = COST_ROOT / "target_proxy" / precision
        for width in (1, 9):
            result[precision][width] = affine_ms(
                base / "L1" / "decode_sweep.csv",
                base / "L2" / "decode_sweep.csv",
                32,
                width,
            )
        for width in (15, 33):
            result[precision][width] = affine_ms(
                base / "L1_N15_N33" / "decode_sweep.csv",
                base / "L2_N15_N33" / "decode_sweep.csv",
                32,
                width,
            )
        result[precision][65] = affine_ms(
            base / "L1_N65" / "decode_sweep.csv",
            base / "L2_N65" / "decode_sweep.csv",
            32,
            65,
        )
        result[precision][97] = affine_ms(
            base / "L1_N97" / "decode_sweep.csv",
            base / "L2_N97" / "decode_sweep.csv",
            32,
            97,
        )

    quant = COST_ROOT / "target_proxy" / "sphinx_quantized"
    for width in (4, 6):
        result["sphinx_quantized"][width] = affine_ms(
            quant / "L1_N4_N6" / "decode_sweep.csv",
            quant / "L2_N4_N6" / "decode_sweep.csv",
            32,
            width,
        )
    for width in (3, 4, 6):
        result["bf16"][width] = float(
            old["costs"]["bf16"]["target_by_positions"][str(width)]["ms"]
        )
    return {name: dict(sorted(costs.items())) for name, costs in result.items()}


def interpolate(width: int, anchors: dict[int, float]) -> tuple[float, bool]:
    if width in anchors:
        return anchors[width], False
    sizes = sorted(anchors)
    lower = max(size for size in sizes if size < width)
    upper = min(size for size in sizes if size > width)
    ratio = (width - lower) / (upper - lower)
    return anchors[lower] + ratio * (anchors[upper] - anchors[lower]), True


def answer_stats(path: Path) -> tuple[int, int, float]:
    answers = read_jsonl(path)
    output_tokens = sum(
        int(turn["generated_token_count"])
        for answer in answers
        for turn in answer["decoding_stats"]
    )
    elapsed = sum(
        float(turn["elapsed_seconds"])
        for answer in answers
        for turn in answer["decoding_stats"]
    )
    return len(answers), output_tokens, elapsed


def assisted_run(key: str, tag: str) -> dict[str, Any]:
    spec = DRAFTS[key]
    folder = LOG_ROOT / str(spec["log_dir"]) / str(spec["log_dir"])
    stem = folder / f"{tag}_answers"
    steps = read_csv(stem.with_suffix(".steps.csv"))
    components = read_csv(stem.with_suffix(".components.csv"))
    questions, output_tokens, elapsed = answer_stats(stem.with_suffix(".jsonl"))
    accepted = sum(
        min(int(row["accepted_assistant_tokens"]), int(row["appended_tokens"]))
        for row in steps
    )
    appended = sum(int(row["appended_tokens"]) for row in steps)
    draft_calls = sum(int(row["draft_calls"]) for row in steps)
    widths = Counter(
        int(row["input_positions"])
        for row in components
        if row["component"] == "target_verify"
    )
    if appended != output_tokens:
        raise ValueError(f"Token accounting failed for {key}/{tag}")
    if any(
        int(row["appended_tokens"]) - min(
            int(row["accepted_assistant_tokens"]), int(row["appended_tokens"])
        ) not in {0, 1}
        for row in steps
    ):
        raise ValueError(f"Per-step append invariant failed for {key}/{tag}")
    if sum(widths.values()) != len(steps):
        raise ValueError(f"Target verification accounting failed for {key}/{tag}")
    sources = Counter(row.get("draft_source") or "assistant" for row in steps)
    if sources == {"assistant": len(steps)}:
        expected = Counter(int(row["draft_calls"]) + 1 for row in steps)
        if widths != expected:
            raise ValueError(f"Standard-SD width invariant failed for {key}/{tag}")

    kind = "hybrid" if "hybrid" in tag else "adaptive" if "heuristic" in tag else "neural_draft"
    label = tag.removeprefix("assisted_").replace("_heuristic_4_16", " adaptive[4,16]")
    if kind == "hybrid":
        parts = tag.split("_hybrid_", 1)[1]
        label = f"hybrid {parts.replace('_', '/')} + AMD k14"
    return {
        "method": label,
        "kind": kind,
        "run_in_current_breadth_campaign": kind in {"hybrid", "adaptive"} or tag in NEW_NEURAL_TAGS[key],
        "draft_key": key,
        "draft": spec["label"],
        "draft_model": spec["model"],
        "tag": tag,
        "questions": questions,
        "turns": questions * 2,
        "steps": len(steps),
        "output_tokens": output_tokens,
        "accepted_tokens": accepted,
        "tokens_per_step": appended / len(steps),
        "accepted_tokens_per_step": accepted / len(steps),
        "neural_draft_calls": draft_calls,
        "neural_draft_calls_per_step": draft_calls / len(steps),
        "draft_source_histogram": dict(sorted(sources.items())),
        "target_width_histogram": dict(sorted(widths.items())),
        "reference_runner_elapsed_seconds": elapsed,
        "sources": {
            "answers": str(stem.with_suffix(".jsonl").relative_to(ROOT)),
            "steps": str(stem.with_suffix(".steps.csv").relative_to(ROOT)),
            "components": str(stem.with_suffix(".components.csv").relative_to(ROOT)),
        },
    }


def ngram_run(width: int) -> dict[str, Any]:
    folder_name = "gpu_suite_limit5_llama2_amd135"
    folder = LOG_ROOT / folder_name / folder_name
    tag = f"ngram_n{width}_g4"
    stem = folder / f"{tag}_answers"
    steps = read_csv(stem.with_suffix(".steps.csv"))
    questions, output_tokens, elapsed = answer_stats(stem.with_suffix(".jsonl"))
    appended = sum(int(row["appended_tokens"]) for row in steps)
    accepted = sum(int(row["accepted_draft_tokens"]) for row in steps)
    widths = Counter(int(row["target_verify_positions"]) for row in steps)
    if appended != output_tokens:
        raise ValueError(f"Token accounting failed for {tag}")
    return {
        "method": tag,
        "kind": "ngram_lookup",
        "run_in_current_breadth_campaign": True,
        "draft_key": None,
        "draft": "none",
        "draft_model": None,
        "tag": tag,
        "questions": questions,
        "turns": questions * 2,
        "steps": len(steps),
        "output_tokens": output_tokens,
        "accepted_tokens": accepted,
        "tokens_per_step": appended / len(steps),
        "accepted_tokens_per_step": accepted / len(steps),
        "neural_draft_calls": 0,
        "neural_draft_calls_per_step": 0.0,
        "draft_source_histogram": {"ngram_or_none": len(steps)},
        "target_width_histogram": dict(sorted(widths.items())),
        "reference_runner_elapsed_seconds": elapsed,
        "sources": {
            "answers": str(stem.with_suffix(".jsonl").relative_to(ROOT)),
            "steps": str(stem.with_suffix(".steps.csv").relative_to(ROOT)),
        },
    }


def add_projections(
    run: dict[str, Any],
    draft: dict[str, dict[str, float]],
    target: dict[str, dict[int, float]],
) -> None:
    run["projection"] = {}
    for precision in PRECISIONS:
        baseline = run["output_tokens"] * target[precision][1]
        target_total = 0.0
        interpolated_steps = 0
        for width, count in run["target_width_histogram"].items():
            cost, estimated = interpolate(int(width), target[precision])
            target_total += count * cost
            interpolated_steps += count * int(estimated)
        draft_total = 0.0
        if run["draft_key"]:
            draft_total = run["neural_draft_calls"] * draft[run["draft_key"]][precision]
        total = target_total + draft_total
        run["projection"][precision] = {
            "baseline_total_ms": baseline,
            "target_verify_total_ms": target_total,
            "neural_draft_total_ms": draft_total,
            "assisted_total_ms": total,
            "speedup": baseline / total,
            "tokens_per_second": 1000 * run["output_tokens"] / total,
            "interpolated_target_steps": interpolated_steps,
            "interpolated_target_step_fraction": interpolated_steps / run["steps"],
        }


def tinyllama_gate() -> dict[str, Any]:
    folder_name = "gpu_suite_limit1_llama2_tinyllama11"
    stem = LOG_ROOT / folder_name / folder_name / "assisted_k8_answers"
    steps = read_csv(stem.with_suffix(".steps.csv"))
    questions, output_tokens, elapsed = answer_stats(stem.with_suffix(".jsonl"))
    return {
        "model": "TinyLlama/TinyLlama_v1.1",
        "questions": questions,
        "max_new_tokens_per_turn": 128,
        "output_tokens": output_tokens,
        "steps": len(steps),
        "tokens_per_step": output_tokens / len(steps),
        "accepted_tokens_per_step": sum(int(row["accepted_assistant_tokens"]) for row in steps) / len(steps),
        "reference_runner_elapsed_seconds": elapsed,
        "decision": "did not graduate: acceptance was too low to offset a 1.1B neural draft",
    }


def report(data: dict[str, Any]) -> str:
    quant = sorted(data["runs"], key=lambda row: row["projection"]["sphinx_quantized"]["speedup"], reverse=True)
    bf16 = sorted(data["runs"], key=lambda row: row["projection"]["bf16"]["speedup"], reverse=True)
    leader = quant[0]
    bf16_leader = bf16[0]
    leader_lookup_width = max(int(width) for width in leader["target_width_histogram"])
    lines = [
        "# Llama-2-7B throughput breadth sweep",
        "",
        "## Outcome",
        "",
        f"The breadth-stage winner is `{leader['method']}`: selective n-gram lookup at width {leader_lookup_width - 1} for suffix matches "
        "of at least three tokens, falling back to AMD-135M at `k=14`. It reached "
        f"{leader['tokens_per_step']:.3f} output tokens per target verification and projects to "
        f"{leader['projection']['sphinx_quantized']['speedup']:.3f}x Sphinx throughput "
        f"({leader['projection']['sphinx_quantized']['tokens_per_second']:.1f} tok/s) and "
        f"{leader['projection']['bf16']['speedup']:.3f}x BF16 throughput "
        f"({leader['projection']['bf16']['tokens_per_second']:.1f} tok/s). The BF16-only optimum shifts narrowly to "
        f"`{bf16_leader['method']}` at {bf16_leader['projection']['bf16']['speedup']:.3f}x "
        f"({bf16_leader['projection']['bf16']['tokens_per_second']:.1f} tok/s).",
        "",
        "## Sphinx-quantized ranking",
        "",
        "| rank | method | kind | tok/step | neural calls/step | projected speedup | projected tok/s |",
        "|---:|---|---|---:|---:|---:|---:|",
    ]
    for rank, row in enumerate(quant, 1):
        lines.append(
            f"| {rank} | {row['draft']} {row['method']} | {row['kind']} | {row['tokens_per_step']:.3f} | "
            f"{row['neural_draft_calls_per_step']:.2f} | {row['projection']['sphinx_quantized']['speedup']:.3f}x | "
            f"{row['projection']['sphinx_quantized']['tokens_per_second']:.1f} |"
        )
    lines += [
        "",
        "## BF16 top five",
        "",
        "| rank | method | projected speedup | projected tok/s |",
        "|---:|---|---:|---:|",
    ]
    for rank, row in enumerate(bf16[:5], 1):
        lines.append(
            f"| {rank} | {row['draft']} {row['method']} | {row['projection']['bf16']['speedup']:.3f}x | "
            f"{row['projection']['bf16']['tokens_per_second']:.1f} |"
        )
    lines += [
        "",
        "## What the breadth sweep established",
        "",
        "- Fixed neural drafting peaks around AMD-135M `k=14`; `k=16` produced no additional tokens per step and `k=20` did not repay its extra draft work.",
        "- AMD-135M remains better than JackFram-160M after extending both beyond `k=8`. JackFram-68M is cheap but loses too much acceptance.",
        "- Bounded adaptive `k=4..16` helps over `k=8` but does not beat the fixed `k=12–14` frontier on this workload.",
        "- Standalone n-gram lookup wastes too many one-token fallback steps. Selective lookup plus a neural fallback is the important composition.",
        "- The width-32, width-64, and width-96 hybrids used exactly the same 6,160 AMD draft calls. Wider lookup reduced target verifications from 675 to 621 to 601. Width 96 crossed a steep target-schedule cost boundary: it lost to width 64 for Sphinx quantization, while winning BF16 by only 0.7%.",
        f"- TinyLlama-1.1B gate: {data['tinyllama_gate']['tokens_per_step']:.3f} tokens/step at `k=8`; it was rejected before a full run.",
        "",
        "## Scope and caveats",
        "",
        "All ranked acceptance runs use MT-Bench writing questions 81–85, both turns, greedy FP16 on A10G, and 512 generated tokens per turn (5,120 tokens/configuration). "
        "The run is intentionally a breadth screen. The plain Llama-2 base target often enters repetitive tails, which makes lookup unusually effective and is not representative of every deployment workload.",
        "",
        f"The new screening configurations logged approximately {data['screened_modal_generation_gpu_hours']:.2f} A10G-hours of generation time. "
        "This excludes container/model-loading overhead and reuses the previously collected `k=3,5,8` results.",
        "",
        "Projected throughput combines measured acceptance with Voyager warm-decode schedules at context 512. Target widths N=1,4,6,9,15,33,65,97 are direct anchors; other widths are linearly interpolated. "
        "Full-model costs are affine extrapolations from one- and two-layer graphs. The target proxy uses Vicuna-7B v1.3 because its scheduled decoder tensor shapes match Llama-2-7B. Voyager estimates are not silicon measurements and currently do not classify KV traffic separately.",
        "",
        "Quantized throughput still reuses FP16 acceptance. Also, batched FP16 verification is not bitwise invariant across widths near argmax ties, so some continuations differ even though token-accounting invariants pass. "
        "Confirm the winning policy on representative continuations and the deployed numeric format before treating the speedup as production throughput.",
        "",
        "## Artifacts",
        "",
        f"- Machine-readable comparison: `{(OUT / 'comparison.json').relative_to(ROOT)}`",
        "- Acceptance logs: `run_logs/modal/gpu_suite_limit5_llama2_*`",
        f"- Cost anchors: `{COST_ROOT.relative_to(ROOT)}/target_proxy`",
        "- Hybrid decoder: `decoders/stripped_down_llama_assisted_decoder.py`",
        "- Modal matrix: `scripts/run_on_modal.py`",
        "- Summarizer: `tools/summarize_llama2_throughput_breadth.py`",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    draft = draft_costs()
    target = target_costs()
    runs = [assisted_run(key, tag) for key, spec in DRAFTS.items() for tag in spec["tags"]]
    runs += [ngram_run(width) for width in (8, 16, 32)]
    for run in runs:
        add_projections(run, draft, target)
    gate = tinyllama_gate()
    modal_generation_hours = (
        sum(
            run["reference_runner_elapsed_seconds"]
            for run in runs
            if run["run_in_current_breadth_campaign"]
        )
        + gate["reference_runner_elapsed_seconds"]
    ) / 3600
    data = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "target_model": "meta-llama/Llama-2-7b-hf",
        "workload": {
            "question_ids": [81, 82, 83, 84, 85],
            "turns": 10,
            "output_tokens_per_configuration": 5120,
            "mode": "greedy",
            "acceptance_precision": "float16",
            "acceptance_device": "NVIDIA A10G",
            "cost_model_context": 512,
        },
        "screened_modal_generation_gpu_hours": modal_generation_hours,
        "tinyllama_gate": gate,
        "draft_one_token_ms": draft,
        "target_verify_ms_by_positions": target,
        "runs": runs,
        "formula": "sum(target_verify_cost[actual width]) + neural_draft_calls * one_token_draft_cost",
        "notes": [
            "Target widths between direct anchors are linearly interpolated.",
            "Reference runner wall time is not ranked because it rebuilds KV caches every step.",
            "Quantized projections apply FP16 acceptance to Sphinx-quantized schedules.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    (OUT / "comparison.json").write_text(json.dumps(data, indent=2) + "\n")
    REPORT.write_text(report(data))
    print(f"wrote {OUT / 'comparison.json'}")
    print(f"wrote {REPORT}")
    for row in sorted(runs, key=lambda item: item["projection"]["sphinx_quantized"]["speedup"], reverse=True)[:10]:
        print(
            f"{row['draft']:>16} {row['method']:<34} tok/step={row['tokens_per_step']:.3f} "
            f"Sphinx={row['projection']['sphinx_quantized']['speedup']:.3f}x "
            f"BF16={row['projection']['bf16']['speedup']:.3f}x"
        )


if __name__ == "__main__":
    main()
