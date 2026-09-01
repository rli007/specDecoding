#!/usr/bin/env python3
"""Model standard speculative decoding for Llama 3.1 8B + Llama 3.2 1B.

The target verifies ``draft_budget + 1`` positions once per speculative step.
The draft model performs ``draft_calls`` sequential one-token decode forwards.
Both BF16 and Sphinx-quantized costs use the same post-embedding wrapper in
``voyager_milestone1_decode_sweep.py`` and the same affine L1/L2 extrapolation.

Every probe is launched in a fresh, sequential subprocess.  This avoids the
large retained-memory growth seen when many Voyager graphs are compiled in one
Python process and makes the run resumable one completed CSV at a time.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from collections import Counter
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

DEFAULT_STEPS = (
    ROOT
    / "run_logs"
    / "modal"
    / "gpu_suite_limit20_llama31"
    / "assisted_k5_answers.steps.csv"
)
DEFAULT_COMPONENTS = DEFAULT_STEPS.with_name("assisted_k5_answers.components.csv")
DEFAULT_RUN_CONFIG = DEFAULT_STEPS.with_name("assisted_k5_answers.run_config.json")
TARGET_MODEL = "meta-llama/Meta-Llama-3.1-8B"
DRAFT_MODEL = "meta-llama/Llama-3.2-1B"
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
    parser.add_argument("--steps-csv", type=Path, default=DEFAULT_STEPS)
    parser.add_argument("--components-csv", type=Path, default=DEFAULT_COMPONENTS)
    parser.add_argument("--run-config", type=Path, default=DEFAULT_RUN_CONFIG)
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--target-model", default=TARGET_MODEL)
    parser.add_argument("--draft-model", default=DRAFT_MODEL)
    parser.add_argument("--target-layers", type=int, default=32)
    parser.add_argument("--draft-layers", type=int, default=16)
    parser.add_argument("--voyager-root", type=Path, default=DEFAULT_VOYAGER_ROOT)
    parser.add_argument(
        "--target-num-attention-heads",
        type=int,
        default=None,
        help="Optional projection-shape-preserving attention-head repartition for Voyager export.",
    )
    parser.add_argument(
        "--draft-num-attention-heads",
        type=int,
        default=None,
        help=(
            "Optional projection-shape-preserving attention-head repartition for Voyager export; "
            "use 6 for JackFram/llama-160m's 12x64 -> 6x128 workaround."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse a probe when its one-row decode_sweep.csv already exists.",
    )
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


def affine(one: dict[str, Any], two: dict[str, Any], layers: int) -> dict[str, Any]:
    result: dict[str, Any] = {
        "positions": one["size"],
        "probe_layers": [1, 2],
        "full_layers": layers,
    }
    for name in METRICS:
        value = one[name] + (layers - 1) * (two[name] - one[name])
        result[name] = float(value) if name == "ms" else round(value)
    result["dram_total_bytes"] = result["dram_read_bytes"] + result["dram_write_bytes"]
    return result


def run_probe(
    *,
    model: str,
    role: str,
    precision: str,
    positions: int,
    layers: int,
    context_length: int,
    tokenizer_model: str | None,
    output_dir: Path,
    resume: bool,
    voyager_root: Path = DEFAULT_VOYAGER_ROOT,
    num_attention_heads: int | None = None,
) -> dict[str, Any]:
    probe_dir = output_dir / "probes" / role / precision / f"N{positions}" / f"L{layers}"
    csv_path = probe_dir / "decode_sweep.csv"
    if resume and csv_path.is_file():
        print(f"[reuse] {role} {precision} N={positions} L={layers}", flush=True)
        return read_one_csv(csv_path)

    probe_dir.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        str(ROOT / "tools" / "voyager_milestone1_decode_sweep.py"),
        "--model_name_or_path",
        model,
        "--context_length",
        str(context_length),
        "--nodes",
        str(positions),
        "--num_layers",
        str(layers),
        "--output_dir",
        str(probe_dir),
        "--voyager_root",
        str(voyager_root),
    ]
    if tokenizer_model is not None:
        command += ["--tokenizer_name_or_path", tokenizer_model]
    if num_attention_heads is not None:
        command += ["--num_attention_heads", str(num_attention_heads)]
    if precision == "bf16":
        command += ["--no-enable_mixed_precision", "--no-quantize_attention_mask"]

    print(f"[run] {role} {precision} N={positions} L={layers}", flush=True)
    env = dict(os.environ)
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    with (probe_dir / "run.log").open("w") as log:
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
        tail = "\n".join((probe_dir / "run.log").read_text(errors="replace").splitlines()[-60:])
        raise RuntimeError(f"Probe failed ({completed.returncode}): {' '.join(command)}\n{tail}")
    return read_one_csv(csv_path)


def acceptance_summary(
    path: Path,
    components_path: Path,
    run_config_path: Path,
    target_model: str,
    draft_model: str,
) -> dict[str, Any]:
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows in {path}")

    budgets = Counter(int(row["assistant_budget"]) for row in rows)
    draft_calls = Counter(int(row["draft_calls"]) for row in rows)
    appended = Counter(int(row["appended_tokens"]) for row in rows)
    total_steps = len(rows)
    total_appended = sum(int(row["appended_tokens"]) for row in rows)
    total_accepted = sum(int(row["accepted_assistant_tokens"]) for row in rows)
    total_draft_calls = sum(int(row["draft_calls"]) for row in rows)
    if total_accepted + total_steps != total_appended:
        raise ValueError(
            "Greedy trace invariant failed: appended must equal accepted assistant tokens + one target token per step"
        )

    run_config = json.loads(run_config_path.read_text())
    run_args = run_config["args"]
    if run_args["target_model"] != target_model or run_args["assistant_model"] != draft_model:
        raise ValueError(
            "Acceptance run model IDs do not match requested compile pair: "
            f"{run_args['target_model']} + {run_args['assistant_model']}"
        )
    if run_args["mode"] != "greedy" or run_args["assistant_schedule"] != "constant":
        raise ValueError("Acceptance source must be greedy with the constant assistant schedule")

    with components_path.open(newline="") as handle:
        component_rows = list(csv.DictReader(handle))
    verify_positions = Counter(
        int(row["input_positions"])
        for row in component_rows
        if row["component"] == "target_verify"
    )
    expected_verify_positions = Counter(
        {draft_count + 1: count for draft_count, count in draft_calls.items()}
    )
    if verify_positions != expected_verify_positions:
        raise ValueError(
            "Component trace invariant failed: target verify width must be actual draft calls + 1"
        )
    return {
        "source": str(path.resolve()),
        "components_source": str(components_path.resolve()),
        "run_config_source": str(run_config_path.resolve()),
        "source_models": {
            "target": run_args["target_model"],
            "draft": run_args["assistant_model"],
        },
        "source_precision": run_args["dtype"],
        "source_device": run_args["device"],
        "source_questions": run_args["limit"],
        "source_max_new_tokens_per_turn": run_args["max_new_tokens"],
        "source_mode": run_args["mode"],
        "steps": total_steps,
        "appended_tokens": total_appended,
        "accepted_assistant_tokens": total_accepted,
        "draft_calls": total_draft_calls,
        "tokens_per_step": total_appended / total_steps,
        "accepted_assistant_tokens_per_step": total_accepted / total_steps,
        "draft_calls_per_step": total_draft_calls / total_steps,
        "assistant_budget_histogram": dict(sorted(budgets.items())),
        "draft_calls_histogram": dict(sorted(draft_calls.items())),
        "target_verify_positions_histogram": dict(sorted(verify_positions.items())),
        "appended_tokens_histogram": dict(sorted(appended.items())),
        "validated_invariants": [
            "appended_tokens = accepted_assistant_tokens + one target token per step",
            "target_verify_positions = actual draft calls + 1",
            "run_config model IDs match the compiled pair",
        ],
    }


def main() -> None:
    args = parse_args()
    acceptance = acceptance_summary(
        args.steps_csv.expanduser(),
        args.components_csv.expanduser(),
        args.run_config.expanduser(),
        args.target_model,
        args.draft_model,
    )
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = (
        args.output_dir
        or ROOT / "voyager_out" / f"llama_assisted_sphinx_ctx{args.context_length}_{timestamp}"
    ).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=args.resume)
    provenance_workload = {
        "kind": "llama_assisted_sphinx_comparison",
        "target_model": args.target_model,
        "draft_model": args.draft_model,
        "context_length": args.context_length,
    }
    write_run_provenance(
        output_dir,
        args,
        voyager_root=args.voyager_root,
        status="running",
        workload=provenance_workload,
    )

    target_positions = sorted(
        int(value) for value in acceptance["target_verify_positions_histogram"]
    )
    all_costs: dict[str, dict[str, Any]] = {"bf16": {}, "sphinx_quantized": {}}

    for precision in ("bf16", "sphinx_quantized"):
        target_costs: dict[int, dict[str, Any]] = {}
        for positions in target_positions:
            probes = {
                layers: run_probe(
                    model=args.target_model,
                    role="target",
                    precision=precision,
                    positions=positions,
                    layers=layers,
                    context_length=args.context_length,
                    tokenizer_model=None,
                    num_attention_heads=args.target_num_attention_heads,
                    output_dir=output_dir,
                    resume=args.resume,
                    voyager_root=args.voyager_root,
                )
                for layers in (1, 2)
            }
            target_costs[positions] = affine(probes[1], probes[2], args.target_layers)
            print(
                f"[done] target {precision} N={positions}: "
                f"{target_costs[positions]['ms']:.6f} ms",
                flush=True,
            )

        draft_probes = {
            layers: run_probe(
                model=args.draft_model,
                role="draft",
                precision=precision,
                positions=1,
                layers=layers,
                context_length=args.context_length,
                tokenizer_model=args.target_model,
                num_attention_heads=args.draft_num_attention_heads,
                output_dir=output_dir,
                resume=args.resume,
                voyager_root=args.voyager_root,
            )
            for layers in (1, 2)
        }
        draft_cost = affine(draft_probes[1], draft_probes[2], args.draft_layers)
        all_costs[precision] = {
            "target_by_positions": {str(key): value for key, value in target_costs.items()},
            "draft_one_token": draft_cost,
        }

    total_steps = acceptance["steps"]
    total_tokens = acceptance["appended_tokens"]
    rows = []
    for precision in ("bf16", "sphinx_quantized"):
        target_costs = {
            int(key): value for key, value in all_costs[precision]["target_by_positions"].items()
        }
        draft_ms = all_costs[precision]["draft_one_token"]["ms"]
        baseline_ms = target_costs[1]["ms"]
        total_spec_ms = 0.0
        with args.steps_csv.expanduser().open(newline="") as handle:
            for row in csv.DictReader(handle):
                calls = int(row["draft_calls"])
                total_spec_ms += target_costs[calls + 1]["ms"] + calls * draft_ms
        avg_spec_ms = total_spec_ms / total_steps
        weighted_target_ms = sum(
            int(count) * target_costs[int(positions)]["ms"]
            for positions, count in acceptance["target_verify_positions_histogram"].items()
        ) / total_steps
        weighted_draft_ms = acceptance["draft_calls_per_step"] * draft_ms
        spec_ms_per_token = total_spec_ms / total_tokens
        rows += [
            {
                "configuration": f"normal_{precision}",
                "precision": precision,
                "method": "normal_decode",
                "step_latency_ms": baseline_ms,
                "tokens_per_step": 1.0,
                "latency_per_output_token_ms": baseline_ms,
                "tokens_per_second": 1000.0 / baseline_ms,
                "speedup_vs_matching_baseline": 1.0,
            },
            {
                "configuration": f"standard_speculative_{precision}",
                "precision": precision,
                "method": "standard_speculative_decode_k5",
                "step_latency_ms": avg_spec_ms,
                "weighted_target_verify_ms": weighted_target_ms,
                "draft_one_token_ms": draft_ms,
                "weighted_sequential_draft_work_ms": weighted_draft_ms,
                "tokens_per_step": acceptance["tokens_per_step"],
                "latency_per_output_token_ms": spec_ms_per_token,
                "tokens_per_second": 1000.0 / spec_ms_per_token,
                "speedup_vs_matching_baseline": baseline_ms / spec_ms_per_token,
                "break_even_tokens_per_step": avg_spec_ms / baseline_ms,
                "acceptance_status": (
                    "measured FP16 GPU acceptance applied to modeled BF16 latency"
                    if precision == "bf16"
                    else "projected using unquantized FP16 GPU acceptance; quantized acceptance not measured"
                ),
            },
        ]

    payload = {
        "status": "complete",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "models": {
            "target": args.target_model,
            "draft": args.draft_model,
            "target_num_attention_heads_override": args.target_num_attention_heads,
            "draft_num_attention_heads_override": args.draft_num_attention_heads,
        },
        "algorithm": {
            "mode": "greedy standard speculative decoding",
            "draft_budget": 5,
            "assistant_schedule": "constant (short final steps may use fewer than 5)",
            "target_verification_positions": "actual draft calls + 1 (validated against component trace)",
            "draft_cost_formula": "draft_calls * one-token draft decode latency",
        },
        "scope": {
            "included": "decoder layers + final RMSNorm + lm_head + warm BF16 KV-cache attention",
            "excluded": "token embedding lookup/gather, prefill, dynamic accept/reject, cache crop/compaction, controller overhead",
            "layer_extrapolation": "metric_full = metric_L1 + (full_layers - 1) * (metric_L2 - metric_L1)",
        },
        "context_length": args.context_length,
        "voyager_compiler": git_repository_metadata(args.voyager_root),
        "hardware": {
            "pe_array": [64, 64],
            "vector_unit_width": 128,
            "frequency_ghz": 1.0,
            "scratchpad_bytes": 2 * 1024**2,
            "dram_bandwidth_gbs_assumed": 64.0,
            "dram_latency_ns_assumed": 100.0,
            "num_l2_banks_assumed": 16,
            "bank_width_bytes_assumed": 128,
            "local_buffers_elements": {"input": 512, "weight": 1152, "accum": 512},
            "double_buffered_l2": True,
            "double_buffered_accum": True,
        },
        "quantization": {
            "linear_inputs_and_weights": "nf4_6 microscaling bs=64 ax=-1 scale=fp8_e5m3",
            "attention_matmuls": "int6 microscaling bs=64 scale=fp8_e5m3",
            "lm_head": "int6 activation + nf4_6 weight, bs=64, fp8_e5m3 scales",
            "attention_mask": "int1",
            "kv_cache": "bf16",
        },
        "acceptance": acceptance,
        "costs": all_costs,
        "results": rows,
        "caveats": [
            "Voyager results are compiler schedule estimates, not RTL or silicon measurements.",
            "Both precisions use identical post-embedding graph scope; embedding lookup is omitted.",
            "Full-model costs are affine extrapolations from independently compiled one- and two-layer graphs.",
            "The acceptance source was measured with FP16 models on an A10G, not BF16 or Sphinx-quantized models.",
            "Quantized throughput is projected until quantized greedy acceptance is measured.",
            "The run log's full-sequence draft_prefill and target_cache_rebuild are implementation artifacts; hardware costing replaces each logical draft call with a warm one-token draft decode and charges only one target verification.",
            "Voyager currently reports zero dram_kv_bytes for these cached-attention graphs; KV traffic is not correctly classified and modeled latency may omit or misclassify it.",
            *(
                [
                    "The attention-head override preserves projection tensor shapes and total attention arithmetic, but changes per-head attention shapes; it is a Voyager export workaround and should be removed after the native layout compiles."
                ]
                if args.target_num_attention_heads is not None
                or args.draft_num_attention_heads is not None
                else []
            ),
        ],
    }
    (output_dir / "comparison.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    write_run_provenance(
        output_dir,
        args,
        voyager_root=args.voyager_root,
        status="complete",
        workload={**provenance_workload, "comparison": str((output_dir / "comparison.json").resolve())},
    )
    print(f"[complete] {output_dir / 'comparison.json'}")


if __name__ == "__main__":
    main()
