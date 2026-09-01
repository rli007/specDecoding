#!/usr/bin/env python3
"""Sweep raw BF16 Medusa P=1 latency over fixed tree sizes.

For every requested tree size N, this script estimates two serial static
components under one Sphinx/Voyager hardware configuration:

1. Vicuna-7B target verification of N tree nodes. Voyager does not exploit
   tree-mask sparsity, so an N-token cached decode is a cost-equivalent dense
   proxy for the tree-attention forward.
2. All five Medusa prediction heads evaluated at one selected hidden-state
   position. This is P=1; it is still five heads.

The Medusa heads are independent of N at P=1, so they compile once and their
raw latency is added to each target point. The script deliberately does not
accept or calculate accepted tokens/step, normal-baseline latency, per-output
latency, throughput, or speedup. Combine those later in a separate analysis.

The default sweep covers the useful design points from N=1 through N=128:

    1, 4, 8, 16, 32, 64, 96, 120, 128

Use ``--tree-nodes 1:128`` to request every integer. That is 128 design points
and may take many hours even in extrapolation mode.

Full-model N=64 exceeded the available memory on the current laptop. Therefore
the default ``--target-method extrapolate`` compiles 1- and 2-layer targets at
each N and affine-extrapolates latency/traffic to all 32 layers. Use
``--target-method full`` only on a machine with enough memory. Every output row
records which method produced it; no result is silently multiplied.

Dynamic candidate construction, posterior selection, selected-state gather,
KV compaction, controller synchronization, and loop control are excluded.

Examples:

    python tools/run_voyager_medusa_p1_latency.py --dry-run

    python tools/run_voyager_medusa_p1_latency.py

    python tools/run_voyager_medusa_p1_latency.py --tree-nodes 1,32,64,120,128
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from decoders.medusa_speculative_decoder import (
    MedusaHeadStack,
    _load_state_dict_best_effort,
    _resolve_medusa_head_file,
)
from tools.run_voyager_vicuna_bf16_decode import (
    DEFAULT_MODEL,
    DEFAULT_VOYAGER_ROOT,
    git_metadata,
    import_voyager_benchmark,
    jsonable,
    make_config_class,
    package_versions,
    pe_size,
    positive_int,
    write_json,
)


DEFAULT_HEADS = "FasterDecoding/medusa-vicuna-7b-v1.3"
DEFAULT_TREE_NODES = "1,4,8,16,32,64,96,120,128"


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def parse_tree_nodes(specification: str) -> list[int]:
    """Parse comma-separated values and inclusive START:STOP[:STEP] ranges."""
    nodes: set[int] = set()
    for raw_part in specification.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if ":" not in part:
            nodes.add(int(part))
            continue
        pieces = [int(piece) for piece in part.split(":")]
        if len(pieces) == 2:
            start, stop = pieces
            step = 1
        elif len(pieces) == 3:
            start, stop, step = pieces
        else:
            raise ValueError(f"Invalid tree-node range: {part!r}")
        if step <= 0 or stop < start:
            raise ValueError(f"Tree-node range must increase with positive step: {part!r}")
        nodes.update(range(start, stop + 1, step))
    if not nodes:
        raise ValueError("At least one tree-node count is required.")
    ordered = sorted(nodes)
    if ordered[0] < 1 or ordered[-1] > 128:
        raise ValueError("Tree-node counts must stay within 1..128.")
    return ordered


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )

    experiment = parser.add_argument_group("Medusa sweep")
    experiment.add_argument("--model-id", default=DEFAULT_MODEL)
    experiment.add_argument("--heads-path", default=DEFAULT_HEADS)
    experiment.add_argument(
        "--tree-nodes",
        default=DEFAULT_TREE_NODES,
        help=(
            "Comma-separated N values or inclusive ranges. Default: "
            f"{DEFAULT_TREE_NODES}. Use 1:128 for every integer."
        ),
    )
    experiment.add_argument("--context-length", type=positive_int, default=512)
    experiment.add_argument("--batch-size", type=positive_int, default=1)
    experiment.add_argument(
        "--target-method",
        choices=("extrapolate", "full"),
        default="extrapolate",
        help=(
            "extrapolate compiles the --probe-layers points and fits to all 32 "
            "layers; full exports all layers and needs substantially more memory."
        ),
    )
    experiment.add_argument(
        "--probe-layers",
        type=positive_int,
        nargs=2,
        default=(1, 2),
        metavar=("LOW", "HIGH"),
        help="Layer counts used by extrapolation mode (default: 1 2).",
    )
    experiment.add_argument("--num-medusa-heads", type=positive_int, default=5)
    experiment.add_argument("--medusa-residual-layers", type=positive_int, default=1)
    experiment.add_argument("--hidden-size", type=positive_int, default=4096)
    experiment.add_argument("--vocab-size", type=positive_int, default=32000)
    experiment.add_argument(
        "--random-head-weights",
        action="store_true",
        help="Skip the pretrained checkpoint; tensor shapes and latency are unchanged.",
    )

    hardware = parser.add_argument_group("Sphinx/Voyager hardware model")
    hardware.add_argument("--pe-array-size", type=pe_size, default=(64, 64))
    hardware.add_argument("--vector-unit-width", type=positive_int, default=128)
    hardware.add_argument("--frequency-ghz", type=positive_float, default=1.0)
    hardware.add_argument("--scratchpad-size", type=positive_int, default=2 * 1024**2)
    hardware.add_argument("--num-banks", type=positive_int, default=16)
    hardware.add_argument("--bank-width", type=positive_int, default=None)
    hardware.add_argument("--input-buffer-size", type=positive_int, default=512)
    hardware.add_argument("--weight-buffer-size", type=positive_int, default=1152)
    hardware.add_argument("--accum-buffer-size", type=positive_int, default=512)
    hardware.add_argument(
        "--double-buffered-l2",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    hardware.add_argument(
        "--double-buffered-accum-buffer",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    hardware.add_argument("--dram-size-gb", type=positive_float, default=64.0)
    hardware.add_argument("--dram-bandwidth-gbs", type=positive_float, default=64.0)
    hardware.add_argument(
        "--dram-access-latency-ns", type=positive_float, default=100.0
    )

    output = parser.add_argument_group("compiler and output")
    output.add_argument("--voyager-root", type=Path, default=DEFAULT_VOYAGER_ROOT)
    output.add_argument("--runtime-tolerance", type=positive_float, default=0.01)
    output.add_argument("--output-dir", type=Path, default=None)
    output.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the configuration and exit before loading models.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace, nodes: list[int]) -> None:
    del nodes
    if args.batch_size != 1:
        raise ValueError("The current Medusa decoder supports batch size 1.")
    low, high = args.probe_layers
    if low >= high:
        raise ValueError("--probe-layers must satisfy LOW < HIGH.")


def make_target_builder(voyager_bench, tree_nodes: int):
    """Build a whole-model N-token cached decode as a dense tree-cost proxy."""
    from torch._export.utils import _disable_aten_to_metadata_assertions
    from transformers import GenerationConfig
    from transformers.integrations.executorch import convert_and_export_with_cache

    def build_target(config):
        model = voyager_bench._load_model(config)
        reserved_positions = max(voyager_bench.DECODE_MAX_GEN, tree_nodes)
        raw_cache_len = config.kv_len + reserved_positions
        max_cache_len = -(-raw_cache_len // config.group) * config.group
        model.generation_config = GenerationConfig(
            use_cache=True,
            cache_implementation="static",
            cache_config={
                "batch_size": config.batch,
                "max_cache_len": max_cache_len,
            },
        )
        input_ids = torch.ones((config.batch, tree_nodes), dtype=torch.long)
        cache_position = torch.arange(
            config.kv_len, config.kv_len + tree_nodes, dtype=torch.long
        )
        with _disable_aten_to_metadata_assertions():
            exported = convert_and_export_with_cache(
                model,
                example_input_ids=input_ids,
                example_cache_position=cache_position,
            )
        graph = exported.module()
        kwargs = {"input_ids": input_ids, "cache_position": cache_position}
        return graph, model, (), kwargs

    return build_target


def run_target_point(
    voyager_bench,
    config,
    tree_nodes: int,
    method: str,
    probe_layers: tuple[int, int],
):
    original_builder = voyager_bench.build_decode
    voyager_bench.build_decode = make_target_builder(voyager_bench, tree_nodes)
    try:
        if method == "full":
            return voyager_bench.run_design_point(config)
        return voyager_bench.run_design_point_fast(config, probe_layers)
    finally:
        voyager_bench.build_decode = original_builder


def load_heads(args: argparse.Namespace) -> MedusaHeadStack:
    heads = MedusaHeadStack(
        hidden_size=args.hidden_size,
        vocab_size=args.vocab_size,
        num_heads=args.num_medusa_heads,
        num_layers=args.medusa_residual_layers,
    )
    if args.random_head_weights:
        return heads.to(dtype=torch.bfloat16).eval()
    checkpoint_path = _resolve_medusa_head_file(args.heads_path)
    state_dict = torch.load(checkpoint_path, map_location="cpu")
    if not isinstance(state_dict, dict):
        raise TypeError(f"Expected a Medusa state dict, got {type(state_dict).__name__}.")
    missing, unexpected = _load_state_dict_best_effort(heads, state_dict)
    if missing or unexpected:
        print(
            f"Non-strict Medusa head load: missing={len(missing)} "
            f"unexpected={len(unexpected)}",
            flush=True,
        )
    return heads.to(dtype=torch.bfloat16).eval()


def compile_heads_p1(voyager_bench, heads: MedusaHeadStack, config):
    """Compile all prediction heads once on a [1,1,H] BF16 input."""
    hidden_size = heads.heads[0][0].linear.in_features
    example_args = (torch.randn(1, 1, hidden_size, dtype=torch.bfloat16),)
    graph = voyager_bench.export_model(heads, example_args)
    quantizer = voyager_bench.build_quantizer(config)
    graph = voyager_bench.prepare_pt2e(graph, quantizer, example_args)
    for _ in range(2):
        graph(*example_args)
    voyager_bench.convert_pt2e(graph, None)
    voyager_bench.transform(
        graph,
        example_args,
        patterns=voyager_bench.FUSION_PIPELINE,
        config=config.acc_config,
        layout_policy="systolic",
    )
    flat_args, _ = torch.utils._pytree.tree_flatten(example_args)
    voyager_bench.ShapeProp(graph).propagate(*flat_args)
    tiler = voyager_bench.build_interstellar_tiler(
        config.acc_config, runtime_tolerance=config.runtime_tolerance
    )
    voyager_bench.bufferize_graph(
        graph,
        pipelined=True,
        tiler=tiler,
        single_buffer_tail=config.single_buffer_tail,
    )
    plan = voyager_bench.plan_memory(graph, config.acc_config)
    return graph, plan


def metrics_dict(metrics, frequency_ghz: float) -> dict[str, Any]:
    cycles = int(metrics.total_latency)
    return {
        "cycles": cycles,
        "latency_ms": cycles / (frequency_ghz * 1e6),
        "dram_read_bytes": int(metrics.dram_read_bytes),
        "dram_write_bytes": int(metrics.dram_write_bytes),
        "dram_total_bytes": int(metrics.dram_read_bytes + metrics.dram_write_bytes),
        "dram_weight_bytes": int(metrics.dram_weight_bytes),
        "dram_activation_bytes": int(metrics.dram_activation_bytes),
        "dram_kv_bytes": int(metrics.dram_kv_bytes),
        "scratchpad_peak_bytes": int(metrics.scratchpad_bytes),
        "num_layers": int(metrics.num_layers),
        "num_parameters": int(metrics.num_params),
    }


def head_metrics_dict(schedule, plan, heads, frequency_ghz: float) -> dict[str, Any]:
    cycles = int(schedule.total_latency)
    return {
        "cycles": cycles,
        "latency_ms": cycles / (frequency_ghz * 1e6),
        "dram_read_bytes": int(schedule.dram_read_bytes),
        "dram_write_bytes": int(schedule.dram_write_bytes),
        "dram_total_bytes": int(schedule.dram_read_bytes + schedule.dram_write_bytes),
        "dram_weight_bytes": int(schedule.dram_weight_bytes),
        "dram_activation_bytes": int(schedule.dram_activation_bytes),
        "dram_kv_bytes": int(schedule.dram_kv_bytes),
        "scratchpad_peak_bytes": int(plan.scratchpad_bytes),
        "num_parameters": int(sum(parameter.numel() for parameter in heads.parameters())),
    }


CSV_FIELDS = [
    "status",
    "tree_nodes",
    "target_method",
    "probe_layers",
    "target_cycles",
    "target_ms",
    "heads_p",
    "heads_cycles",
    "heads_ms",
    "static_total_cycles",
    "static_total_ms",
    "target_dram_total_bytes",
    "target_dram_weight_bytes",
    "target_dram_activation_bytes",
    "target_dram_kv_bytes",
    "heads_dram_total_bytes",
    "heads_dram_weight_bytes",
    "heads_dram_activation_bytes",
    "target_scratchpad_peak_bytes",
    "heads_scratchpad_peak_bytes",
    "error",
]


def csv_row(
    tree_nodes: int,
    method: str,
    probe_layers: tuple[int, int],
    target: dict[str, Any] | None,
    heads: dict[str, Any],
    error: str = "",
) -> dict[str, Any]:
    if target is None:
        return {
            "status": "failed",
            "tree_nodes": tree_nodes,
            "target_method": method,
            "probe_layers": f"{probe_layers[0]},{probe_layers[1]}" if method == "extrapolate" else "",
            "heads_p": 1,
            "heads_cycles": heads["cycles"],
            "heads_ms": heads["latency_ms"],
            "error": error,
        }
    total_cycles = target["cycles"] + heads["cycles"]
    total_ms = target["latency_ms"] + heads["latency_ms"]
    return {
        "status": "complete",
        "tree_nodes": tree_nodes,
        "target_method": method,
        "probe_layers": f"{probe_layers[0]},{probe_layers[1]}" if method == "extrapolate" else "",
        "target_cycles": target["cycles"],
        "target_ms": target["latency_ms"],
        "heads_p": 1,
        "heads_cycles": heads["cycles"],
        "heads_ms": heads["latency_ms"],
        "static_total_cycles": total_cycles,
        "static_total_ms": total_ms,
        "target_dram_total_bytes": target["dram_total_bytes"],
        "target_dram_weight_bytes": target["dram_weight_bytes"],
        "target_dram_activation_bytes": target["dram_activation_bytes"],
        "target_dram_kv_bytes": target["dram_kv_bytes"],
        "heads_dram_total_bytes": heads["dram_total_bytes"],
        "heads_dram_weight_bytes": heads["dram_weight_bytes"],
        "heads_dram_activation_bytes": heads["dram_activation_bytes"],
        "target_scratchpad_peak_bytes": target["scratchpad_peak_bytes"],
        "heads_scratchpad_peak_bytes": heads["scratchpad_peak_bytes"],
        "error": error,
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def write_summary(
    path: Path,
    experiment: dict[str, Any],
    heads: dict[str, Any],
    rows: list[dict[str, Any]],
) -> None:
    completed = [row for row in rows if row["status"] == "complete"]
    lines = [
        "# Voyager BF16 Medusa P=1 raw latency sweep",
        "",
        f"- Model: `{experiment['model_id']}`",
        f"- Context: {experiment['context_length']} valid tokens",
        f"- Tree sizes requested: {experiment['tree_nodes']}",
        f"- Target method: {experiment['target_method']}",
        f"- Probe layers: {experiment['probe_layers']}",
        "- Precision: unquantized BF16 target, heads, and KV cache",
        f"- P=1 head latency compiled once: {heads['latency_ms']:.6f} ms",
        f"- Completed target points: {len(completed)}/{len(experiment['tree_nodes'])}",
        "",
        "| N | target ms | P=1 heads ms | static total ms |",
        "|---:|---:|---:|---:|",
    ]
    for row in completed:
        lines.append(
            f"| {row['tree_nodes']} | {row['target_ms']:.6f} | "
            f"{row['heads_ms']:.6f} | {row['static_total_ms']:.6f} |"
        )
    failures = [row for row in rows if row["status"] == "failed"]
    if failures:
        lines += ["", "## Failed points", ""]
        for row in failures:
            lines.append(f"- N={row['tree_nodes']}: {row['error']}")
    lines += [
        "",
        "No acceptance, normal-baseline, per-output-token, throughput, or speedup",
        "calculation is included. Dynamic controller work is also excluded.",
        "",
        "The target graph uses a dense causal-mask proxy with the same operation",
        "shapes Voyager assigns to a dense tree mask. This is a latency model, not",
        "a functional end-to-end Medusa export.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    nodes = parse_tree_nodes(args.tree_nodes)
    validate_args(args, nodes)
    probe_layers = tuple(args.probe_layers)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)

    voyager_bench, voyager_root = import_voyager_benchmark(args.voyager_root)
    import voyager_compiler.codegen.reporting as reporting
    from voyager_compiler.hardware_config import AcceleratorConfig

    Config = make_config_class(voyager_bench, AcceleratorConfig)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = args.output_dir or (
        REPO_ROOT
        / "voyager_out"
        / f"medusa_p1_bf16_sweep_ctx{args.context_length}_{timestamp}"
    )
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "latency_sweep.csv"

    config = Config(
        model_id=args.model_id,
        mode="decode",
        prompt_len=args.context_length,
        kv_len=args.context_length,
        batch=args.batch_size,
        weight_bits=16,
        act_bits=16,
        kv_bits=16,
        pe=args.pe_array_size,
        scratchpad_size=args.scratchpad_size,
        num_banks=args.num_banks,
        bank_width=args.bank_width,
        frequency_ghz=args.frequency_ghz,
        dram_bandwidth_gbs=args.dram_bandwidth_gbs,
        dram_access_latency_ns=args.dram_access_latency_ns,
        attn_implementation="eager",
        num_layers_override=None,
        runtime_tolerance=args.runtime_tolerance,
        dump_dir=None,
        vector_unit_width=args.vector_unit_width,
        input_buffer_size=args.input_buffer_size,
        weight_buffer_size=args.weight_buffer_size,
        accum_buffer_size=args.accum_buffer_size,
        double_buffered_accum_buffer=args.double_buffered_accum_buffer,
        double_buffered_l2=args.double_buffered_l2,
        dram_size_gb=args.dram_size_gb,
    )
    experiment = {
        "name": "medusa_p1_bf16_raw_latency_sweep",
        "model_id": args.model_id,
        "heads_path": args.heads_path,
        "context_length": args.context_length,
        "tree_nodes": nodes,
        "head_positions_p": 1,
        "num_medusa_heads": args.num_medusa_heads,
        "medusa_residual_layers": args.medusa_residual_layers,
        "target_method": args.target_method,
        "probe_layers": list(probe_layers) if args.target_method == "extrapolate" else None,
        "target_mask": "dense_causal_cost_proxy_for_dense_tree_mask",
        "precision": "BF16_unquantized",
    }
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "command": sys.argv,
        "experiment": experiment,
        "sweep_config": asdict(config),
        "accelerator_config": asdict(config.acc_config),
        "dynamic_work_excluded": [
            "candidate and top-k construction",
            "posterior evaluation and accepted-length selection",
            "selected hidden-state gather",
            "KV-cache compaction",
            "controller synchronization and loop control",
        ],
        "derived_metrics_deliberately_excluded": [
            "accepted tokens per step",
            "normal baseline comparison",
            "latency per output token",
            "tokens per second",
            "speedup",
        ],
        "assumptions": [
            "64 GB/s DRAM bandwidth is not specified by the Sphinx presentation.",
            "100 ns DRAM latency is not specified by the Sphinx presentation.",
            "64 GB DRAM capacity is not specified by the Sphinx presentation.",
            "16 L2 banks and bank width are not specified by the Sphinx presentation.",
            "512/1152/512 local-buffer slots are provisional Voyager mappings.",
            "BF16 is a comparison point; Sphinx's native throughput path is MXINT6/NF4.",
        ],
        "versions": package_versions(),
        "repositories": {
            "specDecoding": git_metadata(REPO_ROOT),
            "voyager_compiler": git_metadata(voyager_root),
            "voyager_parent": git_metadata(voyager_root.parent),
        },
    }
    write_json(output_dir / "run_config.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True, default=jsonable))
    print(f"\nOutput directory: {output_dir}")
    if args.dry_run:
        print("Dry run complete: no model was loaded or compiled.")
        return

    started = time.perf_counter()
    try:
        print("\nCompiling all five Medusa heads once at P=1...", flush=True)
        heads_module = load_heads(args)
        heads_graph, heads_plan = compile_heads_p1(voyager_bench, heads_module, config)
        heads_schedule = reporting.estimate_schedule(heads_graph, config.acc_config)
        heads_result = head_metrics_dict(
            heads_schedule, heads_plan, heads_module, config.frequency_ghz
        )
        reporting.compress_schedule(heads_schedule)
        reporting.write_excel_report(
            heads_schedule, str(output_dir / "heads_p1.xlsx")
        )
        reporting.write_perfetto(
            heads_schedule, str(output_dir / "heads_p1.perfetto.json")
        )
        write_json(output_dir / "heads_p1.json", heads_result)
        del heads_graph, heads_plan, heads_schedule, heads_module
        gc.collect()
    except Exception as error:
        failure = {
            "status": "failed",
            "stage": "heads_p1",
            "exception_type": type(error).__name__,
            "exception": str(error),
            "traceback_file": "failure_traceback.txt",
        }
        write_json(output_dir / "failure.json", failure)
        (output_dir / "failure_traceback.txt").write_text(traceback.format_exc())
        raise

    rows: list[dict[str, Any]] = []
    for index, tree_nodes in enumerate(nodes, start=1):
        print(
            f"\n[{index}/{len(nodes)}] Target verification N={tree_nodes} "
            f"({args.target_method})...",
            flush=True,
        )
        try:
            target_metrics = run_target_point(
                voyager_bench,
                config,
                tree_nodes,
                args.target_method,
                probe_layers,
            )
            target_result = metrics_dict(target_metrics, config.frequency_ghz)
            row = csv_row(
                tree_nodes,
                args.target_method,
                probe_layers,
                target_result,
                heads_result,
            )
            print(
                f"N={tree_nodes}: target={row['target_ms']:.6f} ms, "
                f"heads_P1={row['heads_ms']:.6f} ms, "
                f"static_total={row['static_total_ms']:.6f} ms",
                flush=True,
            )
            del target_metrics
        except Exception as error:
            traceback.print_exc()
            row = csv_row(
                tree_nodes,
                args.target_method,
                probe_layers,
                None,
                heads_result,
                error=f"{type(error).__name__}: {error}",
            )
            print(f"N={tree_nodes} failed: {row['error']}", file=sys.stderr)
        rows.append(row)
        write_csv(csv_path, rows)
        if index < len(nodes):
            run_status = "in_progress"
        elif any(candidate["status"] == "failed" for candidate in rows):
            run_status = "complete_with_failures"
        else:
            run_status = "complete"
        result = {
            "status": run_status,
            "target_method": args.target_method,
            "probe_layers": list(probe_layers) if args.target_method == "extrapolate" else None,
            "heads_p1": heads_result,
            "points": rows,
            "host_elapsed_seconds": time.perf_counter() - started,
        }
        write_json(output_dir / "result.json", result)
        write_summary(output_dir / "summary.md", experiment, heads_result, rows)
        gc.collect()

    print(f"\nCompleted {sum(row['status'] == 'complete' for row in rows)}/{len(rows)} points.")
    print(f"Raw sweep: {csv_path}")
    print("Acceptance and baseline comparisons are intentionally not calculated.")


if __name__ == "__main__":
    main()
