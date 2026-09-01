#!/usr/bin/env python3
"""Compile and report one full-model BF16 Vicuna-7B decode step in Voyager.

This is the normal, non-speculative baseline:

* model: lmsys/vicuna-7b-v1.3
* graph: one batch-one decode token over an already-populated BF16 KV cache
* precision: unquantized BF16 weights, activations, and KV cache
* scope: the complete model (embedding, all 32 layers, final norm, lm_head)
* output: schedule XLSX + Perfetto trace + JSON/CSV/Markdown summaries

Voyager estimates accelerator cycles; it does not execute RTL or measure host
wall-clock inference. The default DRAM and bank parameters are explicit
modeling assumptions because the Sphinx presentation does not specify them.

First inspect the resolved configuration without compiling:

    python tools/run_voyager_vicuna_bf16_decode.py --dry-run

Then run the full estimate:

    python tools/run_voyager_vicuna_bf16_decode.py

Use ``--num-layers 1`` only for an export/compile smoke test. A result produced
that way is labeled partial and is never automatically multiplied by 32.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import importlib.metadata
import json
import platform
import subprocess
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOYAGER_ROOT = Path.home() / "Desktop" / "voyager" / "voyager-compiler"
DEFAULT_MODEL = "lmsys/vicuna-7b-v1.3"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def pe_size(value: str) -> tuple[int, int]:
    try:
        rows, cols = (int(part) for part in value.split(","))
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected ROWS,COLS, for example 64,64") from exc
    if rows <= 0 or cols <= 0:
        raise argparse.ArgumentTypeError("PE dimensions must be positive")
    return rows, cols


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    experiment = parser.add_argument_group("experiment")
    experiment.add_argument("--model-id", default=DEFAULT_MODEL)
    experiment.add_argument(
        "--context-length",
        type=positive_int,
        default=512,
        help="Tokens already present in the BF16 KV cache (default: 512).",
    )
    experiment.add_argument(
        "--batch-size",
        type=positive_int,
        default=1,
        help="Decode batch size (default: 1).",
    )
    experiment.add_argument(
        "--num-layers",
        type=positive_int,
        default=None,
        help="Smoke-test override. Omit for the actual complete model.",
    )

    hardware = parser.add_argument_group("Sphinx/Voyager hardware model")
    hardware.add_argument("--pe-array-size", type=pe_size, default=(64, 64))
    hardware.add_argument("--vector-unit-width", type=positive_int, default=128)
    hardware.add_argument("--frequency-ghz", type=float, default=1.0)
    hardware.add_argument("--scratchpad-size", type=positive_int, default=2 * 1024**2)
    hardware.add_argument("--num-banks", type=positive_int, default=16)
    hardware.add_argument(
        "--bank-width",
        type=positive_int,
        default=None,
        help="L2 bank width in bytes. Default resolves to PE columns * BF16 bytes (128 B for 64 columns).",
    )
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
    hardware.add_argument("--dram-size-gb", type=float, default=64.0)
    hardware.add_argument("--dram-bandwidth-gbs", type=float, default=64.0)
    hardware.add_argument("--dram-access-latency-ns", type=float, default=100.0)

    compiler = parser.add_argument_group("compiler and output")
    compiler.add_argument("--voyager-root", type=Path, default=DEFAULT_VOYAGER_ROOT)
    compiler.add_argument(
        "--runtime-tolerance",
        type=float,
        default=0.01,
        help="Allowed modeled-runtime tolerance when choosing a tiling (default: 0.01).",
    )
    compiler.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: voyager_out/vicuna_bf16_decode_ctx<LEN>_<timestamp>.",
    )
    compiler.add_argument(
        "--dump-graph",
        action="store_true",
        help="Also ask Voyager to render the transformed compute graph.",
    )
    compiler.add_argument(
        "--dry-run",
        action="store_true",
        help="Write/print the resolved configuration and exit before loading the model.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    for name in (
        "frequency_ghz",
        "dram_size_gb",
        "dram_bandwidth_gbs",
        "dram_access_latency_ns",
        "runtime_tolerance",
    ):
        if getattr(args, name) <= 0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")


def import_voyager_benchmark(voyager_root: Path):
    root = voyager_root.expanduser().resolve()
    benchmark_dir = root / "benchmarks"
    source_dir = root / "src"
    common_file = benchmark_dir / "common.py"
    if not common_file.is_file():
        raise FileNotFoundError(
            f"Voyager benchmark flow not found at {common_file}. "
            "Pass --voyager-root pointing at voyager-compiler."
        )

    # ``common.py`` is an importable benchmark module rather than an installed
    # package. Its compiler dependency lives under the checkout's src/ tree.
    for path in (source_dir, benchmark_dir):
        path_string = str(path)
        if path_string not in sys.path:
            sys.path.insert(0, path_string)
    return importlib.import_module("common"), root


def make_config_class(voyager_bench, accelerator_config_type):
    @dataclass
    class SphinxBF16DecodeConfig(voyager_bench.SweepConfig):
        """Voyager sweep config extended with presentation-derived Sphinx knobs."""

        vector_unit_width: int = 128
        input_buffer_size: int = 512
        weight_buffer_size: int = 1152
        accum_buffer_size: int = 512
        double_buffered_accum_buffer: bool = True
        double_buffered_l2: bool = True
        dram_size_gb: float = 64.0

        @property
        def acc_config(self):
            resolved_bank_width = (
                self.bank_width
                if self.bank_width is not None
                else self.pe[1] * self.act_bits // 8
            )
            return accelerator_config_type(
                pe_array_size=self.pe,
                vector_unit_width=self.vector_unit_width,
                frequency=self.frequency_ghz,
                input_buffer_size=self.input_buffer_size,
                weight_buffer_size=self.weight_buffer_size,
                accum_buffer_size=self.accum_buffer_size,
                double_buffered_accum_buffer=self.double_buffered_accum_buffer,
                scratchpad_size=self.scratchpad_size,
                num_banks=self.num_banks,
                bank_width=resolved_bank_width,
                double_buffered_l2=self.double_buffered_l2,
                dram_size=self.dram_size_gb,
                dram_bandwidth=self.dram_bandwidth_gbs,
                dram_access_latency=self.dram_access_latency_ns,
            )

    return SphinxBF16DecodeConfig


def git_metadata(repo: Path) -> dict[str, Any]:
    def run(*git_args: str) -> str:
        try:
            result = subprocess.run(
                ["git", *git_args],
                cwd=repo,
                check=True,
                capture_output=True,
                text=True,
            )
        except (OSError, subprocess.CalledProcessError):
            return ""
        return result.stdout.strip()

    status = run("status", "--porcelain")
    return {
        "path": run("rev-parse", "--show-toplevel") or str(repo),
        "commit": run("rev-parse", "HEAD") or "unknown",
        "short_commit": run("rev-parse", "--short=12", "HEAD") or "unknown",
        "describe": run("describe", "--always", "--tags", "--dirty") or "unknown",
        "branch": run("branch", "--show-current") or "detached",
        "origin": run("remote", "get-url", "origin") or "unknown",
        "commit_timestamp": run("show", "-s", "--format=%cI", "HEAD") or "unknown",
        "commit_subject": run("show", "-s", "--format=%s", "HEAD") or "unknown",
        "dirty": bool(status),
        "status": status.splitlines(),
    }


def package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("torch", "torchao", "transformers", "numpy", "voyager-compiler"):
        try:
            versions[package.replace("-", "_")] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package.replace("-", "_")] = "not installed"
    try:
        versions["voyager_compiler_location"] = str(
            Path(importlib.import_module("voyager_compiler").__file__).resolve()
        )
    except ImportError:
        versions["voyager_compiler_location"] = "not installed"
    return versions


def jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=jsonable) + "\n")


def find_quantization_nodes(gm) -> list[str]:
    matches = []
    for node in gm.graph.nodes:
        target = str(node.target).lower()
        if "quantize" in target or "dequantize" in target:
            matches.append(f"{node.name}: {node.target}")
    return matches


def result_payload(result, plan, model, config, quantization_nodes: list[str]) -> dict[str, Any]:
    cycles = int(result.total_latency)
    frequency_ghz = float(config.frequency)
    return {
        "cycles": cycles,
        "latency_ms": cycles / (frequency_ghz * 1e6),
        "latency_us": cycles / (frequency_ghz * 1e3),
        "frequency_ghz": frequency_ghz,
        "dram_read_bytes": int(result.dram_read_bytes),
        "dram_write_bytes": int(result.dram_write_bytes),
        "dram_total_bytes": int(result.dram_read_bytes + result.dram_write_bytes),
        "dram_weight_bytes": int(result.dram_weight_bytes),
        "dram_activation_bytes": int(result.dram_activation_bytes),
        "dram_kv_bytes": int(result.dram_kv_bytes),
        "scratchpad_peak_bytes": int(plan.scratchpad_bytes),
        "num_parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "num_layers_compiled": int(model.config.num_hidden_layers),
        "quantize_or_dequantize_node_count": len(quantization_nodes),
        "quantize_or_dequantize_nodes": quantization_nodes,
    }


def write_csv_result(path: Path, payload: dict[str, Any]) -> None:
    scalar_payload = {
        key: value
        for key, value in payload.items()
        if not isinstance(value, (list, dict))
    }
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(scalar_payload))
        writer.writeheader()
        writer.writerow(scalar_payload)


def write_summary(path: Path, experiment: dict[str, Any], result: dict[str, Any]) -> None:
    scope = "full model" if experiment["num_layers_override"] is None else "partial smoke test"
    quant_status = (
        "PASS: no quantize/dequantize nodes found"
        if result["quantize_or_dequantize_node_count"] == 0
        else f"WARNING: found {result['quantize_or_dequantize_node_count']} quantize/dequantize nodes"
    )
    lines = [
        "# Voyager Vicuna-7B BF16 decode result",
        "",
        f"- Model: `{experiment['model_id']}`",
        f"- Scope: {scope} ({result['num_layers_compiled']} decoder layers compiled)",
        "- Operation: one normal decode token, no speculative decoding",
        f"- Batch: {experiment['batch']}",
        f"- Context/KV length: {experiment['kv_len']} tokens",
        "- Precision: unquantized BF16 weights, activations, and KV cache",
        f"- Quantization check: {quant_status}",
        f"- Estimated latency: **{result['latency_ms']:.6f} ms**",
        f"- Estimated cycles: **{result['cycles']:,}** at {result['frequency_ghz']} GHz",
        f"- DRAM traffic: {result['dram_total_bytes'] / 1e9:.6f} GB total",
        f"- Weight traffic: {result['dram_weight_bytes'] / 1e9:.6f} GB",
        f"- Activation traffic: {result['dram_activation_bytes'] / 1e6:.3f} MB",
        f"- KV traffic: {result['dram_kv_bytes'] / 1e6:.3f} MB",
        f"- Peak planned scratchpad: {result['scratchpad_peak_bytes'] / 1024**2:.3f} MiB",
        "",
        "This is a Voyager schedule estimate, not measured RTL or silicon latency.",
        "DRAM timing and L2 bank geometry are modeling assumptions.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    args = parse_args()
    validate_args(args)
    voyager_bench, voyager_root = import_voyager_benchmark(args.voyager_root)

    from voyager_compiler.codegen.reporting import (
        compress_schedule,
        estimate_schedule,
        write_excel_report,
        write_perfetto,
    )
    from voyager_compiler.hardware_config import AcceleratorConfig

    Config = make_config_class(voyager_bench, AcceleratorConfig)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    output_dir = args.output_dir or (
        REPO_ROOT
        / "voyager_out"
        / f"vicuna_bf16_decode_ctx{args.context_length}_{timestamp}"
    )
    output_dir = output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    config = Config(
        model_id=args.model_id,
        mode="decode",
        prompt_len=args.context_length,  # unused in decode; retained for provenance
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
        num_layers_override=args.num_layers,
        runtime_tolerance=args.runtime_tolerance,
        dump_dir=str(output_dir) if args.dump_graph else None,
        vector_unit_width=args.vector_unit_width,
        input_buffer_size=args.input_buffer_size,
        weight_buffer_size=args.weight_buffer_size,
        accum_buffer_size=args.accum_buffer_size,
        double_buffered_accum_buffer=args.double_buffered_accum_buffer,
        double_buffered_l2=args.double_buffered_l2,
        dram_size_gb=args.dram_size_gb,
    )

    max_cache_len = -(
        -(config.kv_len + voyager_bench.DECODE_MAX_GEN) // config.group
    ) * config.group
    experiment = {
        "name": "normal_unquantized_bf16_vicuna_decode",
        "model_id": config.model_id,
        "mode": "decode",
        "tokens_in_measured_step": 1,
        "batch": config.batch,
        "kv_len": config.kv_len,
        "max_cache_len": max_cache_len,
        "generation_headroom": voyager_bench.DECODE_MAX_GEN,
        "weight_bits": config.weight_bits,
        "activation_bits": config.act_bits,
        "kv_bits": config.kv_bits,
        "num_layers_override": config.num_layers_override,
        "scope": "full_model" if config.num_layers_override is None else "partial_smoke_test",
        "speculative_decoding": False,
    }
    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
        "command": sys.argv,
        "experiment": experiment,
        "sweep_config": asdict(config),
        "accelerator_config": asdict(config.acc_config),
        "assumptions": [
            "64 GB/s DRAM bandwidth is not specified by the Sphinx presentation.",
            "100 ns DRAM latency is not specified by the Sphinx presentation.",
            "64 GB DRAM capacity is not specified by the Sphinx presentation.",
            "16 L2 banks and the resolved bank width are not specified by the Sphinx presentation.",
            "The 512/1152/512 local-buffer slot counts are provisional presentation-to-Voyager mappings.",
            "BF16 is a comparison point; Sphinx's intended high-throughput path is MXINT6/NF4.",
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
        print("Dry run complete: configuration written; model was not loaded or compiled.")
        return

    print("\nExporting and compiling the Voyager design point...", flush=True)
    started = time.perf_counter()
    try:
        gm, model, plan = voyager_bench._compile(config)
        result = estimate_schedule(gm, config.acc_config)
    except Exception as error:
        elapsed = time.perf_counter() - started
        trace = traceback.format_exc()
        failure = {
            "status": "failed",
            "stage": "export_compile_or_schedule",
            "exception_type": type(error).__name__,
            "exception": str(error),
            "host_elapsed_seconds": elapsed,
            "traceback_file": "failure_traceback.txt",
        }
        write_json(output_dir / "failure.json", failure)
        (output_dir / "failure_traceback.txt").write_text(trace)
        print(f"\nFAILED: {type(error).__name__}: {error}", file=sys.stderr)
        print(f"Failure report: {output_dir / 'failure.json'}", file=sys.stderr)
        raise
    elapsed = time.perf_counter() - started

    quantization_nodes = find_quantization_nodes(gm)
    payload = result_payload(result, plan, model, config.acc_config, quantization_nodes)
    payload["host_compile_and_estimate_seconds"] = elapsed
    payload["scope"] = experiment["scope"]
    write_json(output_dir / "result.json", payload)
    write_csv_result(output_dir / "result.csv", payload)
    write_summary(output_dir / "summary.md", experiment, payload)

    # Preserve the detailed schedule in both spreadsheet and trace formats.
    compress_schedule(result)
    write_excel_report(result, str(output_dir / "schedule.xlsx"))
    write_perfetto(result, str(output_dir / "schedule.perfetto.json"))

    print("\nResult")
    print(f"  cycles:     {payload['cycles']:,}")
    print(f"  latency:    {payload['latency_ms']:.6f} ms")
    print(f"  DRAM total: {payload['dram_total_bytes'] / 1e9:.6f} GB")
    print(f"  scope:      {payload['scope']}")
    print(f"  quant/dequant nodes: {payload['quantize_or_dequantize_node_count']}")
    print(f"  reports:    {output_dir}")


if __name__ == "__main__":
    main()
