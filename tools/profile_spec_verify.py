#!/usr/bin/env python
"""Profile cached Llama decode and speculative-verification steps on Voyager."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils._pytree import tree_flatten
from transformers import AutoConfig

from voyager_compiler import (
    DEFAULT_RUNTIME_TOLERANCE,
    ShapeProp,
    bufferize_graph,
    build_interstellar_tiler,
    fake_like,
    plan_memory,
    transform,
)
from voyager_compiler.codegen.reporting import load_calibration, report


class _ParserCaptured(Exception):
    """Carry ``test_codegen.main``'s parser out before it parses arguments."""


def _load_test_modules(voyager_root: Path):
    test_root = voyager_root / "test"
    sys.path.insert(0, str(test_root))
    import test_codegen as test_codegen  # noqa: PLC0415
    from utils.models import llama  # noqa: PLC0415

    return test_codegen, llama


def _test_codegen_parser(test_codegen):
    original = argparse.ArgumentParser.parse_args

    def capture(self, *args, **kwargs):
        raise _ParserCaptured(self)

    argparse.ArgumentParser.parse_args = capture
    try:
        test_codegen.main()
    except _ParserCaptured as captured:
        return captured.args[0]
    finally:
        argparse.ArgumentParser.parse_args = original
    raise RuntimeError("test_codegen.main returned without parsing")


def _profile_point(
    test_codegen,
    llama,
    model,
    tokenizer,
    args,
    tokens: int,
    calibration,
    full_walk: bool,
):
    args.model = "llama_decode" if tokens == 1 else "llama_verify"
    args.spec_length = tokens
    quantizer = test_codegen.get_default_quantizer(
        input_activation=args.activation,
        output_activation=args.output_activation,
        weight=args.weight,
        bias=args.bias,
        force_scale_power_of_two=args.force_scale_power_of_two,
    )
    (
        graph,
        example_args,
        example_kwargs,
        _,
        transform_args,
        compile_args,
        _,
    ) = llama.quantize_model(
        model, tokenizer, quantizer, test_codegen.VECTOR_PIPELINE, args
    )

    transform(graph, example_args, example_kwargs, **transform_args)
    config = compile_args["config"]
    flat, _ = tree_flatten((example_args, example_kwargs))
    ShapeProp(graph).propagate(*map(fake_like, flat))
    tolerance = compile_args["runtime_tolerance"]
    tiler = build_interstellar_tiler(
        config,
        runtime_tolerance=(
            DEFAULT_RUNTIME_TOLERANCE if tolerance is None else tolerance
        ),
    )
    bufferize_graph(graph, pipelined=config.double_buffered_l2, tiler=tiler)
    plan = plan_memory(graph, config)

    stage = "llama_decode" if tokens == 1 else "llama_verify"
    name = f"{stage}_K{tokens}"
    result = report(
        graph,
        config,
        output_dir=os.path.join(args.model_output_dir, name),
        basename=name,
        full_walk=full_walk,
        calibration=calibration,
    )
    return result, plan, name


def _git_revision(path: Path) -> str:
    override = os.environ.get("VOYAGER_COMMIT")
    if override:
        return override
    completed = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip() if completed.returncode == 0 else "unknown"


def main():
    own = argparse.ArgumentParser(add_help=False)
    own.add_argument("--tokens", default="1,6")
    own.add_argument("--calibration", default=None)
    own.add_argument("--full_walk", action="store_true")
    own.add_argument(
        "--voyager_root",
        type=Path,
        default=Path.home() / "Desktop/voyager/voyager-compiler",
    )
    mine, rest = own.parse_known_args()
    voyager_root = mine.voyager_root.resolve()
    test_codegen, llama = _load_test_modules(voyager_root)
    # Schedule generation depends on shapes and quantized dtypes, not prompt
    # semantics. Avoid an unrelated datasets/huggingface_hub incompatibility.
    llama._prompt_ids = lambda tokenizer, length: (
        torch.arange(length, dtype=torch.long)
        .remainder(tokenizer.vocab_size - 3)
        .add(3)
        .unsqueeze(0)
    )
    args = _test_codegen_parser(test_codegen).parse_args(["llama_decode", *rest])
    if args.qconfig is None:
        raise ValueError("pass an explicit named --qconfig")

    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    calibration = load_calibration(mine.calibration) if mine.calibration else None
    tokens = [int(value) for value in mine.tokens.split(",")]

    started = time.time()
    model, tokenizer = llama.load_model(args)
    layers = AutoConfig.from_pretrained(args.model_name_or_path).num_hidden_layers
    print(
        f"[profile] loaded {args.model_name_or_path} "
        f"({model.config.num_hidden_layers} of {layers} layers) "
        f"in {time.time() - started:.0f}s",
        flush=True,
    )

    points = []
    for count in tokens:
        started = time.time()
        result, plan, name = _profile_point(
            test_codegen,
            llama,
            model,
            tokenizer,
            args,
            count,
            calibration,
            mine.full_walk,
        )
        ghz = result.cost.frequency
        layer_records = [
            record
            for record in result.records
            if "layers_0" in record.node_name + record.kernel
        ]
        if not layer_records:
            raise RuntimeError(f"could not identify decoder-layer records for {name}")
        layer_cycles = max(r.end for r in layer_records) - min(
            r.start for r in layer_records
        )
        rest_cycles = result.total_latency - layer_cycles
        full_cycles = rest_cycles + layers * layer_cycles

        def milliseconds(cycles):
            return cycles / (ghz * 1e6)

        point = {
            "name": name,
            "tokens": count,
            "latency_ms": milliseconds(result.total_latency),
            "decoder_layer_ms": milliseconds(layer_cycles),
            "rest_ms": milliseconds(rest_cycles),
            "extrapolated_layers": layers,
            "extrapolated_full_model_ms": milliseconds(full_cycles),
            "per_token_slot_ms": milliseconds(result.total_latency) / count,
            "dram_read_mb": result.dram_read_bytes / 1e6,
            "dram_weight_mb": result.dram_weight_bytes / 1e6,
            "dram_activation_mb": result.dram_activation_bytes / 1e6,
            "dram_kv_mb": result.dram_kv_bytes / 1e6,
            "dram_write_mb": result.dram_write_bytes / 1e6,
            "busy_compute_ms": milliseconds(result.busy_compute),
            "busy_dram_ms": milliseconds(result.busy_dram),
            "scratchpad_bytes": plan.scratchpad_bytes,
        }
        points.append(point)
        print("RESULT " + json.dumps(point, sort_keys=True), flush=True)
        print(f"[profile] {name} compiled in {time.time() - started:.0f}s", flush=True)

    payload = {
        "voyager_commit": _git_revision(voyager_root),
        "model": args.model_name_or_path,
        "qconfig": args.qconfig,
        "kivi": False,
        "context_length": args.context_length,
        "hardware": {
            "frequency_ghz": args.frequency,
            "dram_bandwidth_gbs": args.dram_bandwidth,
            "dram_access_latency_ns": args.dram_access_latency,
            "scratchpad_bytes": args.scratchpad_size,
            "num_banks": args.num_banks,
            "bank_width_bytes": args.bank_width,
            "pe_array_size": args.pe_array_size,
            "double_buffered_l2": args.double_buffered_l2,
        },
        "points": points,
    }
    output = Path(args.model_output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[profile] summary: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
