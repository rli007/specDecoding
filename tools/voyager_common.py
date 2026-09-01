#!/usr/bin/env python
"""Shared plumbing for the Voyager export scripts (milestones 1 and 3).

Everything here either mirrors or is copied from voyager-compiler's
`test/test_codegen.py` (main branch) so that our sweep scripts behave exactly
like the reference flow the mentor pointed at. Copied blocks are marked with
their upstream source; if a Voyager update breaks one of these, diff against
the current `test/test_codegen.py` first.

Requires `pip install -e <voyager clone>`. The checkout is intentionally
editable; call :func:`voyager_revision` in entry points so every run says which
moving upstream revision produced it.
"""

from __future__ import annotations

import csv
import atexit
import importlib.metadata
import json
import os
import platform
import shlex
import socket
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from voyager_compiler import OpMatcher
from voyager_compiler.codegen.node_info import is_fully_connected
from voyager_compiler.hardware_config import AcceleratorConfig

SPEC_DECODING_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VOYAGER_ROOT = Path.home() / "Desktop" / "voyager" / "voyager-compiler"
_REGISTERED_MANIFESTS: set[Path] = set()

SPHINX_PE_ARRAY = (64, 64)  # 64x64 systolic Matrix Unit
SPHINX_FREQUENCY_GHZ = 1.0
# Working assumption (2026-08-05), not a measured number. N* scales as
# 1/bandwidth, so this is the single knob most likely to move the conclusion —
# confirm the real target with the mentor before quoting any N*
# (NOTES_FOR_MENTOR.md Q1). Runs before 2026-08-05 used 68.0.
SPHINX_DRAM_BANDWIDTH_GBS = 64.0
# Slide 7: 2 MiB general scratchpad. Slide 42's 2.5 MiB is total on-chip SRAM,
# not Voyager's ``scratchpad_size`` field.
SPHINX_SCRATCHPAD_SIZE_BYTES = 2 * 1024 * 1024
SPHINX_VECTOR_UNIT_WIDTH = 128
SPHINX_INPUT_BUFFER_SIZE = 512
SPHINX_WEIGHT_BUFFER_SIZE = 1152
SPHINX_ACCUM_BUFFER_SIZE = 512


def voyager_revision(voyager_root: str | Path) -> str:
    """Return the compiler checkout revision for run provenance."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(Path(voyager_root).expanduser()), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return completed.stdout.strip() or "unknown"


def _git_output(repo: str | Path, *args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", "-C", str(Path(repo).expanduser()), *args],
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return completed.stdout.strip()


def git_repository_metadata(repo: str | Path) -> dict[str, Any]:
    """Capture an exact, audit-friendly Git identity for a run."""
    requested_path = Path(repo).expanduser().resolve()
    root = _git_output(requested_path, "rev-parse", "--show-toplevel")
    if not root:
        return {"path": str(requested_path), "available": False}

    status = _git_output(root, "status", "--porcelain")
    return {
        "available": True,
        "path": root,
        "commit": _git_output(root, "rev-parse", "HEAD") or "unknown",
        "short_commit": _git_output(root, "rev-parse", "--short=12", "HEAD")
        or "unknown",
        "describe": _git_output(root, "describe", "--always", "--tags", "--dirty")
        or "unknown",
        "branch": _git_output(root, "branch", "--show-current") or "detached",
        "origin": _git_output(root, "remote", "get-url", "origin") or "unknown",
        "commit_timestamp": _git_output(root, "show", "-s", "--format=%cI", "HEAD")
        or "unknown",
        "commit_subject": _git_output(root, "show", "-s", "--format=%s", "HEAD")
        or "unknown",
        "dirty": bool(status),
        "status": status.splitlines(),
    }


def _package_version(distribution: str) -> str:
    try:
        return importlib.metadata.version(distribution)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def package_versions() -> dict[str, str]:
    """Versions that materially affect export, quantization, and scheduling."""
    versions = {
        "python": platform.python_version(),
        "torch": _package_version("torch"),
        "torchao": _package_version("torchao"),
        "transformers": _package_version("transformers"),
        "numpy": _package_version("numpy"),
        "voyager_compiler": _package_version("voyager-compiler"),
    }
    module = sys.modules.get("voyager_compiler")
    versions["voyager_compiler_location"] = str(
        Path(module.__file__).resolve()
        if module is not None and getattr(module, "__file__", None)
        else "unknown"
    )
    return versions


@lru_cache(maxsize=1)
def active_voyager_repository_metadata() -> dict[str, Any]:
    """Identify the checkout that Python actually imported, not just a CLI path."""
    module = sys.modules.get("voyager_compiler")
    module_file = getattr(module, "__file__", None) if module is not None else None
    if module_file is None:
        return {"available": False, "path": "unknown"}
    metadata = git_repository_metadata(Path(module_file).resolve().parent)
    metadata["module_file"] = str(Path(module_file).resolve())
    return metadata


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


def _mark_unfinished_manifest(path: Path) -> None:
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return
    if payload.get("status") != "running":
        return
    now = datetime.now(timezone.utc).isoformat()
    payload["status"] = "failed_or_interrupted"
    payload["updated_at_utc"] = now
    payload["finished_at_utc"] = now
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def write_run_provenance(
    output_dir: str | Path,
    args: Any,
    *,
    voyager_root: str | Path,
    status: str,
    workload: dict[str, Any] | None = None,
    filename: str = "run_config.json",
) -> Path:
    """Write a self-contained manifest before and after every Voyager run.

    The whitelist intentionally excludes secrets such as Hugging Face tokens.
    Rewriting an existing manifest preserves the original start time.
    """
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    path = output_path / filename
    now = datetime.now(timezone.utc).isoformat()
    previous: dict[str, Any] = {}
    if path.is_file():
        try:
            previous = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            previous = {}

    voyager_path = Path(voyager_root).expanduser().resolve()
    repositories = {
        "spec_decoding": git_repository_metadata(SPEC_DECODING_ROOT),
        "voyager_compiler": git_repository_metadata(voyager_path),
        "voyager_compiler_imported": active_voyager_repository_metadata(),
    }
    parent = voyager_path.parent
    parent_metadata = git_repository_metadata(parent)
    if parent_metadata.get("available") and parent_metadata.get("path") != repositories["voyager_compiler"].get("path"):
        repositories["voyager_parent"] = parent_metadata

    payload = {
        "schema_version": 1,
        "status": status,
        "started_at_utc": previous.get("started_at_utc", now),
        "updated_at_utc": now,
        "finished_at_utc": now if status in {"complete", "failed"} else None,
        "command": {
            "argv": list(sys.argv),
            "shell": shlex.join(sys.argv),
            "cwd": str(Path.cwd()),
        },
        "arguments": _json_safe(vars(args) if hasattr(args, "__dict__") else args),
        "workload": _json_safe(workload or {}),
        "versions": package_versions(),
        "repositories": repositories,
        "system": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "python_executable": sys.executable,
        },
        "environment": {
            name: os.environ[name]
            for name in (
                "CUDA_VISIBLE_DEVICES",
                "HF_HUB_OFFLINE",
                "TRANSFORMERS_OFFLINE",
                "PYTORCH_ENABLE_MPS_FALLBACK",
            )
            if name in os.environ
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    if path not in _REGISTERED_MANIFESTS:
        atexit.register(_mark_unfinished_manifest, path)
        _REGISTERED_MANIFESTS.add(path)
    compiler = repositories["voyager_compiler"]
    print(
        "voyager compiler: "
        f"{compiler.get('short_commit', 'unknown')} "
        f"({compiler.get('branch', 'unknown')}, dirty={compiler.get('dirty', 'unknown')})"
    )
    print(f"run provenance: {path}")
    return path


def add_sphinx_defaults(parser) -> None:
    """Override Voyager's generic CLI defaults with the Sphinx configuration.

    Call AFTER add_quantization_args/add_compile_args so the flags exist.
    Everything stays overridable from the command line.
    """
    parser.set_defaults(
        pe_array_size=SPHINX_PE_ARRAY,
        frequency=SPHINX_FREQUENCY_GHZ,
        dram_bandwidth=SPHINX_DRAM_BANDWIDTH_GBS,
        scratchpad_size=SPHINX_SCRATCHPAD_SIZE_BYTES,
        num_banks=16,
        bank_width=128,
        double_buffered_l2=True,  # slide 13 ping-pong
        input_buffer_size=SPHINX_INPUT_BUFFER_SIZE,
        weight_buffer_size=SPHINX_WEIGHT_BUFFER_SIZE,
        accum_buffer_size=SPHINX_ACCUM_BUFFER_SIZE,
        double_buffered_accum_buffer=True,
        dram_size=64.0,
        dram_access_latency=100.0,
        vector_unit_width=SPHINX_VECTOR_UNIT_WIDTH,
        layout_policy="systolic",
        bf16=True,
    )


# ---------------------------------------------------------------------------
# Fusion pipeline — copied verbatim from voyager-compiler test/test_codegen.py
# (main). Describes which op chains may fuse into one pass through the Vector
# Unit's pipeline stages (slide 12).
# ---------------------------------------------------------------------------

def _is_bf16_fc(node):
    # BF16 FC are ran on vector unit and thus cannot be fused
    if hasattr(node, "value") and is_fully_connected(node):
        input_node = node.args[0]
        return input_node.meta.get("dtype") is None
    return False


def _is_spmm(node):
    return node.kwargs.get("A_data") is not None


def _can_fuse(node):
    return not _is_spmm(node) and not _is_bf16_fc(node)


def _is_constant_div(node):
    if node.target != torch.ops.aten.div.Tensor:
        return True

    divisor = node.args[1]
    if isinstance(divisor, torch.fx.Node):
        return divisor.value.numel() == 1

    return True


MXU_OPS = ["conv2d", "linear", "matmul", "conv2d_mx", "linear_mx", "matmul_mx"]
QUANT_OPS = ["quantize", "quantize_mx", "quantize_mx_outlier"]


def build_vector_pipeline():
    return [
        [
            OpMatcher(*MXU_OPS, predicate=_can_fuse),
            OpMatcher("dequantize"),
            OpMatcher("add", "sub", "mul", "div", predicate=_is_constant_div),
            OpMatcher("exp", "abs", "relu"),
            OpMatcher("add", "mul", "div", predicate=_is_constant_div),
            OpMatcher(*QUANT_OPS, "mul", "div"),
        ],
        [
            OpMatcher(*MXU_OPS, predicate=_can_fuse),
            OpMatcher("dequantize"),
            OpMatcher("gelu", "sigmoid", "silu", "tanh", "hardtanh"),
            OpMatcher(*QUANT_OPS, "mul", "div"),
        ],
        # Fused SpMM operation will use the first stage in the pipeline
        [
            OpMatcher(*MXU_OPS, predicate=_is_spmm),
            OpMatcher("dequantize"),
            OpMatcher("exp", "abs", "relu"),
            OpMatcher("add", "mul", "div"),
            OpMatcher(*QUANT_OPS),
        ],
        [
            OpMatcher("layer_norm", "softmax"),
            OpMatcher(*QUANT_OPS),
        ],
    ]


# ---------------------------------------------------------------------------
# Sphinx mixed-precision scheme — copied from test_codegen.py get_llama_qconfig
# (main). Per-op [input_spec, weight_spec] pairs; see CLAUDE.md §7 for the
# string decoding (nf4_6 = NF4 codebook in INT6, microscaling block 64,
# fp8_e5m3 scales).
# ---------------------------------------------------------------------------

def get_llama_qconfig(bs=64, outlier_pct=None):
    if outlier_pct is None:
        return {
            torch.nn.Linear: [
                f"nf4_6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3",
                f"nf4_6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3",
            ],
            torch.ops.aten.matmul.default: [
                f"int6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3",
                f"int6,qs=microscaling,bs={bs},ax=-2,scale=fp8_e5m3",
            ],
            (r"lm_head", torch.ops.aten.linear.default, 0): [
                f"int6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3",
                f"nf4_6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3",
            ],
        }
    else:
        return {
            torch.nn.Linear: [
                f"nf4_6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3,opct={outlier_pct}",
                f"nf4_6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3",
            ],
            torch.ops.aten.matmul.default: [
                f"int6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3",
                f"nf4_6,qs=microscaling,bs={bs},ax=-2,scale=fp8_e5m3,othr=6.0",
            ],
        }


def sphinx_transform_args(args, patterns) -> dict:
    """Build transform() kwargs the way upstream now does.

    Mirrors voyager-compiler test/utils/models/utils.py get_transform_args
    (post-restructure API): all hardware parameters travel in one
    AcceleratorConfig; layout choices are strings from add_compile_args.
    """
    return {
        "patterns": patterns,
        "config": AcceleratorConfig.from_args(args),
        "layout_policy": args.layout_policy,
        "gemv_weight_layout": args.gemv_weight_layout,
        "fuse_reshape": not args.disable_reshape_fusion,
    }


def load_set_qconfig(voyager_root: str | Path):
    """Import set_qconfig from the voyager clone's examples/, like upstream does.

    test_codegen.py appends examples/language_modeling to sys.path and imports
    from there; we do the same against the clone location instead of copying
    the function.
    """
    path = Path(voyager_root).expanduser() / "examples" / "language_modeling"
    if not path.is_dir():
        raise FileNotFoundError(
            f"Voyager clone not found at {path.parent.parent}. "
            "Pass --voyager_root pointing at your voyager-compiler checkout."
        )
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    from quantization_configs import set_qconfig

    return set_qconfig


# ---------------------------------------------------------------------------
# Report handling
# ---------------------------------------------------------------------------

def stamp_unplaced_constants_as_dram(gm) -> int:
    """Give folded constants a DRAM placement so reporting accepts them.

    `report()` requires every tensor input to root in a memory space, but
    constants created by convert_pt2e's constant folding (e.g. the KV-cache
    write index that `index_copy_` uses) are never seen by plan_memory and so
    carry no `space` meta. Constants live in DRAM in this flow, so stamping
    them DRAM is semantically right and only adds a few bytes of charged
    traffic. Apparent gap in voyager's (new) reporting on the llm_decode
    path — worth reporting upstream. Returns the number of nodes stamped.
    """
    count = 0
    for node in gm.graph.nodes:
        if node.op == "get_attr" and node.meta.get("space") is None:
            node.meta["space"] = "DRAM"
            count += 1
    return count

def schedule_row(label: str, size: int, result, config: AcceleratorConfig) -> dict:
    """Flatten a voyager ScheduleResult into one CSV/table row."""
    cycles = int(result.total_latency)
    voyager = active_voyager_repository_metadata()
    return {
        "label": label,
        "size": size,
        "voyager_commit": voyager.get("commit", "unknown"),
        "voyager_dirty": voyager.get("dirty", "unknown"),
        "cycles": cycles,
        "ms": cycles / (config.frequency * 1e6),
        "dram_read_bytes": int(result.dram_read_bytes),
        "dram_write_bytes": int(result.dram_write_bytes),
        "dram_weight_bytes": int(result.dram_weight_bytes),
        "dram_activation_bytes": int(result.dram_activation_bytes),
        "dram_kv_bytes": int(result.dram_kv_bytes),
    }


def write_csv(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {path}")


def print_rows(rows: list[dict]) -> None:
    if not rows:
        return
    baseline = rows[0]["cycles"]
    header = f"{'size':>5} {'cycles':>14} {'ms':>9} {'vs size[0]':>10} {'weightMB':>9} {'kvMB':>7} {'actMB':>7}"
    print(header)
    print("-" * len(header))
    for row in rows:
        print(
            f"{row['size']:>5} {row['cycles']:>14,} {row['ms']:>9.3f} "
            f"{row['cycles'] / baseline:>10.3f} "
            f"{row['dram_weight_bytes'] / 1e6:>9.1f} "
            f"{row['dram_kv_bytes'] / 1e6:>7.1f} "
            f"{row['dram_activation_bytes'] / 1e6:>7.1f}"
        )
