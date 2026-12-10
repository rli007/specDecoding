"""Shared helpers for the calibrated-compiler Figure 1 / Figure 2 campaign.

Everything here is deliberately small and explicit so the run can be audited:

* ``load_compiler(root)`` puts ONE compiler checkout first on ``sys.path`` and
  refuses to continue if another ``voyager_compiler`` was imported first.
* ``add_hardware_args`` / ``hardware_argv`` hold the Sphinx basis in one
  place; every profiler passes the same flags to ``test_codegen``'s parser.
* ``capture_schedule`` turns a ``ScheduleResult`` into ``operations.json``
  the way the September 29 campaign did, plus an op-dispatch summary that
  records which unit (array / matrix-vector / vector) each GEMM was priced on.

Precision names map to the UPSTREAM (post-rename) qconfig names.  The
September 29 campaign used the pre-rename names on snapshot 67a0e907:
``mxnf4_attn_head_int6`` -> ``mxlut4_int6_e5m3_attn_head_int6`` (target) and
``mxnf4_int6`` -> ``mxlut4_int6_e5m3_a_int6`` (EAGLE drafter).  The specs are
the same (lut4-to-int6 weights, int6 activations, fp8 e5m3 block scales).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

# precision -> (qconfig for target / draft LLM, qconfig for the EAGLE-3 drafter)
PRECISIONS = {
    "bf16": ("bf16", "bf16"),
    "nf4": ("mxlut4_int6_e5m3_attn_head_int6", "mxlut4_int6_e5m3_a_int6"),
    # Optional lines for the SpecMQuant comparison.  Any of these may fail
    # in the tiler; campaign.py records the failure and moves on.
    "int8": ("mxint8_pot", "mxint8_pot"),          # SpecMQuant W8A8 analog
    "w4a16": ("mxlut4_int6_e5m3_w_only", "mxlut4_int6_e5m3_w_only"),  # NF4 weights, BF16 activations
    "nvfp4": ("nvfp4", "nvfp4"),                   # E2M1 block-16, fp8 e4m3 scales
}


# Configs this repo adds to the compiler's table (2026-12-09, research/family_sweep_20261209).
# nvfp4_linear: NVFP4 on every linear layer, attention operands at plain int6 as in the nf4 line.  The compiler's
# own "nvfp4" also puts the attention operands, i.e. the whole KV cache, through NVFP4 on every pass.
EXTRA_QCONFIGS = ("nvfp4_linear_attn_int6",)
PRECISIONS["nvfp4_linear"] = ("nvfp4_linear_attn_int6", "nvfp4_linear_attn_int6")


def register_extra_qconfig(root: Path, name: str) -> None:
    load_compiler(root)
    import quantization_configs as q  # noqa: PLC0415  (examples/language_modeling of the loaded checkout)
    import torch  # noqa: PLC0415
    if name == "nvfp4_linear_attn_int6":
        q.QUANTIZATION_CONFIGS[name] = {
            torch.nn.Linear: [q.NVFP4_SPEC, q.NVFP4_SPEC],
            torch.ops.aten.matmul.default: [q.MXINT6_E5M3_SPEC, q.MXINT6_E5M3_RHS_SPEC],
        }
    else:
        raise ValueError(name)


# --------------------------------------------------------------------------
# Compiler loading
# --------------------------------------------------------------------------
def compiler_identity(root: Path) -> dict:
    """Commit, dirtiness and a content hash of the checkout actually used."""
    root = Path(root).resolve()

    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    try:
        commit = git("rev-parse", "HEAD")
        dirty = git("status", "--porcelain", "--untracked-files=no")
        diff = git("diff", "HEAD")
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        return {"path": str(root), "commit": None, "error": repr(exc)}
    return {
        "path": str(root),
        "commit": commit,
        "dirty": bool(dirty),
        "dirty_files": dirty.splitlines(),
        "diff_sha256": hashlib.sha256(diff.encode()).hexdigest() if diff else None,
    }


def load_compiler(root: Path):
    """Import ``voyager_compiler`` + the compiler's ``test_codegen`` and llama
    helpers from ``root`` and nothing else.  Returns ``(test_codegen, llama)``.
    """
    root = Path(root).resolve()
    for sub in ("test", "examples/language_modeling", "src"):
        p = str(root / sub)
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    if "voyager_compiler" in sys.modules:
        loaded = Path(sys.modules["voyager_compiler"].__file__).resolve()
        if root not in loaded.parents:
            raise RuntimeError(f"voyager_compiler already imported from {loaded}, not {root}")
    import voyager_compiler  # noqa: PLC0415

    loaded = Path(voyager_compiler.__file__).resolve()
    if root not in loaded.parents:
        raise RuntimeError(f"voyager_compiler resolved to {loaded}; expected it under {root}")
    import test_codegen  # noqa: PLC0415
    from utils.models import llama  # noqa: PLC0415

    return test_codegen, llama


class _ParserCaptured(Exception):
    pass


def parse_compiler_args(test_codegen, argv: list[str]):
    """Run ``test_codegen.main()`` just far enough to build its parser, then
    parse ``argv`` with it (same trick as tools/profile_spec_verify.py)."""
    original = argparse.ArgumentParser.parse_args

    def capture(self, *a, **k):
        raise _ParserCaptured(self)

    argparse.ArgumentParser.parse_args = capture
    parser = None
    try:
        test_codegen.main()
    except _ParserCaptured as captured:
        parser = captured.args[0]
    finally:
        argparse.ArgumentParser.parse_args = original
    if parser is None:
        raise RuntimeError("test_codegen.main returned without parsing")
    return parser.parse_args(argv)


# --------------------------------------------------------------------------
# Hardware basis (Sphinx, September-29-compatible defaults)
# --------------------------------------------------------------------------
def add_hardware_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("hardware basis")
    g.add_argument("--array", default="64,64", help="systolic array rows,cols")
    g.add_argument("--bandwidth", type=float, default=64.0, help="DRAM GB/s")
    g.add_argument("--dram-latency", type=float, default=100.0, help="DRAM access latency, ns")
    g.add_argument("--frequency", type=float, default=1.0, help="GHz")
    g.add_argument("--vector-width", type=int, default=128, help="vector unit lanes")
    g.add_argument("--mvu-width", type=int, default=128,
                   help="matrix-vector unit lanes (NEW upstream field; defaults to array cols "
                        "if unset upstream, so always pass it explicitly)")
    g.add_argument("--scratchpad", type=int, default=2097152, help="general scratchpad bytes (2 MiB)")
    g.add_argument("--num-banks", type=int, default=16)
    g.add_argument("--bank-width", type=int, default=128, help="bytes per bank per cycle")
    g.add_argument("--input-buffer", type=int, default=512)
    g.add_argument("--weight-buffer", type=int, default=1152)
    g.add_argument("--accum-buffer", type=int, default=512)
    g.add_argument("--double-buffered-l2", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--double-buffered-accum", action=argparse.BooleanOptionalAction, default=True)
    g.add_argument("--extra-compiler-flag", action="append", default=[],
                   help="raw flag(s) forwarded to test_codegen, e.g. --extra-compiler-flag=--gemv_weight_layout=ck")


def hardware_argv(own: argparse.Namespace, *, qconfig: str, layers: int, context: int,
                  output_dir: Path) -> list[str]:
    argv = [
        "llama_decode", "--qconfig", qconfig, "--bf16",
        "--num_hidden_layers", str(layers),
        "--layout_policy", "systolic",
        "--pe_array_size", own.array,
        "--vector_unit_width", str(own.vector_width),
        "--matrix_vector_unit_width", str(own.mvu_width),
        "--scratchpad_size", str(own.scratchpad),
        "--num_banks", str(own.num_banks), "--bank_width", str(own.bank_width),
        "--input_buffer_size", str(own.input_buffer),
        "--weight_buffer_size", str(own.weight_buffer),
        "--accum_buffer_size", str(own.accum_buffer),
        "--frequency", str(own.frequency),
        "--dram_bandwidth", str(own.bandwidth),
        "--dram_access_latency", str(own.dram_latency),
        "--context_length", str(context),
        "--model_output_dir", str(output_dir),
    ]
    if own.double_buffered_l2:
        argv.append("--double_buffered_l2")
    if own.double_buffered_accum:
        argv.append("--double_buffered_accum_buffer")
    argv.extend(own.extra_compiler_flag)
    return argv


def hardware_dict(own: argparse.Namespace) -> dict:
    return {k: getattr(own, k) for k in (
        "array", "bandwidth", "dram_latency", "frequency", "vector_width", "mvu_width",
        "scratchpad", "num_banks", "bank_width", "input_buffer", "weight_buffer",
        "accum_buffer", "double_buffered_l2", "double_buffered_accum", "extra_compiler_flag")}


# --------------------------------------------------------------------------
# Result capture
# --------------------------------------------------------------------------
def capture_schedule(result, config, output: Path, *, keep_records: bool = True) -> dict:
    """Write ``operations.json`` and return the compact part of it.

    ``ops`` carries ``units`` per priced op, which is how we tell a GEMM that
    went to the array from one priced on the matrix-vector / vector unit.
    """
    from voyager_compiler.codegen.reporting.summary import kernel_rows  # noqa: PLC0415

    rows = kernel_rows(result)
    counts = Counter(r.op_key for r in result.records if r.kind == "compute")
    for skip in result.skips:
        for eid in skip.template:
            rec = result.records[eid]
            if rec.kind == "compute":
                counts[rec.op_key] += skip.repeats
    ops = []
    for op in result.ops:
        d = asdict(op)
        d["count"] = counts[op.key]
        d["units"] = list(op.units)
        ops.append(d)
    dispatch = Counter()
    for op in ops:
        if op["op_type"] == "gemm":
            dispatch["+".join(op["units"])] += 1
    payload = {
        "total_cycles": result.total_latency,
        "busy_compute": result.busy_compute, "busy_dram": result.busy_dram,
        "busy_any": result.busy_any,
        "hardware": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(config).items()},
        "dram_read_bytes": result.dram_read_bytes, "dram_write_bytes": result.dram_write_bytes,
        "dram_weight_bytes": result.dram_weight_bytes, "dram_kv_bytes": result.dram_kv_bytes,
        "dram_activation_bytes": result.dram_activation_bytes,
        "gemm_dispatch_counts": dict(dispatch),
        "kernels": [{**asdict(row), "span": row.span, "bound": row.bound} for row in rows],
        "ops": ops,
        "skips": [asdict(s) for s in result.skips],
    }
    if keep_records:
        payload["records"] = [asdict(r) for r in result.records]
    (output / "operations.json").write_text(json.dumps(payload, indent=1, default=str))
    return {k: payload[k] for k in ("total_cycles", "busy_compute", "busy_dram", "busy_any",
                                    "dram_read_bytes", "dram_write_bytes", "dram_weight_bytes",
                                    "dram_kv_bytes", "dram_activation_bytes", "gemm_dispatch_counts")}


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def environment_note() -> dict:
    import platform  # noqa: PLC0415
    note = {"python": sys.version, "platform": platform.platform(), "argv": sys.argv.copy()}
    for mod in ("torch", "torchao", "transformers", "numpy"):
        try:
            note[mod] = __import__(mod).__version__
        except Exception as exc:  # pragma: no cover
            note[mod] = f"unavailable: {exc!r}"
    return note


def offline_env() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.dont_write_bytecode = True
