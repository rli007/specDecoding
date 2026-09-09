#!/usr/bin/env python
"""Run the corrected Voyager speculative-verification profiler on Modal."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parents[1]
LOCAL_VOYAGER = Path.home() / "Desktop/voyager/voyager-compiler"
VOYAGER_COMMIT = "67a0e907f02c8af29ec4061187e786fb89b97d23"
RESULTS = "/results"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "graphviz")
    .pip_install_from_pyproject(str(LOCAL_VOYAGER / "pyproject.toml"))
    .add_local_dir(
        LOCAL_VOYAGER,
        remote_path="/opt/voyager-compiler",
        copy=True,
        ignore=[".git", "build", "**/__pycache__", "**/*.pyc"],
    )
    .run_commands("python -m pip install --no-deps -e /opt/voyager-compiler")
    .add_local_dir(
        ROOT,
        remote_path="/repo",
        ignore=[
            ".git",
            "run_logs",
            "voyager_out",
            "archive",
            "data",
            "**/__pycache__",
            "**/*.pyc",
        ],
    )
)

app = modal.App("sphinx-llama2-spec-verify-profile")
hf_cache = modal.Volume.from_name("specdecoding-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("specdecoding-results", create_if_missing=True)


@app.function(
    image=image,
    memory=96 * 1024,
    cpu=16,
    timeout=8 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, RESULTS: results},
)
def profile() -> dict:
    output = Path(RESULTS) / (
        "llama2_7b_spec_verify_32gbs_1p75m_"
        "mxnf4_attn_head_int6_upstream_67a0e90"
    )
    command = [
        "python",
        "/repo/tools/profile_spec_verify.py",
        "--voyager_root",
        "/opt/voyager-compiler",
        "--tokens",
        "1,6,64",
        "--model_name_or_path",
        "meta-llama/Llama-2-7b-hf",
        "--compile_single_layer",
        "--qconfig",
        "mxnf4_attn_head_int6",
        "--bf16",
        "--quantize_attention_mask",
        "--layout_policy",
        "systolic",
        "--pe_array_size",
        "64,64",
        "--scratchpad_size",
        "1835008",
        "--num_banks",
        "16",
        "--bank_width",
        "32",
        "--double_buffered_l2",
        "--frequency",
        "1.0",
        "--dram_bandwidth",
        "32",
        "--dram_access_latency",
        "100",
        "--context_length",
        "1024",
        "--model_output_dir",
        str(output),
    ]
    env = dict(
        os.environ,
        HF_HOME="/cache/huggingface",
        PYTHONUNBUFFERED="1",
        VOYAGER_COMMIT=VOYAGER_COMMIT,
    )
    subprocess.run(command, cwd="/opt/voyager-compiler", env=env, check=True)
    payload = json.loads((output / "summary.json").read_text())
    results.commit()
    return payload


@app.local_entrypoint()
def main():
    print(json.dumps(profile.remote(), indent=2))
