#!/usr/bin/env python3
"""Run the full-model Voyager Medusa P=1 latency job on Modal.

This is a cloud launcher for ``run_voyager_medusa_p1_latency.py``.  It ships
the current local specDecoding and Voyager compiler sources into a Modal
image, requests a high-memory CPU container, forces ``--target-method full``,
persists Hugging Face downloads and reports in a Modal Volume, and downloads
the reports to this repository when the job finishes.

The default is the full-model point that was killed by macOS locally:

    * Vicuna-7B, all 32 decoder layers
    * unquantized BF16 weights, activations, and KV cache
    * context length 512
    * N=64 verification nodes
    * all five Medusa heads at P=1

Prerequisites (once per laptop):

    python -m pip install "modal>=1.5,<2"
    modal setup

Run the default N=64 point:

    modal run tools/run_voyager_medusa_p1_modal.py

Run selected full-model points:

    modal run tools/run_voyager_medusa_p1_modal.py \
      --tree-nodes 1,64,120,128

If Hugging Face requires a token, first create a Modal secret containing
``HF_TOKEN``, then pass its name:

    modal secret create huggingface-secret HF_TOKEN=hf_...
    modal run tools/run_voyager_medusa_p1_modal.py \
      --hf-secret huggingface-secret

This estimates Sphinx latency in Voyager.  It does not run the model on a
Modal GPU, RTL, or Sphinx silicon.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path, PurePosixPath
from typing import Any

import modal


LOCAL_REPO_ROOT = Path(__file__).resolve().parents[1]
LOCAL_VOYAGER_COMPILER = Path(
    os.environ.get(
        "VOYAGER_COMPILER_ROOT",
        Path.home() / "Desktop" / "voyager" / "voyager-compiler",
    )
).expanduser()

REMOTE_REPO_ROOT = Path("/workspace/specDecoding")
REMOTE_VOYAGER_COMPILER = Path("/workspace/voyager/voyager-compiler")
VOLUME_MOUNT = Path("/vol")
VOLUME_NAME = "voyager-medusa-full"

if not (LOCAL_REPO_ROOT / "decoders").is_dir():
    raise RuntimeError(f"Missing decoder sources under {LOCAL_REPO_ROOT}")
if not (LOCAL_VOYAGER_COMPILER / "pyproject.toml").is_file():
    raise RuntimeError(
        "Voyager compiler checkout not found. Set VOYAGER_COMPILER_ROOT to "
        "the directory containing voyager-compiler/pyproject.toml."
    )


# Dependencies come from Voyager's own pinned pyproject. Source is added after
# dependency installation so edits do not invalidate the expensive pip layer.
image = (
    modal.Image.debian_slim(python_version="3.13")
    .apt_install("git")
    .pip_install_from_pyproject(str(LOCAL_VOYAGER_COMPILER / "pyproject.toml"))
    .add_local_dir(
        str(LOCAL_REPO_ROOT / "tools"),
        str(REMOTE_REPO_ROOT / "tools"),
        copy=True,
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_dir(
        str(LOCAL_REPO_ROOT / "decoders"),
        str(REMOTE_REPO_ROOT / "decoders"),
        copy=True,
        ignore=["__pycache__", "*.pyc"],
    )
    .add_local_dir(
        str(LOCAL_VOYAGER_COMPILER),
        str(REMOTE_VOYAGER_COMPILER),
        copy=True,
        ignore=[".git", "build", "__pycache__", "*.pyc", "*.egg-info"],
    )
    .workdir(str(REMOTE_REPO_ROOT))
    .env(
        {
            "HF_HOME": str(VOLUME_MOUNT / "huggingface"),
            "HF_HUB_CACHE": str(VOLUME_MOUNT / "huggingface" / "hub"),
            "HF_XET_CACHE": str(VOLUME_MOUNT / "huggingface" / "xet"),
            "HF_XET_HIGH_PERFORMANCE": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "PYTHONUNBUFFERED": "1",
        }
    )
)

app = modal.App("voyager-medusa-p1-full", image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(
    cpu=16.0,
    memory=128 * 1024,
    ephemeral_disk=100 * 1024,
    timeout=12 * 60 * 60,
    volumes={str(VOLUME_MOUNT): volume},
)
def run_full_model(
    run_name: str,
    tree_nodes: str,
    context_length: int,
    random_head_weights: bool,
) -> dict[str, Any]:
    """Execute the existing runner unchanged, but force full-model targets."""
    import subprocess

    output_dir = VOLUME_MOUNT / "results" / run_name
    output_dir.mkdir(parents=True, exist_ok=False)
    command = [
        "python",
        str(REMOTE_REPO_ROOT / "tools" / "run_voyager_medusa_p1_latency.py"),
        "--target-method",
        "full",
        "--tree-nodes",
        tree_nodes,
        "--context-length",
        str(context_length),
        "--voyager-root",
        str(REMOTE_VOYAGER_COMPILER),
        "--output-dir",
        str(output_dir),
    ]
    if random_head_weights:
        command.append("--random-head-weights")

    print("Running full-model Voyager command:", flush=True)
    print(" ".join(command), flush=True)
    started = time.perf_counter()
    try:
        completed = subprocess.run(command, check=False)
        return_code = completed.returncode
    finally:
        # Make partial diagnostics durable even if the underlying runner fails.
        volume.commit()

    payload: dict[str, Any] = {
        "run_name": run_name,
        "volume": VOLUME_NAME,
        "remote_output_dir": f"results/{run_name}",
        "return_code": return_code,
        "host_elapsed_seconds": time.perf_counter() - started,
    }
    result_path = output_dir / "result.json"
    if result_path.is_file():
        payload["result"] = json.loads(result_path.read_text())
    failure_path = output_dir / "failure.json"
    if failure_path.is_file():
        payload["failure"] = json.loads(failure_path.read_text())
    return payload


def _download_run(remote_dir: str, local_dir: Path) -> int:
    """Download every regular result file from the persistent Modal Volume."""
    from modal.types import FileEntryType

    volume.reload()
    local_dir.mkdir(parents=True, exist_ok=False)
    remote_root = PurePosixPath(remote_dir.lstrip("/"))
    downloaded = 0
    for entry in volume.listdir(remote_dir, recursive=True):
        if entry.type != FileEntryType.FILE:
            continue
        remote_path = PurePosixPath(entry.path.lstrip("/"))
        relative_path = remote_path.relative_to(remote_root)
        destination = local_dir / Path(*relative_path.parts)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("wb") as handle:
            for chunk in volume.read_file(entry.path):
                handle.write(chunk)
        downloaded += 1
    return downloaded


@app.local_entrypoint()
def main(
    tree_nodes: str = "64",
    context_length: int = 512,
    memory_mib: int = 128 * 1024,
    cpu: float = 16.0,
    timeout_hours: int = 12,
    hf_secret: str = "",
    local_output_dir: str = "",
    random_head_weights: bool = False,
) -> None:
    """Launch one high-memory worker and fetch its reports when complete."""
    if context_length <= 0:
        raise ValueError("--context-length must be positive")
    if memory_mib <= 0 or cpu <= 0 or timeout_hours <= 0:
        raise ValueError("Modal memory, CPU, and timeout values must be positive")

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    node_label = tree_nodes.replace(":", "to").replace(",", "-")
    run_name = (
        f"medusa_p1_bf16_full_N{node_label}_ctx{context_length}_{timestamp}"
    )

    options: dict[str, Any] = {
        "cpu": cpu,
        "memory": memory_mib,
        "timeout": timeout_hours * 60 * 60,
    }
    if hf_secret:
        options["secrets"] = [modal.Secret.from_name(hf_secret)]

    print(
        f"Launching {run_name} with {cpu:g} CPU cores and "
        f"{memory_mib / 1024:.1f} GiB RAM..."
    )
    worker = run_full_model.with_options(**options)
    payload = worker.remote(
        run_name=run_name,
        tree_nodes=tree_nodes,
        context_length=context_length,
        random_head_weights=random_head_weights,
    )

    destination = (
        Path(local_output_dir).expanduser().resolve()
        if local_output_dir
        else LOCAL_REPO_ROOT / "voyager_out" / run_name
    )
    downloaded = _download_run(payload["remote_output_dir"], destination)

    print(json.dumps(payload, indent=2, sort_keys=True))
    print(f"Downloaded {downloaded} report files to {destination}")
    print(
        f"Persistent copy: modal volume get {VOLUME_NAME} "
        f"{payload['remote_output_dir']}"
    )
    if payload["return_code"] != 0:
        raise SystemExit(payload["return_code"])
    result_status = payload.get("result", {}).get("status")
    if result_status not in (None, "complete"):
        raise SystemExit(
            f"Voyager subprocess exited normally, but sweep status is "
            f"{result_status!r}; inspect the downloaded failure reports."
        )
