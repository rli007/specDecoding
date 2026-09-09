"""Bounded, low-cost draft-only measurements for standard SD.

No target models are loaded. Each invocation collects reusable agreement on
saved target continuations and validates selected policies by draft rollout.
"""

import json
import os
from pathlib import Path
import time

import modal

ROOT = Path(__file__).resolve().parents[1]
COMPILER = ROOT / "scratch/standard_sd_search_20260907/voyager-compiler"
COMMIT = "67a0e907f02c8af29ec4061187e786fb89b97d23"
CAMPAIGN = "standard_sd_search_20260907"
GPU = os.environ.get("SD_SEARCH_GPU", "A100-80GB")
PAIRS = {
    "amd135": ("llama2_7b", "amd/AMD-Llama-135m"),
    "jack68": ("llama2_7b", "JackFram/llama-68m"),
    "jack160": ("llama2_7b", "JackFram/llama-160m"),
    "llama1b": ("llama31_8b", "meta-llama/Llama-3.2-1B"),
    "qwama": ("llama31_8b", "turboderp/Qwama-0.5B-Instruct"),
}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "graphviz")
    .pip_install_from_pyproject(str(COMPILER / "pyproject.toml"))
    .add_local_dir(COMPILER, "/opt/voyager-compiler", copy=True,
                   ignore=[".git", "build", "**/__pycache__", "**/*.pyc"])
    .run_commands("python -m pip install --no-deps -e /opt/voyager-compiler")
    .add_local_dir(ROOT / "tools", "/repo/tools", ignore=["**/__pycache__"])
    .add_local_dir(ROOT / "decoders", "/repo/decoders", ignore=["**/__pycache__"])
)
app = modal.App("standard-sd-draft-search")
cache = modal.Volume.from_name("specdecoding-hf-cache")
results = modal.Volume.from_name("specdecoding-results")


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=3600,
              max_containers=4, secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/cache": cache, "/results": results})
def collect(key: str, qconfig: str, kivi: bool, turn_limit: int, validation: str,
            isolated_validation: bool = False, question_set: str = "diverse5",
            quantized_qwama: bool = False):
    import subprocess
    actual_gpu = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True).strip()
    gpu_rate = 0.000694 if "A100" in actual_gpu else 0.000222
    print(f"GPU hardware: {actual_gpu}", flush=True)
    pair, model = PAIRS[key]
    if question_set not in {"diverse5", "writing5"}:
        raise ValueError(f"unknown question set: {question_set}")
    question_suffix = "_diverse5" if question_set == "diverse5" else ""
    agreement_suffix = (
        "_quantized" if key == "qwama" and quantized_qwama
        else "_bf16agreement" if key == "qwama"
        else ""
    )
    tag = (f"{key}_{qconfig}_{'kivi' if kivi else 'int6kv'}_turns{turn_limit or 10}"
           f"{agreement_suffix}"
           f"{question_suffix}")
    destination = Path("/results") / CAMPAIGN / tag
    original_agreement = destination / "agreement.json"
    if isolated_validation:
        if not original_agreement.is_file():
            raise FileNotFoundError(original_agreement)
        destination = Path("/results") / CAMPAIGN / "validation" / tag / validation
    destination.mkdir(parents=True, exist_ok=True)
    output = destination / "agreement.json"
    if isolated_validation and not output.exists():
        output.write_bytes(original_agreement.read_bytes())
    # These are existing results of the user's previous Modal runs. No local
    # prompts, target traces, run logs, or weights are included in this image.
    target_tag = f"{pair}_mxnf4_attn_head_int6_kivi{question_suffix}"
    target_traces = (Path("/results/quantized_standard_sd") / target_tag
                     / "target_traces.jsonl")
    if not target_traces.is_file():
        raise FileNotFoundError(f"Missing existing Modal target trace: {target_traces}")
    reuse_agreement = False
    if output.exists():
        previous = json.loads(output.read_text())
        validated = {row["policy"] for row in previous.get("validation", [])}
        required = set(validation.split(",")) if validation else set()
        reuse_agreement = (previous.get("status") == "complete"
                           and previous.get("prediction_rule") == "torch_argmax_first_index")
        if reuse_agreement and required <= validated:
            return {"status": "reused", "path": str(output), "total_seconds": previous["total_seconds"]}
    use_raw_collector = key == "qwama" and not quantized_qwama
    cmd = [
        "python", "/repo/tools/standard_sd_search.py",
        "validate" if reuse_agreement else ("collect_raw" if use_raw_collector else "collect"),
        "--target-traces", str(target_traces), "--draft-model", model,
        "--qconfig", qconfig, "--kivi" if kivi else "--no-kivi",
        "--device", "cuda", "--threads", "2", "--turn-limit", str(turn_limit),
        "--voyager-root", "/opt/voyager-compiler", "--voyager-commit", COMMIT,
        "--output", str(output),
    ]
    if validation and not use_raw_collector:
        cmd += ["--validate", validation]
    if reuse_agreement:
        cmd += ["--agreement", str(output)]
    if turn_limit and turn_limit <= 2:
        cmd.append("--debug-cache")
    started = time.monotonic()
    env = dict(os.environ, HF_HOME="/cache/huggingface", PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")
    with (destination / "run.log").open("a" if reuse_agreement else "w") as log:
        process = subprocess.Popen(cmd, env=env, cwd="/repo", stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        code = process.wait()
    elapsed = time.monotonic() - started
    # Public Modal rates checked 2026-09-07. Counts full requested CPU/RAM
    # continuously as a conservative resource estimate; image build excluded.
    estimate = elapsed * (gpu_rate + 4 * 0.0000131 + 32 * 0.00000222)
    metadata = {"command": cmd, "voyager_commit": COMMIT, "exit_code": code,
                "elapsed_seconds": elapsed, "estimated_resource_usd": estimate,
                "resources": {"gpu": actual_gpu, "cpu": 4, "memory_gib": 32},
                "path": str(output)}
    metadata_path = destination / "run_metadata.json"
    if metadata_path.exists():
        old_metadata = json.loads(metadata_path.read_text())
        metadata["previous_runs"] = old_metadata.pop("previous_runs", []) + [old_metadata]
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    results.commit()
    if code:
        raise RuntimeError(f"Draft search failed, exit {code}; logs saved to {destination}")
    return metadata


@app.local_entrypoint()
def main(key: str = "amd135", qconfig: str = "mxnf4_attn_head_int6", kivi: bool = True,
         turn_limit: int = 0, validation: str = "fixed_k8,fixed_k14", parallel: bool = False,
         parallel_validation: bool = False, question_set: str = "diverse5",
         quantized_qwama: bool = True):
    if question_set not in {"diverse5", "writing5"}:
        raise ValueError("--question-set must be diverse5 or writing5")
    keys = key.split(",")
    if any(value not in PAIRS for value in keys):
        raise ValueError(f"Unknown draft in {key}")
    if parallel_validation:
        jobs = [(value, qconfig, kivi, turn_limit, policy, True, question_set,
                 quantized_qwama)
                for value in keys for policy in validation.split(",")]
        for result in collect.starmap(jobs):
            print(json.dumps(result, indent=2))
    elif parallel:
        for result in collect.starmap([
                (value, qconfig, kivi, turn_limit, validation, False, question_set,
                 quantized_qwama)
                for value in keys]):
            print(json.dumps(result, indent=2))
    else:
        for value in keys:
            print(json.dumps(collect.remote(
                value, qconfig, kivi, turn_limit, validation, False, question_set,
                quantized_qwama
            ), indent=2))
