#!/usr/bin/env python3
"""Run official EAGLE-1 differential, Medusa-2, and EAGLE-3 follow-ups."""

from __future__ import annotations

import os
from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parents[1]
RESULTS = "/results/followups_20260816"
QUESTIONS = "/tmp/mt_bench/question.jsonl"
QUESTION_URL = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/main/"
    "fastchat/llm_judge/data/mt_bench/question.jsonl"
)
EAGLE1_COMMIT = "996026ef8645b1205f51109c654c5d4a4b7922ab"
EAGLE_CURRENT_COMMIT = "cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b"
MEDUSA_COMMIT = "e2a5d20c048a9b0a4092e6933c34313687422518"


app = modal.App("specdecoding-followups")
hf_cache = modal.Volume.from_name("specdecoding-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("specdecoding-results", create_if_missing=True)


def base_image() -> modal.Image:
    return (
        modal.Image.debian_slim(python_version="3.10")
        .apt_install("git")
        .pip_install(
            "numpy<2",
            "torch==2.1.2",
            "transformers==4.36.2",
            "accelerate==0.25.0",
            "sentencepiece==0.1.99",
            "protobuf==3.20.3",
            "fschat==0.2.31",
            "shortuuid",
        )
    )


eagle1_image = (
    base_image()
    .run_commands("git clone https://github.com/SafeAILab/EAGLE.git /opt/EAGLE")
    .run_commands(f"git -C /opt/EAGLE checkout {EAGLE1_COMMIT}")
    .run_commands("pip install --no-deps -e /opt/EAGLE")
    .add_local_dir(
        ROOT,
        remote_path="/repo",
        ignore=["**/.git", "run_logs", "voyager_out", "archive", "scratch", "**/__pycache__", "**/*.pyc"],
    )
)

eagle3_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git")
    .pip_install(
        "numpy<2",
        "torch==2.6.0",
        "transformers==4.53.1",
        "accelerate==0.26.0",
        "sentencepiece==0.1.99",
        "protobuf==3.20.3",
        "fschat==0.2.31",
        "shortuuid",
    )
    .run_commands("git clone https://github.com/SafeAILab/EAGLE.git /opt/EAGLE")
    .run_commands(f"git -C /opt/EAGLE checkout {EAGLE_CURRENT_COMMIT}")
    .run_commands("pip install --no-deps -e /opt/EAGLE")
    .add_local_dir(
        ROOT,
        remote_path="/repo",
        ignore=["**/.git", "run_logs", "voyager_out", "archive", "scratch", "**/__pycache__", "**/*.pyc"],
    )
)

medusa_image = (
    base_image()
    .run_commands("git clone https://github.com/FasterDecoding/Medusa.git /opt/Medusa")
    .run_commands(f"git -C /opt/Medusa checkout {MEDUSA_COMMIT}")
    .run_commands("pip install --no-deps -e /opt/Medusa")
    .add_local_dir(
        ROOT,
        remote_path="/repo",
        ignore=["**/.git", "run_logs", "voyager_out", "archive", "scratch", "**/__pycache__", "**/*.pyc"],
    )
)


def prepare() -> dict[str, str]:
    import urllib.request

    question_path = Path(QUESTIONS)
    if not question_path.exists():
        question_path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(QUESTION_URL, question_path)
    return dict(os.environ, HF_HOME="/cache/huggingface", PYTHONUNBUFFERED="1")


def execute(argv: list[str]) -> str:
    import subprocess

    subprocess.run(argv, cwd="/repo", env=prepare(), check=True)
    results.commit()
    return "complete"


@app.function(
    image=eagle1_image,
    gpu=os.environ.get("FOLLOWUP_GPU", "A10G"),
    timeout=8 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/results": results},
)
def eagle1(limit: int, max_new_tokens: int, skip_baseline: bool = False) -> str:
    suffix = f"_max{max_new_tokens}" if max_new_tokens not in {32, 512} else ""
    argv = [
            "python", "tools/run_official_eagle_mtbench.py",
            "--variant", "eagle1",
            "--question-file", QUESTIONS,
            "--output-dir", f"{RESULTS}/eagle1_official_limit{limit}{suffix}",
            "--limit", str(limit),
            "--max-new-tokens", str(max_new_tokens),
        ]
    if skip_baseline:
        argv.append("--skip-baseline")
    return execute(argv)


@app.function(
    image=medusa_image,
    gpu=os.environ.get("FOLLOWUP_GPU", "A10G"),
    timeout=8 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/results": results},
)
def medusa2(limit: int, max_new_tokens: int) -> str:
    return execute(
        [
            "python", "tools/run_official_medusa2_mtbench.py",
            "--question-file", QUESTIONS,
            "--output-dir", f"{RESULTS}/medusa2_official_limit{limit}",
            "--limit", str(limit),
            "--max-new-tokens", str(max_new_tokens),
        ]
    )


@app.function(
    image=eagle3_image,
    gpu=os.environ.get("FOLLOWUP_GPU", "A10G"),
    timeout=8 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/results": results},
)
def eagle3(limit: int, max_new_tokens: int) -> str:
    return execute(
        [
            "python", "tools/run_official_eagle_mtbench.py",
            "--variant", "eagle3",
            "--question-file", QUESTIONS,
            "--output-dir", f"{RESULTS}/eagle3_official_limit{limit}",
            "--limit", str(limit),
            "--max-new-tokens", str(max_new_tokens),
            "--total-token", "60",
            "--depth", "5",
            "--top-k", "10",
        ]
    )


@app.local_entrypoint()
def main(experiment: str = "all", stage: str = "smoke") -> None:
    if experiment not in {"all", "eagle1", "medusa2", "eagle3"}:
        raise ValueError("--experiment must be all, eagle1, medusa2, or eagle3")
    if stage == "smoke":
        limit, max_new_tokens = 1, 32
    elif stage == "full":
        limit, max_new_tokens = 20, 512
    elif stage == "differential":
        if experiment != "eagle1":
            raise ValueError("--stage differential is only defined for --experiment eagle1")
        limit, max_new_tokens = 20, 1024
    else:
        raise ValueError("--stage must be smoke, full, or differential")

    calls = {"eagle1": eagle1, "medusa2": medusa2, "eagle3": eagle3}
    selected = list(calls) if experiment == "all" else [experiment]
    for name in selected:
        print(f"starting {name} stage={stage}")
        if name == "eagle1":
            print(f"{name}: {eagle1.remote(limit, max_new_tokens, stage == 'differential')}")
        else:
            print(f"{name}: {calls[name].remote(limit, max_new_tokens)}")


if __name__ == "__main__":
    pass
