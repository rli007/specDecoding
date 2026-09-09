#!/usr/bin/env python
"""Run the two headline standard-SD pairs with Voyager PT2E + KIVI on Modal."""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parents[1]
LOCAL_VOYAGER = Path.home() / "Desktop" / "voyager" / "voyager-compiler"
VOYAGER_COMMIT = "4439baa5e84ea8a20567e2e4a71c4d21add41210"
RESULTS = "/results"
QUESTIONS = "/tmp/mt_bench/question.jsonl"
DIVERSE_QUESTIONS = "/repo/examples/mtbench_diverse5_questions.jsonl"
QUESTION_URL = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/main/"
    "fastchat/llm_judge/data/mt_bench/question.jsonl"
)
GPU = os.environ.get("QUANT_SD_GPU", "A100-80GB")

PAIRS = {
    "llama31_8b": {
        "target": "meta-llama/Meta-Llama-3.1-8B",
        "draft": "meta-llama/Llama-3.2-1B",
        "k": 12,
    },
    "llama2_7b": {
        "target": "meta-llama/Llama-2-7b-hf",
        "draft": "amd/AMD-Llama-135m",
        "k": 14,
    },
}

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
            "**/.git",
            "run_logs",
            "voyager_out",
            "archive",
            "data",
            "**/__pycache__",
            "**/*.pyc",
        ],
    )
)

app = modal.App("specdecoding-quantized-standard-sd")
hf_cache = modal.Volume.from_name("specdecoding-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("specdecoding-results", create_if_missing=True)


@app.function(
    image=image,
    gpu=GPU,
    memory=96 * 1024,
    timeout=8 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, RESULTS: results},
)
def run_pair(
    name: str,
    limit: int,
    max_new_tokens: int,
    qconfig: str,
    kivi: bool,
    reuse_target_traces: bool,
    question_set: str,
) -> dict:
    import subprocess
    import urllib.request

    pair = PAIRS[name]
    if question_set == "writing5":
        question_path = Path(QUESTIONS)
        if not question_path.exists():
            question_path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(QUESTION_URL, question_path)
        selected_questions = QUESTIONS
        question_suffix = ""
    elif question_set == "diverse5":
        selected_questions = DIVERSE_QUESTIONS
        question_suffix = "_diverse5"
    else:
        raise ValueError(f"unknown question set: {question_set}")

    tag = f"{name}_{qconfig}_{'kivi' if kivi else 'bf16kv'}{question_suffix}"
    out = Path(RESULTS) / "quantized_standard_sd" / tag
    out.mkdir(parents=True, exist_ok=True)
    target_traces = out / "target_traces.jsonl"
    shared = [
        "--target-model",
        pair["target"],
        "--max-new-tokens",
        str(max_new_tokens),
        "--cache-len",
        "2048",
        "--qconfig",
        qconfig,
        "--torch-dtype",
        "bfloat16",
        "--residual-length",
        "128",
        "--bake",
        "--voyager-root",
        "/opt/voyager-compiler",
        "--device",
        "cuda",
    ]
    shared.append("--kivi" if kivi else "--no-kivi")
    target_command = [
        "python",
        "tools/run_quantized_sd_two_phase.py",
        "--phase",
        "target",
        "--question-file",
        selected_questions,
        "--target-traces-jsonl",
        str(target_traces),
        "--answers-jsonl",
        str(out / "answers.jsonl"),
        "--limit",
        str(limit),
        *shared,
    ]
    draft_command = [
        "python",
        "tools/run_quantized_sd_two_phase.py",
        "--phase",
        "draft",
        "--target-traces-jsonl",
        str(target_traces),
        "--summary-json",
        str(out / "summary.json"),
        "--steps-csv",
        str(out / "steps.csv"),
        "--assistant-model",
        pair["draft"],
        "--num-assistant-tokens",
        str(pair["k"]),
        *shared,
    ]
    env = dict(os.environ, HF_HOME="/cache/huggingface", PYTHONUNBUFFERED="1")
    if reuse_target_traces:
        if not target_traces.is_file():
            raise FileNotFoundError(f"missing saved target trace: {target_traces}")
        print("reusing target phase:", target_traces, flush=True)
    else:
        print("running target phase:", " ".join(target_command), flush=True)
        subprocess.run(target_command, cwd="/repo", env=env, check=True)
    print("running draft phase:", " ".join(draft_command), flush=True)
    subprocess.run(draft_command, cwd="/repo", env=env, check=True)
    payload = json.loads((out / "summary.json").read_text())
    payload["voyager_commit"] = VOYAGER_COMMIT
    (out / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    results.commit()
    return payload


@app.local_entrypoint()
def main(
    stage: str = "smoke",
    pair: str = "both",
    qconfig: str = "mxnf4_attn_head_int6",
    kivi: bool = True,
    parallel: bool = False,
    reuse_target_traces: bool = False,
    question_set: str = "diverse5",
):
    if question_set not in {"diverse5", "writing5"}:
        raise ValueError("--question-set must be diverse5 or writing5")
    if stage == "smoke":
        limit, max_new_tokens = 1, 32
    elif stage == "full":
        limit, max_new_tokens = 5, 512
    else:
        raise ValueError("--stage must be smoke or full")
    names = list(PAIRS) if pair == "both" else [pair]
    unknown = set(names) - set(PAIRS)
    if unknown:
        raise ValueError(f"unknown pair(s): {sorted(unknown)}")
    args = [
        (name, limit, max_new_tokens, qconfig, kivi, reuse_target_traces, question_set)
        for name in names
    ]
    if parallel:
        outputs = list(run_pair.starmap(args))
    else:
        outputs = [run_pair.remote(*entry) for entry in args]
    for payload in outputs:
        print(
            json.dumps(
                {
                    "target": payload["target_model"],
                    "draft": payload["assistant_model"],
                    "k": payload["draft_budget"],
                    "tok_per_target": payload[
                        "output_tokens_per_target_verification"
                    ],
                    "accepted_per_target": payload[
                        "accepted_draft_tokens_per_target_verification"
                    ],
                    "tok_per_speculative_target": payload[
                        "output_tokens_per_speculative_verification"
                    ],
                    "accepted_per_speculative_target": payload[
                        "accepted_draft_tokens_per_speculative_verification"
                    ],
                    "summary": (
                        f"{RESULTS}/quantized_standard_sd/"
                        f"{('llama31_8b' if '3.1' in payload['target_model'] else 'llama2_7b')}_"
                        f"{qconfig}_{'kivi' if kivi else 'bf16kv'}"
                        f"{'_diverse5' if question_set == 'diverse5' else ''}/summary.json"
                    ),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
