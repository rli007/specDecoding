#!/usr/bin/env python
"""Run Qwama-0.5B assisted decoding against base Llama-3.1-8B on Modal.

This narrow launcher uploads only the source files needed by the assisted
decoder and the bundled diverse-five question file. Writing questions 81--85
are downloaded from FastChat inside the container.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import modal


ROOT = Path(__file__).resolve().parents[1]
RESULTS = "/results"
WRITING_QUESTIONS = "/tmp/mt_bench_writing5.jsonl"
DIVERSE_QUESTIONS = "/repo/examples/mtbench_diverse5_questions.jsonl"
QUESTION_URL = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/main/"
    "fastchat/llm_judge/data/mt_bench/question.jsonl"
)
TARGET = "meta-llama/Meta-Llama-3.1-8B"
DRAFT = "turboderp/Qwama-0.5B-Instruct"
GPU = os.environ.get("QWAMA_GPU", "A10G")


def add_required_files(image: modal.Image) -> modal.Image:
    files = (
        "tools/__init__.py",
        "tools/run_assisted_mtbench.py",
        "tools/run_medusa_mtbench.py",
        "tools/run_local_medusa.py",
        "decoders/__init__.py",
        "decoders/first_principles_speculative_decoder.py",
        "decoders/stripped_down_llama_assisted_decoder.py",
        "decoders/medusa_speculative_decoder.py",
        "examples/mtbench_diverse5_questions.jsonl",
    )
    for relative in files:
        image = image.add_local_file(
            ROOT / relative,
            remote_path=f"/repo/{relative}",
            copy=True,
        )
    return image


image = add_required_files(
    modal.Image.debian_slim(python_version="3.11").pip_install(
        "torch==2.11.*",
        "transformers==5.6.2",
        "accelerate",
        "sentencepiece",
        "protobuf",
    )
)

app = modal.App("specdecoding-qwama")
hf_cache = modal.Volume.from_name("specdecoding-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("specdecoding-results", create_if_missing=True)


@app.function(
    image=image,
    gpu=GPU,
    timeout=8 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, RESULTS: results},
)
def run_set(question_set: str, max_new_tokens: int, k: int) -> dict:
    import subprocess
    import urllib.request

    if question_set == "writing5":
        path = Path(WRITING_QUESTIONS)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(QUESTION_URL, path)
        question_file = WRITING_QUESTIONS
    elif question_set == "diverse5":
        question_file = DIVERSE_QUESTIONS
    else:
        raise ValueError("question_set must be writing5 or diverse5")

    out = Path(RESULTS) / f"qwama_llama31_8b_{question_set}_k{k}"
    out.mkdir(parents=True, exist_ok=True)
    answers = out / "answers.jsonl"
    command = [
        "python",
        "tools/run_assisted_mtbench.py",
        "--question-file",
        question_file,
        "--answers-jsonl",
        str(answers),
        "--model-id",
        f"stripped-assisted-llama-3.1-8b-qwama-0.5b-k{k}",
        "--target-model",
        TARGET,
        "--assistant-model",
        DRAFT,
        "--prompt-style",
        "plain",
        "--stop-string",
        "User:",
        "--stop-string",
        "Assistant:",
        "--num-assistant-tokens",
        str(k),
        "--assistant-schedule",
        "constant",
        "--limit",
        "5",
        "--max-new-tokens",
        str(max_new_tokens),
        "--device",
        "cuda",
        "--dtype",
        "float16",
        "--no-step-text",
    ]
    env = dict(os.environ, HF_HOME="/cache/huggingface", PYTHONUNBUFFERED="1")
    print("running:", " ".join(command), flush=True)
    subprocess.run(command, cwd="/repo", env=env, check=True)

    records = [json.loads(line) for line in answers.read_text().splitlines() if line]
    output_tokens = sum(
        int(turn["generated_token_count"])
        for record in records
        for turn in record["decoding_stats"]
    )
    steps_path = answers.with_suffix(".steps.csv")
    import csv

    with steps_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    accepted = sum(int(row["accepted_assistant_tokens"]) for row in rows)
    draft_calls = sum(int(row["draft_calls"]) for row in rows)
    payload = {
        "question_set": question_set,
        "target_model": TARGET,
        "assistant_model": DRAFT,
        "k": k,
        "questions": len(records),
        "turns": sum(len(record["decoding_stats"]) for record in records),
        "output_tokens": output_tokens,
        "steps": len(rows),
        "accepted_assistant_tokens": accepted,
        "draft_calls": draft_calls,
        "output_tokens_per_step": output_tokens / len(rows),
        "accepted_tokens_per_step": accepted / len(rows),
        "draft_calls_per_step": draft_calls / len(rows),
        "artifacts": str(out),
    }
    (out / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    results.commit()
    return payload


@app.local_entrypoint()
def main(
    question_set: str = "both",
    max_new_tokens: int = 512,
    k: int = 8,
    ks: str = "",
):
    if question_set == "both":
        names = ("writing5", "diverse5")
    elif question_set in {"writing5", "diverse5"}:
        names = (question_set,)
    else:
        raise ValueError("--question-set must be both, writing5, or diverse5")

    budgets = sorted({int(part) for part in ks.split(",") if part.strip()}) if ks else [k]
    if not budgets or any(budget < 1 or budget > 32 for budget in budgets):
        raise ValueError("--k/--ks values must be in 1..32")
    arguments = [
        (name, max_new_tokens, budget) for name in names for budget in budgets
    ]
    payloads = (
        list(run_set.starmap(arguments))
        if len(arguments) > 1
        else [run_set.remote(*arguments[0])]
    )
    for payload in payloads:
        print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
