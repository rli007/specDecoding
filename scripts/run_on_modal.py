#!/usr/bin/env python
"""Run the acceptance/run-count benchmark suite on a Modal GPU.

The GPU runs produce the *numerator* of the speedup equation (acceptance and
component run counts, which are device-independent in greedy mode). Cycle
numbers still come from Voyager locally; GPU wall-clock is not a Sphinx number.

One-time setup:
    pip install modal
    modal setup                                    # browser login
    modal secret create huggingface HF_TOKEN=hf_...   # gated Vicuna/Llama weights

Usage:
    modal run scripts/run_on_modal.py --stage smoke
        1 question x 32 tokens for every method; verifies the whole pipeline
        end-to-end (~15 min on top of the first-time model download).

    modal run scripts/run_on_modal.py --stage full
        Real MT-Bench (80 questions, auto-downloaded), 512 tokens/turn:
        Medusa at tree sizes {64,32,16,8,4}, greedy baseline, and draft-model
        assisted decoding (llama-160m, k=5 constant). Roughly 6-10 A10G-hours
        sequentially; pass --parallel to run every config on its own GPU
        (same total cost, much faster wall-clock).

    SUITE_GPU=L4 modal run scripts/run_on_modal.py --stage full
        Override the GPU type (default A10G, 24 GB; T4's 16 GB is too small
        for Vicuna-7B fp16 + Medusa heads).

Results land in the `specdecoding-results` volume, mirrored per stage.
Download them with:
    modal volume get specdecoding-results / run_logs/modal/
"""

from __future__ import annotations

import os
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]
GPU_KIND = os.environ.get("SUITE_GPU", "A10G")
RESULTS_DIR = "/results"
MINI_QUESTIONS = "examples/mini_mtbench_questions.jsonl"
FULL_QUESTIONS = "/tmp/mt_bench/question.jsonl"
DIVERSE_QUESTIONS = "examples/mtbench_diverse5_questions.jsonl"
QUESTION_URL = (
    "https://raw.githubusercontent.com/lm-sys/FastChat/main/"
    "fastchat/llm_judge/data/mt_bench/question.jsonl"
)

# Model pairs. A --pair flag SELECTS one per run; results land in a per-pair
# folder so pairs can never overwrite each other. heads=None means no public
# Medusa heads exist for that family -> medusa/typical configs are skipped.
PAIRS = {
    "vicuna7b": {
        "target": "lmsys/vicuna-7b-v1.3",
        "draft": "JackFram/llama-160m",
        "heads": "FasterDecoding/medusa-vicuna-7b-v1.3",
        "prompt_style": "vicuna",
        "stop": [],  # runner defaults already trim USER:/ASSISTANT:
        "baseline_id": "vicuna-7b-v1.3-greedy-baseline",
        "baseline_method": "vicuna-7b-baseline",
        "assisted_id_prefix": "stripped-assisted-vicuna-7b-llama-160m",
        "medusa_id_prefix": "first-principles-medusa-vicuna-7b-v1.3",
        "medusa_method_prefix": "medusa-vicuna-7b",
        "eagle_drafter": "yuhuili/EAGLE-Vicuna-7B-v1.3",
        "eagle_id": "first-principles-eagle1-vicuna-7b-v1.3",
    },
    "llama31": {
        "target": "meta-llama/Meta-Llama-3.1-8B",
        "draft": "meta-llama/Llama-3.2-1B",
        "heads": None,
        "prompt_style": "plain",
        "stop": ["User:", "Assistant:"],
        "baseline_id": "llama-3.1-8b-greedy-baseline",
        "baseline_method": "llama-3.1-8b-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-3.1-8b-llama-3.2-1b",
        "medusa_id_prefix": "first-principles-medusa-llama-3.1-8b",
        "medusa_method_prefix": "medusa-llama-3.1-8b",
        "eagle_drafter": None,  # published EAGLE weights target the Instruct variant
        "eagle_id": None,
    },
    "llama31_draft340": {
        "target": "meta-llama/Meta-Llama-3.1-8B",
        "draft": "Axcel7766/Llama3.1-8b-drafter-340m",
        "heads": None,
        "prompt_style": "plain",
        "stop": ["User:", "Assistant:"],
        "baseline_id": "llama-3.1-8b-greedy-baseline",
        "baseline_method": "llama-3.1-8b-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-3.1-8b-drafter-340m",
        "medusa_id_prefix": "first-principles-medusa-llama-3.1-8b",
        "medusa_method_prefix": "medusa-llama-3.1-8b",
        "eagle_drafter": None,
        "eagle_id": None,
    },
    "llama31_draft500": {
        "target": "meta-llama/Meta-Llama-3.1-8B",
        "draft": "Axcel7766/Llama3.1-8b-drafter-500m",
        "heads": None,
        "prompt_style": "plain",
        "stop": ["User:", "Assistant:"],
        "baseline_id": "llama-3.1-8b-greedy-baseline",
        "baseline_method": "llama-3.1-8b-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-3.1-8b-drafter-500m",
        "medusa_id_prefix": "first-principles-medusa-llama-3.1-8b",
        "medusa_method_prefix": "medusa-llama-3.1-8b",
        "eagle_drafter": None,
        "eagle_id": None,
    },
    "llama31_draft500_from1b": {
        "target": "meta-llama/Meta-Llama-3.1-8B",
        "draft": "Axcel7766/Llama3.1-8b-drafter-500m-from-Llama3.2-1b",
        "heads": None,
        "prompt_style": "plain",
        "stop": ["User:", "Assistant:"],
        "baseline_id": "llama-3.1-8b-greedy-baseline",
        "baseline_method": "llama-3.1-8b-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-3.1-8b-drafter-500m-from-1b",
        "medusa_id_prefix": "first-principles-medusa-llama-3.1-8b",
        "medusa_method_prefix": "medusa-llama-3.1-8b",
        "eagle_drafter": None,
        "eagle_id": None,
    },
    "llama31_qwama500": {
        "target": "meta-llama/Meta-Llama-3.1-8B",
        "draft": "turboderp/Qwama-0.5B-Instruct",
        "heads": None,
        "prompt_style": "plain",
        "stop": ["User:", "Assistant:"],
        "baseline_id": "llama-3.1-8b-greedy-baseline",
        "baseline_method": "llama-3.1-8b-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-3.1-8b-qwama-0.5b-instruct",
        "medusa_id_prefix": "first-principles-medusa-llama-3.1-8b",
        "medusa_method_prefix": "medusa-llama-3.1-8b",
        "eagle_drafter": None,
        "eagle_id": None,
    },
    "llama31_draft1b_instruct": {
        "target": "meta-llama/Meta-Llama-3.1-8B",
        "draft": "meta-llama/Llama-3.2-1B-Instruct",
        "heads": None,
        "prompt_style": "plain",
        "stop": ["User:", "Assistant:"],
        "baseline_id": "llama-3.1-8b-greedy-baseline",
        "baseline_method": "llama-3.1-8b-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-3.1-8b-llama-3.2-1b-instruct",
        "medusa_id_prefix": "first-principles-medusa-llama-3.1-8b",
        "medusa_method_prefix": "medusa-llama-3.1-8b",
        "eagle_drafter": None,
        "eagle_id": None,
    },
    "llama31_draft3b": {
        "target": "meta-llama/Meta-Llama-3.1-8B",
        "draft": "meta-llama/Llama-3.2-3B",
        "heads": None,
        "prompt_style": "plain",
        "stop": ["User:", "Assistant:"],
        "baseline_id": "llama-3.1-8b-greedy-baseline",
        "baseline_method": "llama-3.1-8b-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-3.1-8b-llama-3.2-3b",
        "medusa_id_prefix": "first-principles-medusa-llama-3.1-8b",
        "medusa_method_prefix": "medusa-llama-3.1-8b",
        "eagle_drafter": None,
        "eagle_id": None,
    },
    "llama31_instruct_draft1b_instruct": {
        "target": "meta-llama/Llama-3.1-8B-Instruct",
        "draft": "meta-llama/Llama-3.2-1B-Instruct",
        "heads": None,
        "prompt_style": "llama3",
        "stop": [],
        "baseline_id": "llama-3.1-8b-instruct-greedy-baseline",
        "baseline_method": "llama-3.1-8b-instruct-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-3.1-8b-instruct-llama-3.2-1b-instruct",
        "medusa_id_prefix": "first-principles-medusa-llama-3.1-8b-instruct",
        "medusa_method_prefix": "medusa-llama-3.1-8b-instruct",
        "eagle_drafter": None,
        "eagle_id": None,
    },
    "llama31_instruct_draft1b": {
        "target": "meta-llama/Llama-3.1-8B-Instruct",
        "draft": "meta-llama/Llama-3.2-1B",
        "heads": None,
        "prompt_style": "llama3",
        "stop": [],
        "baseline_id": "llama-3.1-8b-instruct-greedy-baseline",
        "baseline_method": "llama-3.1-8b-instruct-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-3.1-8b-instruct-llama-3.2-1b",
        "medusa_id_prefix": "first-principles-medusa-llama-3.1-8b-instruct",
        "medusa_method_prefix": "medusa-llama-3.1-8b-instruct",
        "eagle_drafter": None,
        "eagle_id": None,
    },
    "llama31_instruct_draft3b_instruct": {
        "target": "meta-llama/Llama-3.1-8B-Instruct",
        "draft": "meta-llama/Llama-3.2-3B-Instruct",
        "heads": None,
        "prompt_style": "llama3",
        "stop": [],
        "baseline_id": "llama-3.1-8b-instruct-greedy-baseline",
        "baseline_method": "llama-3.1-8b-instruct-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-3.1-8b-instruct-llama-3.2-3b-instruct",
        "medusa_id_prefix": "first-principles-medusa-llama-3.1-8b-instruct",
        "medusa_method_prefix": "medusa-llama-3.1-8b-instruct",
        "eagle_drafter": None,
        "eagle_id": None,
    },
    "llama2_amd135": {
        "target": "meta-llama/Llama-2-7b-hf",
        "draft": "amd/AMD-Llama-135m",
        "heads": None,
        "prompt_style": "plain",
        "stop": ["User:", "Assistant:"],
        "baseline_id": "llama-2-7b-greedy-baseline",
        "baseline_method": "llama-2-7b-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-2-7b-amd-llama-135m",
        "medusa_id_prefix": "first-principles-medusa-llama-2-7b",
        "medusa_method_prefix": "medusa-llama-2-7b",
        "eagle_drafter": None,
        "eagle_id": None,
    },
    "llama2_jack160": {
        "target": "meta-llama/Llama-2-7b-hf",
        "draft": "JackFram/llama-160m",
        "heads": None,
        "prompt_style": "plain",
        "stop": ["User:", "Assistant:"],
        "baseline_id": "llama-2-7b-greedy-baseline",
        "baseline_method": "llama-2-7b-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-2-7b-jackfram-llama-160m",
        "medusa_id_prefix": "first-principles-medusa-llama-2-7b",
        "medusa_method_prefix": "medusa-llama-2-7b",
        "eagle_drafter": None,
        "eagle_id": None,
    },
    "llama2_jack68": {
        "target": "meta-llama/Llama-2-7b-hf",
        "draft": "JackFram/llama-68m",
        "heads": None,
        "prompt_style": "plain",
        "stop": ["User:", "Assistant:"],
        "baseline_id": "llama-2-7b-greedy-baseline",
        "baseline_method": "llama-2-7b-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-2-7b-jackfram-llama-68m",
        "medusa_id_prefix": "first-principles-medusa-llama-2-7b",
        "medusa_method_prefix": "medusa-llama-2-7b",
        "eagle_drafter": None,
        "eagle_id": None,
    },
    "llama2_tinyllama11": {
        "target": "meta-llama/Llama-2-7b-hf",
        "draft": "TinyLlama/TinyLlama_v1.1",
        "heads": None,
        "prompt_style": "plain",
        "stop": ["User:", "Assistant:"],
        "baseline_id": "llama-2-7b-greedy-baseline",
        "baseline_method": "llama-2-7b-baseline",
        "assisted_id_prefix": "stripped-assisted-llama-2-7b-tinyllama-1.1b",
        "medusa_id_prefix": "first-principles-medusa-llama-2-7b",
        "medusa_method_prefix": "medusa-llama-2-7b",
        "eagle_drafter": None,
        "eagle_id": None,
    },
}


def pair_flags(pair: dict) -> list[str]:
    flags = ["--prompt-style", pair["prompt_style"]]
    for stop in pair["stop"]:
        flags += ["--stop-string", stop]
    return flags


app = modal.App("specdecoding-suite")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.11.*",
        "transformers==5.6.2",  # matches the locally verified cache-surgery layout
        "accelerate",
        "sentencepiece",
        "protobuf",
    )
    .add_local_dir(
        REPO_ROOT,
        remote_path="/repo",
        ignore=["**/.git", "run_logs", "voyager_out", "archive", "data", "**/__pycache__", "**/*.pyc"],
    )
)

hf_cache = modal.Volume.from_name("specdecoding-hf-cache", create_if_missing=True)
results_volume = modal.Volume.from_name("specdecoding-results", create_if_missing=True)


@app.function(
    image=image,
    gpu=GPU_KIND,
    timeout=8 * 60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, RESULTS_DIR: results_volume},
)
def run_config(name: str, commands: list[list[str]]) -> str:
    import subprocess
    import urllib.request

    env = dict(os.environ, HF_HOME="/cache/huggingface", PYTHONUNBUFFERED="1")

    question_path = Path(FULL_QUESTIONS)
    if not question_path.exists():
        question_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{name}] downloading MT-Bench questions ...", flush=True)
        urllib.request.urlretrieve(QUESTION_URL, question_path)

    for argv in commands:
        print(f"[{name}] running: {' '.join(argv)}", flush=True)
        subprocess.run(argv, cwd="/repo", env=env, check=True)

    results_volume.commit()
    return name


def medusa_config(
    pair: dict,
    tree_size: int,
    question_file: str,
    limit: int,
    max_new_tokens: int,
    out_dir: str,
    acceptance: str = "greedy",
    temperature: float = 0.0,
) -> tuple[str, list[list[str]]]:
    # Typical acceptance is NOT lossless and NOT comparable to the greedy
    # baseline; keep its outputs under a distinct name so greedy results
    # are never overwritten (CLAUDE.md gotcha 5.2).
    tag = f"medusa_tree{tree_size}" if acceptance == "greedy" else f"medusa_tree{tree_size}_{acceptance}_t{temperature:g}"
    answers = f"{out_dir}/{tag}_answers.jsonl"
    traces = f"{out_dir}/{tag}_answers.traces.jsonl"
    run_cmd = [
        "python", "tools/run_medusa_mtbench.py",
        "--question-file", question_file,
        "--answers-jsonl", answers,
        "--trace-jsonl", traces,
        "--model-id", f"{pair['medusa_id_prefix']}-{tag}",
        "--base-model", pair["target"],
        "--medusa-heads", pair["heads"],
        *pair_flags(pair),
        "--tree-size", str(tree_size),
        "--limit", str(limit),
        "--max-new-tokens", str(max_new_tokens),
        "--device", "cuda",
        "--dtype", "float16",
        "--attn-implementation", "eager",  # tree mask must be honored verbatim
        "--no-step-text",
        "--progress",
    ]
    if acceptance != "greedy":
        run_cmd += ["--acceptance", acceptance, "--temperature", str(temperature)]
    return (
        tag,
        [
            run_cmd,
            [
                "python", "tools/export_component_log.py", traces,
                "--method", f"{pair['medusa_method_prefix']}-{tag}",
                "--out", f"{out_dir}/{tag}",
            ],
        ],
    )


def baseline_config(
    pair: dict, question_file: str, limit: int, max_new_tokens: int, out_dir: str
) -> tuple[str, list[list[str]]]:
    answers = f"{out_dir}/vicuna_baseline_answers.jsonl"
    traces = f"{out_dir}/vicuna_baseline_answers.traces.jsonl"
    return (
        "baseline",
        [
            [
                "python", "tools/run_vicuna_mtbench_baseline.py",
                "--question-file", question_file,
                "--answers-jsonl", answers,
                "--trace-jsonl", traces,
                "--model-id", pair["baseline_id"],
                "--base-model", pair["target"],
                *pair_flags(pair),
                "--limit", str(limit),
                "--max-new-tokens", str(max_new_tokens),
                "--device", "cuda",
                "--dtype", "float16",
                "--no-step-text",
                "--progress",
            ],
            [
                "python", "tools/export_component_log.py", traces,
                "--method", pair["baseline_method"],
                "--out", f"{out_dir}/baseline",
            ],
        ],
    )


def assisted_config(
    pair: dict,
    question_file: str,
    limit: int,
    max_new_tokens: int,
    out_dir: str,
    k: int = 5,
    schedule: str = "constant",
    minimum: int = 1,
    maximum: int | None = None,
    ngram_first_tokens: int = 0,
    ngram_max_matching_size: int = 4,
    ngram_min_matching_size: int = 1,
) -> tuple[str, list[list[str]]]:
    # The assisted runner writes its component/step CSVs itself.
    tag = f"assisted_k{k}" if schedule == "constant" else f"assisted_k{k}_{schedule}_{minimum}_{maximum or 'unbounded'}"
    ngram_flags: list[str] = []
    if ngram_first_tokens:
        tag += f"_hybrid_n{ngram_first_tokens}_g{ngram_max_matching_size}_m{ngram_min_matching_size}"
        ngram_flags = [
            "--ngram-first-tokens", str(ngram_first_tokens),
            "--ngram-max-matching-size", str(ngram_max_matching_size),
            "--ngram-min-matching-size", str(ngram_min_matching_size),
        ]
    schedule_flags = ["--assistant-schedule", schedule]
    if schedule == "heuristic":
        schedule_flags += ["--assistant-min-tokens", str(minimum)]
        if maximum is not None:
            schedule_flags += ["--assistant-max-tokens", str(maximum)]
    return (
        tag,
        [
            [
                "python", "tools/run_assisted_mtbench.py",
                "--question-file", question_file,
                "--answers-jsonl", f"{out_dir}/{tag}_answers.jsonl",
                "--model-id", f"{pair['assisted_id_prefix']}-{tag}",
                "--target-model", pair["target"],
                "--assistant-model", pair["draft"],
                *pair_flags(pair),
                "--num-assistant-tokens", str(k),
                *schedule_flags,
                *ngram_flags,
                "--limit", str(limit),
                "--max-new-tokens", str(max_new_tokens),
                "--device", "cuda",
                "--dtype", "float16",
                "--no-step-text",
            ],
        ],
    )


def eagle_config(
    pair: dict, question_file: str, limit: int, max_new_tokens: int, out_dir: str
) -> tuple[str, list[list[str]]]:
    # The EAGLE runner writes its component/step CSVs itself.
    return (
        "eagle1",
        [
            [
                "python", "tools/run_eagle_mtbench.py",
                "--question-file", question_file,
                "--answers-jsonl", f"{out_dir}/eagle1_answers.jsonl",
                "--model-id", pair["eagle_id"],
                "--target-model", pair["target"],
                "--eagle-drafter", pair["eagle_drafter"],
                *pair_flags(pair),
                "--limit", str(limit),
                "--max-new-tokens", str(max_new_tokens),
                "--device", "cuda",
                "--dtype", "float16",
                "--no-step-text",
            ],
        ],
    )


def ngram_config(
    pair: dict,
    question_file: str,
    limit: int,
    max_new_tokens: int,
    out_dir: str,
    speculative_tokens: int,
    max_ngram: int,
) -> tuple[str, list[list[str]]]:
    tag = f"ngram_n{speculative_tokens}_g{max_ngram}"
    return (
        tag,
        [[
            "python", "tools/run_ngram_mtbench.py",
            "--question-file", question_file,
            "--answers-jsonl", f"{out_dir}/{tag}_answers.jsonl",
            "--model-id", f"llama-2-7b-{tag}",
            "--target-model", pair["target"],
            *pair_flags(pair),
            "--num-speculative-tokens", str(speculative_tokens),
            "--max-matching-ngram-size", str(max_ngram),
            "--limit", str(limit),
            "--max-new-tokens", str(max_new_tokens),
            "--device", "cuda",
            "--dtype", "float16",
        ]],
    )


@app.local_entrypoint()
def main(
    stage: str = "smoke",
    tree_sizes: str = "64,32,16,8,4",
    assisted_ks: str = "5",
    ngram_tokens: str = "",
    max_matching_ngram_size: int = 4,
    assistant_schedule: str = "constant",
    assistant_min_tokens: int = 1,
    assistant_max_tokens: int = 0,
    ngram_first_tokens: int = 0,
    hybrid_min_matching_ngram_size: int = 1,
    limit: int = 0,
    max_new_tokens: int = 1024,  # canonical MT-Bench / Spec-Bench generation length
    parallel: bool = False,
    typical_temperature: float = 0.7,
    pair: str = "vicuna7b",
    question_set: str = "writing5",
    only: str = "",
):
    """Suite = Medusa (greedy) at each tree size, greedy baseline, assisted K sweep,
    plus Medusa with typical acceptance at each tree size when
    typical_temperature > 0 (default 0.7; pass --typical-temperature 0 to skip).
    Typical runs are lossy and land in separate *_typical_t* files; greedy runs
    are the lossless, baseline-comparable ones."""
    if typical_temperature < 0:
        raise ValueError("--typical-temperature must be >= 0 (0 disables typical runs).")
    if pair not in PAIRS:
        raise ValueError(f"--pair must be one of {sorted(PAIRS)}")
    if question_set not in {"writing5", "diverse5"}:
        raise ValueError("--question-set must be writing5 or diverse5")
    pair_spec = PAIRS[pair]
    if assistant_schedule not in {"constant", "heuristic"}:
        raise ValueError("--assistant-schedule must be constant or heuristic")
    if assistant_min_tokens < 1 or (assistant_max_tokens and assistant_max_tokens < assistant_min_tokens):
        raise ValueError("invalid assistant budget bounds")
    draft_budgets = sorted({int(part) for part in assisted_ks.split(",") if part.strip()})
    if not draft_budgets or any(k < 1 for k in draft_budgets):
        raise ValueError("--assisted-ks must contain positive comma-separated integers")
    ngram_budgets = sorted({int(part) for part in ngram_tokens.split(",") if part.strip()})
    if any(value < 1 for value in ngram_budgets) or max_matching_ngram_size < 1:
        raise ValueError("n-gram token counts and matching size must be positive")

    if stage == "smoke":
        question_file, limit, max_new_tokens = MINI_QUESTIONS, 1, 32
        out_dir = f"{RESULTS_DIR}/smoke"
        sizes = [64]
    elif stage == "full":
        question_file = (
            FULL_QUESTIONS if question_set == "writing5" else DIVERSE_QUESTIONS
        )
        # Limited runs get their own folder so a later full run can't overwrite them.
        out_dir = f"{RESULTS_DIR}/gpu_suite_full" if limit == 0 else f"{RESULTS_DIR}/gpu_suite_limit{limit}"
        if question_set == "diverse5":
            out_dir += "_diverse5"
        sizes = [int(part) for part in tree_sizes.split(",") if part.strip()]
    else:
        raise ValueError("stage must be 'smoke' or 'full'")

    if pair != "vicuna7b":
        out_dir = f"{out_dir}_{pair}"  # per-pair folder: pairs can never overwrite each other

    configs = []
    if pair_spec["heads"] is not None:
        configs += [
            medusa_config(pair_spec, size, question_file, limit, max_new_tokens, out_dir)
            for size in sizes
        ]
        if typical_temperature > 0:
            configs += [
                medusa_config(pair_spec, size, question_file, limit, max_new_tokens, out_dir, "typical", typical_temperature)
                for size in sizes
            ]
    else:
        print(f"pair {pair} has no public Medusa heads: running baseline + assisted only")
    if pair_spec.get("eagle_drafter"):
        configs.append(eagle_config(pair_spec, question_file, limit, max_new_tokens, out_dir))
    configs.append(baseline_config(pair_spec, question_file, limit, max_new_tokens, out_dir))
    configs.extend(
        assisted_config(
            pair_spec,
            question_file,
            limit,
            max_new_tokens,
            out_dir,
            k,
            schedule=assistant_schedule,
            minimum=assistant_min_tokens,
            maximum=assistant_max_tokens or None,
            ngram_first_tokens=ngram_first_tokens,
            ngram_max_matching_size=max_matching_ngram_size,
            ngram_min_matching_size=hybrid_min_matching_ngram_size,
        )
        for k in draft_budgets
    )
    configs.extend(
        ngram_config(
            pair_spec,
            question_file,
            limit,
            max_new_tokens,
            out_dir,
            value,
            max_matching_ngram_size,
        )
        for value in ngram_budgets
    )

    if only:
        wanted = {part.strip() for part in only.split(",") if part.strip()}
        unknown = wanted - {name for name, _ in configs}
        if unknown:
            raise ValueError(f"--only names not in this suite: {sorted(unknown)}")
        configs = [(name, commands) for name, commands in configs if name in wanted]

    print(f"stage={stage} pair={pair} gpu={GPU_KIND} configs={[name for name, _ in configs]}")
    if parallel:
        for result in run_config.starmap(configs):
            print(f"done: {result}")
    else:
        for name, commands in configs:
            print(f"done: {run_config.remote(name, commands)}")

    print(f"\nAll configs finished. Download results with:")
    print("  modal volume get specdecoding-results / run_logs/modal/")
