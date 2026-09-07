#!/usr/bin/env python3
"""Run lossless n-gram prompt-lookup decoding on MT-Bench-style questions."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
from typing import Any
import uuid

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from decoders.first_principles_speculative_decoder import choose_device, memory_status, timed_operation
from decoders.ngram_speculative_decoder import NgramStepTrace, generate
from decoders.stripped_down_llama_assisted_decoder import dtype_from_arg
from tools.run_medusa_mtbench import (
    DEFAULT_STOP_STRINGS,
    append_jsonl,
    build_prompt,
    default_trace_path,
    read_questions,
    trim_answer,
    truncate_file,
    write_run_config,
)


STEP_FIELDS = (
    "method",
    "question_id",
    "category",
    "turn_index",
    "step",
    "requested_draft_tokens",
    "matched_ngram_size",
    "actual_draft_tokens",
    "target_verify_positions",
    "accepted_draft_tokens",
    "appended_tokens",
    "output_length",
)


def append_csv(path: Path, entries: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=STEP_FIELDS)
        if header:
            writer.writeheader()
        writer.writerows(entries)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-file", required=True)
    parser.add_argument("--answers-jsonl", required=True)
    parser.add_argument("--trace-jsonl", default=None)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--tokenizer-model", default=None)
    parser.add_argument("--prompt-style", choices=("vicuna", "plain"), default="plain")
    parser.add_argument("--stop-string", action="append", default=None)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--num-speculative-tokens", type=int, default=16)
    parser.add_argument("--max-matching-ngram-size", type=int, default=4)
    parser.add_argument("--min-matching-ngram-size", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default=None)
    parser.add_argument("--dtype", choices=("auto", "bfloat16", "float16", "float32", "none"), default="float16")
    parser.add_argument("--heartbeat-seconds", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = choose_device(args.device)
    answer_path = Path(args.answers_jsonl)
    trace_path = Path(args.trace_jsonl) if args.trace_jsonl else default_trace_path(answer_path)
    steps_path = answer_path.with_name(f"{answer_path.stem}.steps.csv")
    stop_strings = list(args.stop_string) if args.stop_string is not None else list(DEFAULT_STOP_STRINGS)
    tokenizer_name = args.tokenizer_model or args.target_model

    for path in (answer_path, trace_path, steps_path):
        truncate_file(path)
    print(f"run config: {write_run_config(answer_path, args)}")

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    kwargs: dict[str, Any] = {"low_cpu_mem_usage": True}
    dtype = dtype_from_arg(args.dtype)
    if dtype is not None:
        kwargs["dtype"] = dtype
    with timed_operation("target model from_pretrained", torch.device("cpu"), args.heartbeat_seconds):
        model = AutoModelForCausalLM.from_pretrained(args.target_model, **kwargs)
    with timed_operation("target model to device", device, args.heartbeat_seconds):
        model = model.to(device).eval()
    print(f"Target ready. Memory: {memory_status(device)}", flush=True)

    questions = read_questions(Path(args.question_file), limit=args.limit, offset=args.offset)
    suite_started = time.perf_counter()
    for question_index, question in enumerate(questions, 1):
        print(f"QUESTION {question_index}/{len(questions)} id={question.question_id}", flush=True)
        history: list[tuple[str, str]] = []
        answers: list[str] = []
        turn_stats: list[dict[str, Any]] = []
        for turn_index, user_turn in enumerate(question.turns, 1):
            history.append(("user", user_turn))
            prompt = build_prompt(history, args.prompt_style)
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            prompt_length = int(inputs.input_ids.shape[-1])
            trace: list[NgramStepTrace] = []
            started = time.perf_counter()
            with torch.inference_mode():
                output_ids = generate(
                    model,
                    inputs.input_ids,
                    max_new_tokens=args.max_new_tokens,
                    eos_token_id=tokenizer.eos_token_id,
                    num_speculative_tokens=args.num_speculative_tokens,
                    max_matching_ngram_size=args.max_matching_ngram_size,
                    min_matching_ngram_size=args.min_matching_ngram_size,
                    trace_steps=trace,
                    heartbeat_seconds=args.heartbeat_seconds,
                )
            elapsed = time.perf_counter() - started
            generated_ids = output_ids[0, prompt_length:]
            raw_answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
            answer = trim_answer(raw_answer, stop_strings)
            answers.append(answer)
            history.append(("assistant", answer))

            accepted = sum(item.accepted_count for item in trace)
            appended = sum(len(item.appended_tokens) for item in trace)
            generated_count = int(generated_ids.shape[-1])
            if appended != generated_count:
                raise ValueError("n-gram trace does not account for every generated token")
            stats = {
                "turn_index": turn_index,
                "prompt_token_count": prompt_length,
                "generated_token_count": generated_count,
                "elapsed_seconds": elapsed,
                "steps": len(trace),
                "accepted_draft_token_count": accepted,
                "appended_token_count": appended,
                "appended_tokens_per_step": appended / len(trace) if trace else 0.0,
                "matched_steps": sum(bool(item.draft_tokens) for item in trace),
                "raw_answer": raw_answer,
            }
            turn_stats.append(stats)
            append_csv(
                steps_path,
                [
                    {
                        "method": args.model_id,
                        "question_id": question.question_id,
                        "category": question.category,
                        "turn_index": turn_index,
                        "step": item.step,
                        "requested_draft_tokens": item.requested_draft_tokens,
                        "matched_ngram_size": item.matched_ngram_size,
                        "actual_draft_tokens": len(item.draft_tokens),
                        "target_verify_positions": len(item.draft_tokens) + 1,
                        "accepted_draft_tokens": item.accepted_count,
                        "appended_tokens": len(item.appended_tokens),
                        "output_length": item.output_length,
                    }
                    for item in trace
                ],
            )
            append_jsonl(
                trace_path,
                {
                    "question_id": question.question_id,
                    "category": question.category,
                    "turn_index": turn_index,
                    "prompt": prompt,
                    "user_turn": user_turn,
                    "answer": answer,
                    "stats": stats,
                    "trace": [asdict(item) for item in trace],
                },
            )
            print(
                f"[question {question.question_id} turn {turn_index}] tokens={generated_count} "
                f"steps={len(trace)} tokens/step={stats['appended_tokens_per_step']:.3f} "
                f"matched_steps={stats['matched_steps']}",
                flush=True,
            )

        append_jsonl(
            answer_path,
            {
                "question_id": question.question_id,
                "answer_id": uuid.uuid4().hex,
                "model_id": args.model_id,
                "choices": [{"index": 0, "turns": answers}],
                "tstamp": time.time(),
                "decoding_stats": turn_stats,
            },
        )

    print(f"complete in {time.perf_counter() - suite_started:.2f}s", flush=True)
    print(f"answers: {answer_path}\ntraces: {trace_path}\nsteps: {steps_path}", flush=True)


if __name__ == "__main__":
    main()
