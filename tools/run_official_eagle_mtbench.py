#!/usr/bin/env python3
"""Run an official EAGLE implementation with exact per-step acceptance logs.

This runner is intentionally thin: the ``eagle`` package must come from an
official checkout selected by the caller.  Use the pre-EAGLE-2 commit
``996026ef8645b1205f51109c654c5d4a4b7922ab`` for ``--variant eagle1`` and the
current pinned official revision for ``--variant eagle3``.  Iterating the
official ``ea_generate`` generator exposes every accepted block without
copying or modifying the decoding algorithm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any
import uuid

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eagle.model.ea_model import EaModel

from tools.run_medusa_mtbench import (
    build_prompt,
    read_questions,
    trim_answer,
    truncate_file,
)


EAGLE1_TARGET = "lmsys/vicuna-7b-v1.3"
EAGLE1_DRAFTER = "yuhuili/EAGLE-Vicuna-7B-v1.3"
EAGLE3_TARGET = "meta-llama/Llama-3.1-8B-Instruct"
EAGLE3_DRAFTER = "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B"
LLAMA3_SYSTEM = (
    "You are a helpful, respectful and honest assistant. Always answer as "
    "helpfully as possible, while being safe. Your answers should not include "
    "any harmful, unethical, racist, sexist, toxic, dangerous, or illegal "
    "content. Please ensure that your responses are socially unbiased and "
    "positive in nature.\n\nIf a question does not make any sense, or is not "
    "factually coherent, explain why instead of answering something not "
    "correct. If you don't know the answer to a question, please don't share "
    "false information."
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("eagle1", "eagle3"), required=True)
    parser.add_argument("--question-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--target-model", default=None)
    parser.add_argument("--eagle-model", default=None)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--total-token", type=int, default=60)
    parser.add_argument("--depth", type=int, default=5)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--skip-baseline", action="store_true")
    return parser.parse_args()


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def prompt_and_input_ids(tokenizer, variant: str, history: list[tuple[str, str]]):
    if variant == "eagle1":
        prompt = build_prompt(history, "vicuna")
        return prompt, tokenizer(prompt, return_tensors="pt").input_ids

    messages = [{"role": "system", "content": LLAMA3_SYSTEM}]
    messages.extend({"role": role, "content": content} for role, content in history)
    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    return prompt, tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids


def stop_ids(tokenizer, variant: str) -> set[int]:
    result = {int(tokenizer.eos_token_id)}
    if variant == "eagle3":
        result.add(int(tokenizer.convert_tokens_to_ids("<|eot_id|>")))
    return result


def official_eagle_generate(
    model,
    tokenizer,
    variant: str,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> tuple[torch.Tensor, list[int], float]:
    prompt_length = int(input_ids.shape[-1])
    previous_length = prompt_length
    counted_length = prompt_length
    appended_widths: list[int] = []
    final_ids = input_ids
    started = time.perf_counter()

    kwargs: dict[str, Any] = {"temperature": 0.0}
    if variant == "eagle1":
        kwargs["max_steps"] = max_new_tokens
    else:
        kwargs.update(
            max_new_tokens=max_new_tokens,
            max_length=max(prompt_length + max_new_tokens + model.ea_layer.total_tokens + 32, 2048),
            is_llama3=True,
        )

    for output_ids in model.ea_generate(input_ids, **kwargs):
        raw_width = int(output_ids.shape[-1]) - previous_length
        remaining = max_new_tokens - (counted_length - prompt_length)
        counted_width = min(raw_width, max(remaining, 0))
        if counted_width:
            appended_widths.append(counted_width)
            counted_length += counted_width
        final_ids = output_ids[:, :counted_length]
        previous_length = int(output_ids.shape[-1])
        generated = final_ids[0, prompt_length:].tolist()
        if any(token in stop_ids(tokenizer, variant) for token in generated):
            first_stop = min(
                index for index, token in enumerate(generated) if token in stop_ids(tokenizer, variant)
            )
            final_ids = final_ids[:, : prompt_length + first_stop + 1]
            if appended_widths:
                appended_widths[-1] -= counted_length - int(final_ids.shape[-1])
                if appended_widths[-1] == 0:
                    appended_widths.pop()
            break
        if counted_length - prompt_length >= max_new_tokens:
            break

    return final_ids, appended_widths, time.perf_counter() - started


def official_naive_generate(
    model,
    tokenizer,
    variant: str,
    input_ids: torch.Tensor,
    max_new_tokens: int,
) -> tuple[torch.Tensor, float]:
    prompt_length = int(input_ids.shape[-1])
    final_ids = input_ids
    stops = stop_ids(tokenizer, variant)
    kwargs: dict[str, Any] = {"temperature": 0.0}
    if variant == "eagle1":
        kwargs["max_steps"] = max_new_tokens
    else:
        kwargs.update(
            max_new_tokens=max_new_tokens,
            max_length=max(prompt_length + max_new_tokens + model.ea_layer.total_tokens + 32, 2048),
            is_llama3=True,
        )
    started = time.perf_counter()
    for output_ids in model.naive_generate(input_ids, **kwargs):
        final_ids = output_ids[:, : prompt_length + max_new_tokens]
        generated = final_ids[0, prompt_length:].tolist()
        if any(token in stops for token in generated):
            first_stop = min(index for index, token in enumerate(generated) if token in stops)
            final_ids = final_ids[:, : prompt_length + first_stop + 1]
            break
        if int(final_ids.shape[-1]) - prompt_length >= max_new_tokens:
            break
    return final_ids, time.perf_counter() - started


def run_method(
    *,
    method: str,
    model,
    tokenizer,
    args: argparse.Namespace,
    questions,
    output_dir: Path,
) -> dict[str, Any]:
    answer_path = output_dir / f"{method}_answers.jsonl"
    trace_path = output_dir / f"{method}_traces.jsonl"
    truncate_file(answer_path)
    truncate_file(trace_path)
    total_tokens = 0
    total_steps = 0

    for q_index, question in enumerate(questions, start=1):
        history: list[tuple[str, str]] = []
        answers: list[str] = []
        for turn_index, user_turn in enumerate(question.turns, start=1):
            history.append(("user", user_turn))
            prompt, input_ids = prompt_and_input_ids(tokenizer, args.variant, history)
            input_ids = input_ids.cuda()
            prompt_length = int(input_ids.shape[-1])
            with torch.inference_mode():
                if method == "eagle":
                    output_ids, widths, elapsed = official_eagle_generate(
                        model, tokenizer, args.variant, input_ids, args.max_new_tokens
                    )
                else:
                    model.base_model.model.tree_mask = None
                    model.base_model.model.tree_mode = None
                    output_ids, elapsed = official_naive_generate(
                        model, tokenizer, args.variant, input_ids, args.max_new_tokens
                    )
                    widths = [1] * (int(output_ids.shape[-1]) - prompt_length)

            generated_ids = output_ids[0, prompt_length:]
            raw_answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
            trims = ["USER:", "ASSISTANT:"] if args.variant == "eagle1" else []
            answer = trim_answer(raw_answer, trims)
            history.append(("assistant", answer))
            answers.append(answer)
            total_tokens += len(widths) if method == "baseline" else sum(widths)
            total_steps += len(widths)
            append_jsonl(
                trace_path,
                {
                    "question_id": question.question_id,
                    "category": question.category,
                    "turn_index": turn_index,
                    "prompt": prompt,
                    "answer": answer,
                    "prompt_tokens": prompt_length,
                    "generated_tokens": int(generated_ids.shape[-1]),
                    "steps": len(widths),
                    "appended_widths": widths,
                    "tokens_per_step": sum(widths) / len(widths) if widths else 0.0,
                    "elapsed_seconds": elapsed,
                },
            )
            print(
                f"[{method} {args.variant}] q={q_index}/{len(questions)} "
                f"turn={turn_index} tokens={sum(widths)} steps={len(widths)} "
                f"tok/step={sum(widths) / len(widths) if widths else 0:.3f}",
                flush=True,
            )
        append_jsonl(
            answer_path,
            {
                "question_id": question.question_id,
                "answer_id": uuid.uuid4().hex,
                "model_id": f"official-{args.variant}-{method}",
                "choices": [{"index": 0, "turns": answers}],
                "tstamp": time.time(),
            },
        )

    return {
        "method": method,
        "tokens": total_tokens,
        "steps": total_steps,
        "tokens_per_step": total_tokens / total_steps if total_steps else 0.0,
        "answers": str(answer_path),
        "traces": str(trace_path),
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    questions = read_questions(Path(args.question_file), args.limit, args.offset)
    target = args.target_model or (EAGLE1_TARGET if args.variant == "eagle1" else EAGLE3_TARGET)
    drafter = args.eagle_model or (EAGLE1_DRAFTER if args.variant == "eagle1" else EAGLE3_DRAFTER)

    load_kwargs: dict[str, Any] = {
        "base_model_path": target,
        "ea_model_path": drafter,
        "torch_dtype": torch.float16,
        "low_cpu_mem_usage": True,
        "device_map": "auto",
    }
    if args.variant == "eagle3":
        load_kwargs.update(
            use_eagle3=True,
            total_token=args.total_token,
            depth=args.depth,
            top_k=args.top_k,
        )
    model = EaModel.from_pretrained(**load_kwargs).eval()
    tokenizer = model.get_tokenizer()
    summaries = [
        run_method(
            method="eagle",
            model=model,
            tokenizer=tokenizer,
            args=args,
            questions=questions,
            output_dir=output_dir,
        )
    ]
    if not args.skip_baseline:
        summaries.append(
            run_method(
                method="baseline",
                model=model,
                tokenizer=tokenizer,
                args=args,
                questions=questions,
                output_dir=output_dir,
            )
        )

    payload = {
        "variant": args.variant,
        "target_model": target,
        "eagle_model": drafter,
        "limit": args.limit,
        "max_new_tokens": args.max_new_tokens,
        "tree": (
            {"type": "static", "target_nodes": 26, "preset": "mc_sim_7b_63"}
            if args.variant == "eagle1"
            else {
                "type": "dynamic",
                "target_nodes": args.total_token,
                "total_token": args.total_token,
                "depth": args.depth,
                "top_k": args.top_k,
            }
        ),
        "results": summaries,
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
