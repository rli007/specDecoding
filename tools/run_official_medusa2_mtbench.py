#!/usr/bin/env python3
"""Run the official full-model Medusa-2 checkpoint and its own backbone baseline."""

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

from medusa.model.medusa_model import MedusaModel
from medusa.model.kv_cache import initialize_past_key_values
from medusa.model.utils import reset_medusa_mode

from tools.run_medusa_mtbench import build_prompt, read_questions, trim_answer, truncate_file


DEFAULT_MODEL = "FasterDecoding/medusa-v1.0-vicuna-7b-v1.5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--question-file", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    return parser.parse_args()


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def medusa_generate(model, tokenizer, input_ids: torch.Tensor, max_new_tokens: int):
    prompt_length = int(input_ids.shape[-1])
    previous_length = prompt_length
    widths: list[int] = []
    final_text = ""
    started = time.perf_counter()
    generator = model.medusa_generate(
        input_ids,
        temperature=0.0,
        medusa_choices=model.get_medusa_choice(model.base_model_name_or_path),
        sampling="typical",
        fast=True,
    )
    for item in generator:
        current_length = int(model.current_length_data[0].item())
        raw_width = current_length - previous_length
        remaining = max_new_tokens - sum(widths)
        width = min(raw_width, max(remaining, 0))
        if width:
            widths.append(width)
        final_text = item["text"]
        previous_length = current_length
        if sum(widths) >= max_new_tokens:
            break
    # The official generator yields whole accepted blocks. The final block can
    # cross our token budget even though ``widths`` above is clipped. Truncate
    # the returned continuation too, otherwise answer text and the next-turn
    # prompt contain tokens that the trace says were never generated.
    text_ids = tokenizer(final_text, add_special_tokens=False).input_ids
    if len(text_ids) > max_new_tokens:
        final_text = tokenizer.decode(
            text_ids[:max_new_tokens],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )
    return final_text, widths, time.perf_counter() - started


def greedy_generate(model, tokenizer, input_ids: torch.Tensor, max_new_tokens: int):
    prompt_length = int(input_ids.shape[-1])
    generated = input_ids
    if not hasattr(model, "past_key_values"):
        (
            model.past_key_values,
            model.past_key_values_data,
            model.current_length_data,
        ) = initialize_past_key_values(model.base_model)
    model.current_length_data.zero_()
    reset_medusa_mode(model)
    started = time.perf_counter()
    _, _, logits = model(
        input_ids,
        past_key_values=model.past_key_values,
        output_orig=True,
        medusa_forward=True,
        use_cache=True,
    )
    for _ in range(max_new_tokens):
        next_input = torch.argmax(logits[:, -1], dim=-1, keepdim=True)
        generated = torch.cat((generated, next_input), dim=-1)
        if int(next_input.item()) == int(tokenizer.eos_token_id):
            break
        _, _, logits = model(
            next_input,
            past_key_values=model.past_key_values,
            output_orig=True,
            medusa_forward=True,
            use_cache=True,
        )
    text = tokenizer.decode(generated[0, prompt_length:], skip_special_tokens=True)
    return text, int(generated.shape[-1]) - prompt_length, time.perf_counter() - started


def run_method(method, model, tokenizer, questions, args, output_dir):
    answers_path = output_dir / f"{method}_answers.jsonl"
    traces_path = output_dir / f"{method}_traces.jsonl"
    truncate_file(answers_path)
    truncate_file(traces_path)
    total_tokens = 0
    total_steps = 0
    for q_index, question in enumerate(questions, start=1):
        history: list[tuple[str, str]] = []
        answers: list[str] = []
        for turn_index, user_turn in enumerate(question.turns, start=1):
            history.append(("user", user_turn))
            prompt = build_prompt(history, "vicuna")
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.cuda()
            with torch.inference_mode():
                if method == "medusa2":
                    raw_answer, widths, elapsed = medusa_generate(
                        model, tokenizer, input_ids, args.max_new_tokens
                    )
                else:
                    model.base_model.model.medusa_mask = None
                    model.base_model.model.medusa_mode = None
                    raw_answer, tokens, elapsed = greedy_generate(
                        model, tokenizer, input_ids, args.max_new_tokens
                    )
                    widths = [1] * tokens
            answer = trim_answer(raw_answer, ["USER:", "ASSISTANT:"])
            history.append(("assistant", answer))
            answers.append(answer)
            total_tokens += sum(widths)
            total_steps += len(widths)
            append_jsonl(
                traces_path,
                {
                    "question_id": question.question_id,
                    "category": question.category,
                    "turn_index": turn_index,
                    "prompt": prompt,
                    "answer": answer,
                    "steps": len(widths),
                    "appended_widths": widths,
                    "tokens": sum(widths),
                    "tokens_per_step": sum(widths) / len(widths) if widths else 0.0,
                    "elapsed_seconds": elapsed,
                },
            )
            print(
                f"[{method}] q={q_index}/{len(questions)} turn={turn_index} "
                f"tokens={sum(widths)} steps={len(widths)} "
                f"tok/step={sum(widths) / len(widths) if widths else 0:.3f}",
                flush=True,
            )
        append_jsonl(
            answers_path,
            {
                "question_id": question.question_id,
                "answer_id": uuid.uuid4().hex,
                "model_id": f"official-medusa2-vicuna-v1.5-{method}",
                "choices": [{"index": 0, "turns": answers}],
                "tstamp": time.time(),
            },
        )
    return {
        "method": method,
        "tokens": total_tokens,
        "steps": total_steps,
        "tokens_per_step": total_tokens / total_steps if total_steps else 0.0,
        "answers": str(answers_path),
        "traces": str(traces_path),
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    questions = read_questions(Path(args.question_file), args.limit, args.offset)
    model = MedusaModel.from_pretrained(
        args.model,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
        device_map="auto",
    ).eval()
    tokenizer = model.get_tokenizer()
    results = [
        run_method("medusa2", model, tokenizer, questions, args, output_dir),
        run_method("baseline", model, tokenizer, questions, args, output_dir),
    ]
    payload = {
        "model": args.model,
        "base_model_revision": "Medusa-2 jointly trained backbone stored in the checkpoint",
        "tree": {"preset": "vicuna_7b_stage2", "nodes": 64},
        "limit": args.limit,
        "max_new_tokens": args.max_new_tokens,
        "results": results,
    }
    (output_dir / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
