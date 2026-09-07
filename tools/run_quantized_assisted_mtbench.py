#!/usr/bin/env python
"""Measure standard-SD acceptance with Voyager quantized models and KIVI.

This runner uses voyager-compiler's executable PT2E prefill/decode graphs for
both the target and draft.  Target verification is evaluated token by token
through the exported one-token decode graph, but is counted as one logical
verification.  Rejected speculative cache entries are overwritten at the
correction position, matching a logical cache crop without copying buffers.
"""

from __future__ import annotations

import argparse
import csv
import importlib
import json
from pathlib import Path
import sys
import time
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.run_medusa_mtbench import (  # noqa: E402
    DEFAULT_STOP_STRINGS,
    append_jsonl,
    build_prompt,
    read_questions,
    trim_answer,
    truncate_file,
)


DEFAULT_VOYAGER_ROOT = Path.home() / "Desktop" / "voyager" / "voyager-compiler"
STEP_FIELDS = (
    "question_id",
    "turn_index",
    "step",
    "kind",
    "prefix_length",
    "requested_draft_tokens",
    "accepted_draft_tokens",
    "appended_tokens",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run greedy standard SD with Voyager quantization and KIVI."
    )
    parser.add_argument("--question-file", required=True)
    parser.add_argument("--answers-jsonl", required=True)
    parser.add_argument("--summary-json", required=True)
    parser.add_argument("--steps-csv", required=True)
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--assistant-model", required=True)
    parser.add_argument("--tokenizer-model", default=None)
    parser.add_argument("--prompt-style", choices=("vicuna", "plain", "llama3"), default="plain")
    parser.add_argument("--stop-string", action="append", default=None)
    parser.add_argument("--num-assistant-tokens", type=int, required=True)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--cache-len", type=int, default=2048)
    parser.add_argument("--qconfig", default="mxnf4_attn_head_int6")
    parser.add_argument("--decode-qconfig", default=None)
    parser.add_argument("--torch-dtype", default="bfloat16")
    parser.add_argument("--residual-length", type=int, default=128)
    parser.add_argument("--kivi", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--bake", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--voyager-root", type=Path, default=DEFAULT_VOYAGER_ROOT)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def import_voyager_common(voyager_root: Path):
    language_dir = voyager_root.expanduser().resolve() / "examples" / "language_modeling"
    if not (language_dir / "common.py").is_file():
        raise FileNotFoundError(f"missing Voyager language-modeling common.py under {language_dir}")
    sys.path.insert(0, str(language_dir))
    module = importlib.import_module("common")
    required = ("BF16_CONFIG", "SEQ_BLOCK", "build_generator")
    missing = [name for name in required if not hasattr(module, name)]
    if missing:
        raise RuntimeError(f"Voyager common.py is missing required APIs: {missing}")
    return module


def normalize_eos_ids(generator) -> set[int]:
    return {int(token) for token in generator.eos_token_ids if token is not None}


def initialize_generator(generator, input_ids: torch.Tensor, seq_block: int) -> torch.Tensor:
    """Load ``input_ids`` into a generator and return logits for the next token."""
    length = int(input_ids.shape[1])
    padded = -(-length // seq_block) * seq_block
    prompt = torch.nn.functional.pad(
        input_ids.to(generator.device),
        (0, padded - length),
        value=generator.pad_token_id,
    )
    logits, cache = generator.prefill(prompt, use_cache=True)[:2]
    generator.load_cache(cache, length)
    return logits[0, length - 1]


def append_step_row(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=STEP_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def greedy_token(logits: torch.Tensor) -> int:
    return int(logits.argmax().item())


def generate_quantized_speculative(
    target,
    assistant,
    input_ids: torch.Tensor,
    *,
    seq_block: int,
    max_new_tokens: int,
    draft_budget: int,
    residual_length: int | None,
    question_id: str,
    turn_index: int,
    steps_path: Path,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Greedy standard SD over executable one-token Voyager decode graphs."""
    generated = input_ids.to(target.device)
    target_logits = initialize_generator(target, generated, seq_block)
    assistant_logits = initialize_generator(assistant, generated, seq_block)
    target_eos = normalize_eos_ids(target)

    logical_steps = 0
    speculative_steps = 0
    boundary_steps = 0
    accepted_total = 0
    appended_total = 0

    while appended_total < max_new_tokens:
        prefix_len = int(generated.shape[1])
        remaining = max_new_tokens - appended_total
        requested = min(draft_budget, max(remaining - 1, 0))

        # Never let an uncommitted proposal complete a KIVI chunk.  A target
        # token is committed instead; this keeps packed per-channel key scales
        # free of rejected candidates.
        crosses_kivi_boundary = False
        if residual_length is not None and requested:
            through_boundary = residual_length - (prefix_len % residual_length)
            if through_boundary == 1:
                crosses_kivi_boundary = True
            elif through_boundary <= requested:
                requested = through_boundary - 1

        if requested == 0 or crosses_kivi_boundary:
            token = greedy_token(target_logits)
            generated = torch.cat(
                [generated, torch.tensor([[token]], device=generated.device)], dim=1
            )
            appended_total += 1
            logical_steps += 1
            boundary_steps += int(crosses_kivi_boundary)
            append_step_row(
                steps_path,
                {
                    "question_id": question_id,
                    "turn_index": turn_index,
                    "step": logical_steps,
                    "kind": "kivi_boundary" if crosses_kivi_boundary else "final_token",
                    "prefix_length": prefix_len,
                    "requested_draft_tokens": 0,
                    "accepted_draft_tokens": 0,
                    "appended_tokens": 1,
                },
            )
            if token in target_eos or appended_total >= max_new_tokens:
                break
            target_logits = target.step(token, prefix_len)
            assistant_logits = assistant.step(token, prefix_len)
            continue

        draft_tokens: list[int] = []
        next_draft_logits = assistant_logits
        for index in range(requested):
            token = greedy_token(next_draft_logits)
            draft_tokens.append(token)
            if token in target_eos:
                break
            next_draft_logits = assistant.step(token, prefix_len + index)

        target_predictions: list[int] = []
        next_target_logits = target_logits
        for index, token in enumerate(draft_tokens):
            target_predictions.append(greedy_token(next_target_logits))
            next_target_logits = target.step(token, prefix_len + index)
        target_predictions.append(greedy_token(next_target_logits))

        accepted = 0
        for draft_token, target_token in zip(draft_tokens, target_predictions):
            if draft_token != target_token:
                break
            accepted += 1

        draft_ended = bool(draft_tokens) and draft_tokens[-1] in target_eos
        if accepted == len(draft_tokens) and draft_ended:
            appended = list(draft_tokens)
        elif accepted == len(draft_tokens):
            appended = [*draft_tokens, target_predictions[-1]]
        else:
            appended = [*draft_tokens[:accepted], target_predictions[accepted]]
        appended = appended[:remaining]

        generated = torch.cat(
            [generated, torch.tensor([appended], device=generated.device)], dim=1
        )
        accepted_total += min(accepted, len(appended))
        appended_total += len(appended)
        logical_steps += 1
        speculative_steps += 1
        append_step_row(
            steps_path,
            {
                "question_id": question_id,
                "turn_index": turn_index,
                "step": logical_steps,
                "kind": "speculative",
                "prefix_length": prefix_len,
                "requested_draft_tokens": len(draft_tokens),
                "accepted_draft_tokens": min(accepted, len(appended)),
                "appended_tokens": len(appended),
            },
        )

        if any(token in target_eos for token in appended):
            break

        # Both graphs may contain rejected candidates above this position.
        # Writing the committed correction/bonus at its true position restores
        # the logical state; later attention is bounded by cache_position.
        last_position = prefix_len + len(appended) - 1
        last_token = appended[-1]
        target_logits = target.step(last_token, last_position)
        assistant_logits = assistant.step(last_token, last_position)

    return generated, {
        "logical_target_verifications": logical_steps,
        "speculative_steps": speculative_steps,
        "kivi_boundary_steps": boundary_steps,
        "accepted_draft_tokens": accepted_total,
        "speculative_appended_tokens": appended_total - boundary_steps,
        "appended_tokens": appended_total,
        "output_tokens_per_target_verification": (
            appended_total / logical_steps if logical_steps else 0.0
        ),
        "accepted_draft_tokens_per_target_verification": (
            accepted_total / logical_steps if logical_steps else 0.0
        ),
    }


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.num_assistant_tokens < 1:
        raise ValueError("--num-assistant-tokens must be positive")
    if args.residual_length % 64:
        raise ValueError("--residual-length must be a multiple of 64")

    common = import_voyager_common(args.voyager_root)
    device = torch.device(args.device)
    stop_strings = (
        list(args.stop_string)
        if args.stop_string is not None
        else list(DEFAULT_STOP_STRINGS)
    )
    questions = read_questions(
        Path(args.question_file), limit=args.limit, offset=args.offset
    )
    if not questions:
        raise ValueError("no questions selected")

    answer_path = Path(args.answers_jsonl)
    summary_path = Path(args.summary_json)
    steps_path = Path(args.steps_csv)
    for path in (answer_path, summary_path, steps_path):
        truncate_file(path)

    build_kwargs = {
        "torch_dtype": args.torch_dtype,
        "qconfig": args.qconfig,
        "decode_qconfig": args.decode_qconfig,
        "kivi": args.kivi,
        "residual_length": args.residual_length,
        "bake": args.bake,
        "codebooks": None,
        "cache_len": args.cache_len,
        "device": device,
    }
    print(f"Building target generator: {args.target_model}", flush=True)
    target, tokenizer = common.build_generator(
        model_id=args.target_model, **build_kwargs
    )

    # Voyager registers DynamicCache inside build_generator().  Standard SD
    # constructs two generators in one process, so clear that global entry
    # before the second call registers the same type again.
    from torch.utils._pytree import _deregister_pytree_node

    _deregister_pytree_node(common.DynamicCache)
    print(f"Building assistant generator: {args.assistant_model}", flush=True)
    assistant, assistant_tokenizer = common.build_generator(
        model_id=args.assistant_model, **build_kwargs
    )
    if tokenizer.vocab_size != assistant_tokenizer.vocab_size:
        raise ValueError(
            f"target/draft vocab mismatch: {tokenizer.vocab_size} vs "
            f"{assistant_tokenizer.vocab_size}"
        )

    all_turns: list[dict[str, Any]] = []
    started = time.perf_counter()
    for question in questions:
        history: list[tuple[str, str]] = []
        answers: list[str] = []
        for turn_index, user_turn in enumerate(question.turns, start=1):
            history.append(("user", user_turn))
            prompt = build_prompt(history, args.prompt_style, tokenizer)
            encoded = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            if encoded.shape[1] + args.max_new_tokens > args.cache_len:
                raise ValueError(
                    f"prompt {encoded.shape[1]} + generation {args.max_new_tokens} "
                    f"exceeds cache {args.cache_len}"
                )
            output, stats = generate_quantized_speculative(
                target,
                assistant,
                encoded,
                seq_block=common.SEQ_BLOCK,
                max_new_tokens=args.max_new_tokens,
                draft_budget=args.num_assistant_tokens,
                residual_length=args.residual_length if args.kivi else None,
                question_id=str(question.question_id),
                turn_index=turn_index,
                steps_path=steps_path,
            )
            generated_ids = output[0, encoded.shape[1] :]
            raw_answer = tokenizer.decode(generated_ids, skip_special_tokens=True)
            answer = trim_answer(raw_answer, stop_strings)
            answers.append(answer)
            history.append(("assistant", answer))
            turn = {
                "question_id": question.question_id,
                "category": question.category,
                "turn_index": turn_index,
                "prompt_tokens": int(encoded.shape[1]),
                "generated_tokens": int(generated_ids.shape[0]),
                **stats,
            }
            all_turns.append(turn)
            print(
                f"{question.question_id}/{turn_index}: "
                f"{stats['output_tokens_per_target_verification']:.4f} tok/target, "
                f"{stats['accepted_draft_tokens_per_target_verification']:.4f} accepted/target",
                flush=True,
            )
        append_jsonl(
            answer_path,
            {
                "question_id": question.question_id,
                "category": question.category,
                "answer": answers,
                "model_id": (
                    f"voyager-{args.qconfig}-kivi{int(args.kivi)}-"
                    f"{args.target_model}-{args.assistant_model}"
                ),
            },
        )

    totals = {
        key: sum(int(turn[key]) for turn in all_turns)
        for key in (
            "logical_target_verifications",
            "speculative_steps",
            "kivi_boundary_steps",
            "accepted_draft_tokens",
            "speculative_appended_tokens",
            "appended_tokens",
        )
    }
    logical = totals["logical_target_verifications"]
    speculative = totals["speculative_steps"]
    payload = {
        "status": "complete",
        "target_model": args.target_model,
        "assistant_model": args.assistant_model,
        "draft_budget": args.num_assistant_tokens,
        "qconfig": args.qconfig,
        "decode_qconfig": args.decode_qconfig or args.qconfig,
        "kivi": args.kivi,
        "kivi_residual_length": args.residual_length if args.kivi else None,
        "kivi_baked": args.bake if args.kivi else False,
        "question_count": len(questions),
        "turn_count": len(all_turns),
        "max_new_tokens_per_turn": args.max_new_tokens,
        "elapsed_seconds": time.perf_counter() - started,
        "totals": totals,
        "output_tokens_per_target_verification": (
            totals["appended_tokens"] / logical if logical else 0.0
        ),
        "accepted_draft_tokens_per_target_verification": (
            totals["accepted_draft_tokens"] / logical if logical else 0.0
        ),
        "output_tokens_per_speculative_verification": (
            totals["speculative_appended_tokens"] / speculative
            if speculative
            else 0.0
        ),
        "accepted_draft_tokens_per_speculative_verification": (
            totals["accepted_draft_tokens"] / speculative
            if speculative
            else 0.0
        ),
        "verification_note": (
            "Each speculative block is one logical target verification; its "
            "logits are evaluated sequentially through Voyager's executable "
            "one-token quantized decode graph."
        ),
        "turns": all_turns,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


if __name__ == "__main__":
    main()
