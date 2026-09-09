#!/usr/bin/env python
"""Measure greedy SD acceptance with one Voyager model resident at a time.

The target phase saves the quantized target's deterministic continuation.  A
separate draft phase loads only the quantized assistant and replays the fixed-k
SD schedule against those tokens.  For greedy lossless speculative decoding,
the saved target continuation fully determines every correction and bonus
token, so this produces the same acceptance schedule without co-resident
target and draft graphs.
"""

from __future__ import annotations

import argparse
import csv
import gc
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
from tools.run_quantized_assisted_mtbench import (  # noqa: E402
    DEFAULT_VOYAGER_ROOT,
    greedy_token,
    import_voyager_common,
    initialize_generator,
    normalize_eos_ids,
)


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
        description="Two-process quantized greedy SD acceptance measurement."
    )
    parser.add_argument("--phase", choices=("target", "draft"), required=True)
    parser.add_argument("--target-traces-jsonl", required=True)
    parser.add_argument("--question-file")
    parser.add_argument("--answers-jsonl")
    parser.add_argument("--summary-json")
    parser.add_argument("--steps-csv")
    parser.add_argument("--target-model", required=True)
    parser.add_argument("--assistant-model")
    parser.add_argument("--prompt-style", choices=("vicuna", "plain", "llama3"), default="plain")
    parser.add_argument("--stop-string", action="append", default=None)
    parser.add_argument("--num-assistant-tokens", type=int)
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
    parser.add_argument(
        "--build-device",
        default=None,
        help="Optional staging device; use cpu to avoid GPU export peaks.",
    )
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def require(args: argparse.Namespace, *names: str) -> None:
    missing = [f"--{name.replace('_', '-')}" for name in names if getattr(args, name) is None]
    if missing:
        raise ValueError(f"{args.phase} phase requires {', '.join(missing)}")


def normalize_pad_token_id(generator, tokenizer) -> None:
    """Keep synthetic right-padding IDs inside the model embedding table."""
    model_vocab_size = getattr(tokenizer, "vocab_size", None)
    if model_vocab_size is None:
        model_vocab_size = len(tokenizer)
    model_vocab_size = int(model_vocab_size)
    if 0 <= int(generator.pad_token_id) < model_vocab_size:
        return
    valid_eos = sorted(
        token
        for token in normalize_eos_ids(generator)
        if 0 <= token < model_vocab_size
    )
    generator.pad_token_id = valid_eos[0] if valid_eos else 0


def move_graph_to(graph: torch.nn.Module, device: torch.device) -> None:
    """Move registered state plus every tensor read by an FX get_attr node."""
    graph.to(device)
    for node in graph.graph.nodes:
        if node.op != "get_attr":
            continue
        owner = graph
        parts = node.target.split(".")
        for part in parts[:-1]:
            owner = getattr(owner, part)
        value = getattr(owner, parts[-1])
        if not torch.is_tensor(value) or value.device == device:
            continue
        moved = value.to(device)
        if isinstance(value, torch.nn.Parameter):
            moved = torch.nn.Parameter(moved, requires_grad=value.requires_grad)
        setattr(owner, parts[-1], moved)

    # Some generated branch modules hold lifted constants that are not read
    # through an explicit get_attr node of the parent graph.
    for module in graph.modules():
        for name, value in tuple(vars(module).items()):
            if torch.is_tensor(value) and value.device != device:
                setattr(module, name, value.to(device))


def build_one(args: argparse.Namespace, model_id: str):
    common = import_voyager_common(args.voyager_root)
    device = torch.device(args.device)
    build_device = torch.device(args.build_device or args.device)
    bake_during_build = args.bake
    generator, tokenizer = common.build_generator(
        model_id=model_id,
        torch_dtype=args.torch_dtype,
        qconfig=args.qconfig,
        decode_qconfig=args.decode_qconfig,
        kivi=args.kivi,
        residual_length=args.residual_length,
        bake=bake_during_build,
        codebooks=None,
        cache_len=args.cache_len,
        device=build_device,
    )
    # Some tokenizers expose added special-token aliases beyond the model's
    # embedding table.  Qwama, for example, reports pad ID 128256 while its
    # model vocabulary has rows 0..128255.  Right-padding is discarded before
    # cache load and cannot affect logits at the last real prompt position, but
    # the embedding lookup still requires every padded ID to be in range.
    normalize_pad_token_id(generator, tokenizer)
    if build_device != device:
        # Prefill and decode share decoded weights while co-resident. Moving
        # both modules separately would duplicate those weights on the GPU.
        # Keep only decode and initialize its static cache token by token.
        generator.prefill = None
        gc.collect()

        old_buffers = {
            id(buffer): name for name, buffer in generator.decode.named_buffers()
        }
        fold_specs = [
            (
                branch,
                [
                    None
                    if arg is None
                    else (old_buffers.get(id(arg)), arg)
                    for arg in fold_args
                ],
            )
            for branch, fold_args in generator.folds
        ]
        baked_specs = [
            ((old_buffers.get(id(buffer)), buffer), state)
            for buffer, state in generator.baked_state
        ]
        move_graph_to(generator.decode, device)
        moved_orphans: dict[int, torch.Tensor] = {}

        def moved_buffer(spec: tuple[str | None, torch.Tensor]) -> torch.Tensor:
            name, old = spec
            if name is not None:
                return generator.decode.get_buffer(name)
            if id(old) not in moved_orphans:
                moved_orphans[id(old)] = old.to(device)
            return moved_orphans[id(old)]

        generator.folds = []
        for branch, names in fold_specs:
            move_graph_to(branch, device)
            generator.folds.append(
                (
                    branch,
                    [
                        None if spec is None else moved_buffer(spec)
                        for spec in names
                    ],
                )
            )
        generator.baked_state = [
            (moved_buffer(spec), state.to(device))
            for spec, state in baked_specs
        ]
        generator.device = device
        generator.replay = device.type == "cuda"
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if device.type == "cuda":
        allocated = torch.cuda.memory_allocated(device) / 2**30
        reserved = torch.cuda.memory_reserved(device) / 2**30
        print(
            f"{model_id} ready: {allocated:.2f} GiB allocated, "
            f"{reserved:.2f} GiB reserved",
            flush=True,
        )
    return common, generator, tokenizer, device


def initialize_decode_only(generator, input_ids: torch.Tensor) -> torch.Tensor:
    """Reset a decode-only generator and ingest a prompt one token at a time."""
    restored = {id(buffer) for buffer, _ in generator.baked_state}
    for buffer, state in generator.baked_state:
        buffer.copy_(state)
    for name, buffer in generator.decode.named_buffers():
        if id(buffer) in restored:
            continue
        if "key_cache" in name or "value_cache" in name:
            buffer.zero_()

    logits = None
    for position, token in enumerate(input_ids[0].tolist()):
        logits = generator.step(int(token), position)
    if logits is None:
        raise ValueError("cannot initialize a generator with an empty prompt")
    return logits


def initialize_one(generator, input_ids: torch.Tensor, seq_block: int) -> torch.Tensor:
    if generator.prefill is None:
        return initialize_decode_only(generator, input_ids)
    return initialize_generator(generator, input_ids, seq_block)


def generate_target_tokens(
    generator,
    input_ids: torch.Tensor,
    *,
    seq_block: int,
    max_new_tokens: int,
) -> torch.Tensor:
    logits = initialize_one(generator, input_ids, seq_block)
    eos_ids = normalize_eos_ids(generator)
    generated: list[int] = []
    prompt_length = int(input_ids.shape[1])
    for index in range(max_new_tokens):
        token = greedy_token(logits)
        generated.append(token)
        if token in eos_ids or index == max_new_tokens - 1:
            break
        logits = generator.step(token, prompt_length + index)
    return torch.tensor(generated, device=generator.device)


@torch.inference_mode()
def run_target(args: argparse.Namespace) -> None:
    require(args, "question_file", "answers_jsonl")
    common, target, tokenizer, device = build_one(args, args.target_model)
    questions = read_questions(
        Path(args.question_file), limit=args.limit, offset=args.offset
    )
    if not questions:
        raise ValueError("no questions selected")

    trace_path = Path(args.target_traces_jsonl)
    answer_path = Path(args.answers_jsonl)
    truncate_file(trace_path)
    truncate_file(answer_path)
    stop_strings = (
        list(args.stop_string)
        if args.stop_string is not None
        else list(DEFAULT_STOP_STRINGS)
    )
    started = time.perf_counter()
    for question in questions:
        history: list[tuple[str, str]] = []
        answers: list[str] = []
        for turn_index, user_turn in enumerate(question.turns, start=1):
            history.append(("user", user_turn))
            prompt = build_prompt(history, args.prompt_style, tokenizer)
            input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
            if input_ids.shape[1] + args.max_new_tokens > args.cache_len:
                raise ValueError(
                    f"prompt {input_ids.shape[1]} + generation "
                    f"{args.max_new_tokens} exceeds cache {args.cache_len}"
                )
            generated = generate_target_tokens(
                target,
                input_ids,
                seq_block=common.SEQ_BLOCK,
                max_new_tokens=args.max_new_tokens,
            )
            raw_answer = tokenizer.decode(generated, skip_special_tokens=True)
            answer = trim_answer(raw_answer, stop_strings)
            answers.append(answer)
            history.append(("assistant", answer))
            append_jsonl(
                trace_path,
                {
                    "question_id": question.question_id,
                    "category": question.category,
                    "turn_index": turn_index,
                    "target_model": args.target_model,
                    "target_tokenizer_size": len(tokenizer),
                    "prompt_ids": input_ids[0].cpu().tolist(),
                    "target_tokens": generated.cpu().tolist(),
                    "prompt_tokens": int(input_ids.shape[1]),
                    "generated_tokens": int(generated.shape[0]),
                    "qconfig": args.qconfig,
                    "decode_qconfig": args.decode_qconfig or args.qconfig,
                    "kivi": args.kivi,
                    "residual_length": args.residual_length if args.kivi else None,
                    "bake": args.bake,
                },
            )
            print(
                f"target {question.question_id}/{turn_index}: "
                f"prompt={input_ids.shape[1]}, generated={generated.shape[0]}",
                flush=True,
            )
            del input_ids, generated
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        append_jsonl(
            answer_path,
            {
                "question_id": question.question_id,
                "category": question.category,
                "answer": answers,
                "model_id": f"voyager-{args.qconfig}-kivi{int(args.kivi)}-{args.target_model}",
            },
        )
    print(
        json.dumps(
            {
                "phase": "target",
                "turn_count": sum(len(question.turns) for question in questions),
                "elapsed_seconds": time.perf_counter() - started,
                "seq_block": common.SEQ_BLOCK,
            },
            indent=2,
        ),
        flush=True,
    )


def append_step(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=STEP_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def replay_turn(
    assistant,
    prompt_ids: list[int],
    target_tokens: list[int],
    *,
    seq_block: int,
    draft_budget: int,
    residual_length: int | None,
    question_id: str,
    turn_index: int,
    steps_path: Path,
) -> dict[str, Any]:
    device = assistant.device
    prompt = torch.tensor([prompt_ids], device=device)
    assistant_logits = initialize_one(assistant, prompt, seq_block)
    assistant_eos = normalize_eos_ids(assistant)
    offset = 0
    logical_steps = 0
    speculative_steps = 0
    boundary_steps = 0
    accepted_total = 0

    while offset < len(target_tokens):
        prefix_len = len(prompt_ids) + offset
        remaining = len(target_tokens) - offset
        requested = min(draft_budget, max(remaining - 1, 0))
        crosses_boundary = False
        if residual_length is not None and requested:
            through_boundary = residual_length - (prefix_len % residual_length)
            if through_boundary == 1:
                crosses_boundary = True
            elif through_boundary <= requested:
                requested = through_boundary - 1

        if requested == 0 or crosses_boundary:
            appended = 1
            accepted = 0
            kind = "kivi_boundary" if crosses_boundary else "final_token"
            boundary_steps += int(crosses_boundary)
        else:
            proposals: list[int] = []
            next_logits = assistant_logits
            for index in range(requested):
                token = greedy_token(next_logits)
                proposals.append(token)
                if token in assistant_eos:
                    break
                next_logits = assistant.step(token, prefix_len + index)
            accepted = 0
            for proposed, expected in zip(
                proposals, target_tokens[offset : offset + len(proposals)]
            ):
                if proposed != expected:
                    break
                accepted += 1
            appended = min(accepted + 1, remaining)
            accepted = min(accepted, appended)
            accepted_total += accepted
            speculative_steps += 1
            kind = "speculative"

        logical_steps += 1
        append_step(
            steps_path,
            {
                "question_id": question_id,
                "turn_index": turn_index,
                "step": logical_steps,
                "kind": kind,
                "prefix_length": prefix_len,
                "requested_draft_tokens": requested if kind == "speculative" else 0,
                "accepted_draft_tokens": accepted,
                "appended_tokens": appended,
            },
        )
        offset += appended
        if offset < len(target_tokens):
            last_position = len(prompt_ids) + offset - 1
            assistant_logits = assistant.step(
                target_tokens[offset - 1], last_position
            )

    speculative_appended = len(target_tokens) - boundary_steps
    return {
        "logical_target_verifications": logical_steps,
        "speculative_steps": speculative_steps,
        "kivi_boundary_steps": boundary_steps,
        "accepted_draft_tokens": accepted_total,
        "speculative_appended_tokens": speculative_appended,
        "appended_tokens": len(target_tokens),
        "output_tokens_per_target_verification": (
            len(target_tokens) / logical_steps if logical_steps else 0.0
        ),
        "accepted_draft_tokens_per_target_verification": (
            accepted_total / logical_steps if logical_steps else 0.0
        ),
        "output_tokens_per_speculative_verification": (
            speculative_appended / speculative_steps if speculative_steps else 0.0
        ),
        "accepted_draft_tokens_per_speculative_verification": (
            accepted_total / speculative_steps if speculative_steps else 0.0
        ),
    }


@torch.inference_mode()
def run_draft(args: argparse.Namespace) -> None:
    require(
        args,
        "assistant_model",
        "summary_json",
        "steps_csv",
        "num_assistant_tokens",
    )
    common, assistant, tokenizer, _ = build_one(args, args.assistant_model)
    records = [
        json.loads(line)
        for line in Path(args.target_traces_jsonl).read_text().splitlines()
        if line.strip()
    ]
    if not records:
        raise ValueError("target trace has no turns")
    if any(record["target_model"] != args.target_model for record in records):
        raise ValueError("target trace model does not match --target-model")
    expected_vocab = records[0]["target_tokenizer_size"]
    if len(tokenizer) != expected_vocab:
        raise ValueError(
            f"target/draft tokenizer mismatch: {expected_vocab} vs {len(tokenizer)}"
        )

    steps_path = Path(args.steps_csv)
    truncate_file(steps_path)
    turns: list[dict[str, Any]] = []
    started = time.perf_counter()
    for record in records:
        stats = replay_turn(
            assistant,
            record["prompt_ids"],
            record["target_tokens"],
            seq_block=common.SEQ_BLOCK,
            draft_budget=args.num_assistant_tokens,
            residual_length=args.residual_length if args.kivi else None,
            question_id=str(record["question_id"]),
            turn_index=int(record["turn_index"]),
            steps_path=steps_path,
        )
        turn = {
            "question_id": record["question_id"],
            "category": record["category"],
            "turn_index": record["turn_index"],
            "prompt_tokens": record["prompt_tokens"],
            "generated_tokens": record["generated_tokens"],
            **stats,
        }
        turns.append(turn)
        print(
            f"draft {record['question_id']}/{record['turn_index']}: "
            f"{stats['output_tokens_per_target_verification']:.4f} tok/target, "
            f"{stats['accepted_draft_tokens_per_target_verification']:.4f} "
            "accepted/target",
            flush=True,
        )
        gc.collect()
        if assistant.device.type == "cuda":
            torch.cuda.empty_cache()

    total_names = (
        "logical_target_verifications",
        "speculative_steps",
        "kivi_boundary_steps",
        "accepted_draft_tokens",
        "speculative_appended_tokens",
        "appended_tokens",
    )
    totals = {name: sum(int(turn[name]) for turn in turns) for name in total_names}
    logical = totals["logical_target_verifications"]
    speculative = totals["speculative_steps"]
    payload = {
        "status": "complete",
        "evaluation_method": "two_process_greedy_target_trace_and_draft_replay",
        "equivalence_note": (
            "For lossless greedy SD, the target continuation determines every "
            "correction and bonus token. Replaying the quantized draft against "
            "that continuation yields the same accept/reject schedule while "
            "keeping only one compiled model resident per process."
        ),
        "target_model": args.target_model,
        "assistant_model": args.assistant_model,
        "draft_budget": args.num_assistant_tokens,
        "qconfig": args.qconfig,
        "decode_qconfig": args.decode_qconfig or args.qconfig,
        "kivi": args.kivi,
        "kivi_residual_length": args.residual_length if args.kivi else None,
        "kivi_baked": args.bake if args.kivi else False,
        "question_count": len({record["question_id"] for record in records}),
        "turn_count": len(turns),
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
        "turns": turns,
    }
    summary_path = Path(args.summary_json)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    if args.residual_length % 64:
        raise ValueError("--residual-length must be a multiple of 64")
    if args.phase == "target":
        run_target(args)
    else:
        if args.num_assistant_tokens is not None and args.num_assistant_tokens < 1:
            raise ValueError("--num-assistant-tokens must be positive")
        run_draft(args)


if __name__ == "__main__":
    main()
