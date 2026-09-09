"""Collect reusable draft agreement, then search conventional single-chain SD.

At a committed target prefix, teacher-forced draft argmax agreement determines
the accepted prefix of any greedy draft chain by induction. Fixed budgets and
budgets selected BEFORE drafting can therefore be screened with one draft pass
over the target continuation. A policy never sees future agreement when choosing
its budget. Finalists are checked with actual autoregressive draft rollouts.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def cap_budget(requested, prefix_length, remaining, residual=128):
    """Target verify inputs are [pending last committed token, k guesses].

    Only the pending committed token may finish a residual chunk. Unverified
    guesses must not trigger an irreversible fold. Thus two normal steps can
    be required around a chunk boundary; accepted tokens are never discarded.
    """
    cap = max(0, remaining - 1)
    if residual:
        slots = residual - ((prefix_length - 1) % residual)
        cap = min(cap, max(0, slots - 2))
    return min(int(requested), cap)


def choose_budget(policy, confidence, state):
    kind = policy["kind"]
    if kind == "fixed":
        return policy["k"]
    if kind == "confidence":
        return policy["high"] if confidence >= policy["threshold"] else policy["low"]
    if kind == "heuristic":
        return state["budget"]
    if kind == "recent":
        return policy["high"] if state["agreement"] >= policy["threshold"] else policy["low"]
    raise ValueError(kind)


def update_state(policy, state, k, accepted):
    if k:
        state["agreement"] = 0.75 * state["agreement"] + 0.25 * accepted / k
        if policy["kind"] == "heuristic":
            delta = 2 if accepted == k else -1
            state["budget"] = max(policy["low"], min(policy["high"], state["budget"] + delta))


def simulate_turn(record, policy):
    target, predictions = record["target_tokens"], record["draft_argmax"]
    state = {"budget": policy.get("initial", 8), "agreement": 0.5}
    offset, rows = 0, []
    residual = record.get("target_residual_length", 128)
    while offset < len(target):
        prefix = len(record["prompt_ids"]) + offset
        proposed = choose_budget(policy, record["draft_confidence"][offset], state)
        k = cap_budget(proposed, prefix, len(target) - offset, residual)
        accepted = 0
        while accepted < k and predictions[offset + accepted] == target[offset + accepted]:
            accepted += 1
        appended = accepted + 1
        final = offset + appended >= len(target)
        # Draft first token comes from carried logits. Generate the remaining
        # k-1 guesses, then process correction, or last guess + bonus, to carry
        # logits into the next step. Initial prompt prefill is excluded.
        decode_calls = max(0, k - 1)
        catchup_width = 0 if final else (2 if k and accepted == k else 1)
        # A two-token catch-up crossing a fold boundary must run sequentially.
        sequential_catchup = bool(
            catchup_width == 2 and record.get("draft_residual_length")
            and (prefix + accepted - 1) % record["draft_residual_length"]
            == record["draft_residual_length"] - 1
        )
        rows.append({
            "offset": offset, "prefix_length": prefix, "requested": proposed,
            "k": k, "accepted": accepted, "appended": appended,
            "target_positions": k + 1, "draft_decode_calls": decode_calls,
            "draft_catchup_width": catchup_width,
            "sequential_catchup": sequential_catchup,
        })
        update_state(policy, state, k, accepted)
        offset += appended
    return rows


def policies():
    result = [{"name": f"fixed_k{k}", "kind": "fixed", "k": k} for k in range(1, 33)]
    for high in (8, 12, 16, 24, 32):
        for threshold in (0.4, 0.6, 0.8, 0.9, 0.95):
            result.append({"name": f"confidence_0_{high}_{threshold}", "kind": "confidence",
                           "low": 0, "high": high, "threshold": threshold})
    for low in (1, 2, 4, 6, 8):
        for high in (8, 12, 16, 24, 32):
            if low >= high:
                continue
            for threshold in (0.4, 0.6, 0.8, 0.9, 0.95):
                for kind in ("confidence", "recent"):
                    result.append({"name": f"{kind}_{low}_{high}_{threshold}", "kind": kind,
                                   "low": low, "high": high, "threshold": threshold})
    for low, high in ((1, 16), (2, 24), (4, 16), (4, 32), (8, 24)):
        result.append({"name": f"heuristic_{low}_{high}", "kind": "heuristic",
                       "initial": 8, "low": low, "high": high})
    return result


def interpolate(width, anchors):
    anchors = {int(k): float(v) for k, v in anchors.items()}
    if width in anchors:
        return anchors[width]
    lower = max(k for k in anchors if k < width)
    upper = min(k for k in anchors if k > width)
    return anchors[lower] + (anchors[upper] - anchors[lower]) * (width - lower) / (upper - lower)


def evaluate(records, policy, costs=None):
    target_widths, catchup_widths = Counter(), Counter()
    tokens, steps, draft_calls, target_ms, draft_ms = 0, 0, 0, 0.0, 0.0
    turns = []
    for record in records:
        rows = simulate_turn(record, policy)
        turn_target, turn_draft = 0.0, 0.0
        for row in rows:
            target_widths[row["target_positions"]] += 1
            calls = row["draft_decode_calls"]
            width = row["draft_catchup_width"]
            if row["sequential_catchup"]:
                calls += 2
                width = 0
            draft_calls += calls
            if width:
                catchup_widths[width] += 1
            if costs:
                turn_target += interpolate(row["target_positions"], costs["target_ms"])
                turn_draft += calls * float(costs["draft_ms"]["1"])
                if width:
                    turn_draft += interpolate(width, costs["draft_ms"])
        count = sum(row["appended"] for row in rows)
        assert count == len(record["target_tokens"])
        tokens += count
        steps += len(rows)
        target_ms += turn_target
        draft_ms += turn_draft
        turns.append({"question_id": record["question_id"], "turn_index": record["turn_index"],
                      "tokens": count, "steps": len(rows), "target_ms": turn_target,
                      "draft_ms": turn_draft})
    result = {"policy": policy, "tokens": tokens, "steps": steps,
              "tokens_per_step": tokens / steps, "draft_decode_calls": draft_calls,
              "target_width_histogram": dict(sorted(target_widths.items())),
              "draft_catchup_histogram": dict(sorted(catchup_widths.items())), "turns": turns}
    if costs:
        total_ms = target_ms + draft_ms
        result.update(target_ms=target_ms, draft_ms=draft_ms, total_ms=total_ms,
                      tokens_per_second=1000 * tokens / total_ms,
                      speedup=tokens * float(costs["target_ms"]["1"]) / total_ms)
    return result


def generator_args(args):
    return argparse.Namespace(
        voyager_root=args.voyager_root, device=args.device, build_device=args.build_device,
        qconfig=args.qconfig, decode_qconfig=None, torch_dtype="bfloat16",
        kivi=args.kivi, bake=True, residual_length=128, cache_len=2048,
    )


def draft_logit_statistics(logits):
    scores = logits.float().reshape(-1)
    top = scores.topk(2).values
    # topk's tie order is not argmax's first-index tie order. BF16 ties are
    # common enough to change accepted-prefix lengths materially.
    prediction = int(scores.argmax().item())
    confidence = float((top[0] - scores.logsumexp(0)).exp().item())
    margin = float((top[0] - top[1]).item())
    return prediction, confidence, margin


def collect(args):
    import torch
    import transformers
    from tools.run_quantized_sd_two_phase import build_one, initialize_one
    torch.set_num_threads(args.threads)
    raw = args.target_traces.read_bytes()
    records = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if args.turn_limit:
        records = records[:args.turn_limit]
    start = time.monotonic()
    common, draft, tokenizer, device = build_one(generator_args(args), args.draft_model)
    draft_config = transformers.AutoConfig.from_pretrained(args.draft_model)
    draft_revision = draft_config._commit_hash
    build_seconds = time.monotonic() - start
    result = []
    snapshots = {}
    cache_buffers = {name: buffer for name, buffer in draft.decode.named_buffers() if "cache" in name}
    with torch.inference_mode():
        for record in records:
            target_vocab_size = int(record["target_tokenizer_size"])
            if int(draft_config.vocab_size) != target_vocab_size:
                raise ValueError("Incompatible model vocabulary size")
            observed_ids = record["prompt_ids"] + record["target_tokens"]
            if observed_ids and not all(0 <= int(token) < target_vocab_size for token in observed_ids):
                raise ValueError("Target trace contains an out-of-range token ID")
            prompt = torch.tensor([record["prompt_ids"]], device=device)
            logits = initialize_one(draft, prompt, common.SEQ_BLOCK)
            predictions, confidence, margin = [], [], []
            for offset, token in enumerate(record["target_tokens"]):
                predicted, probability, gap = draft_logit_statistics(logits)
                predictions.append(predicted)
                confidence.append(probability)
                margin.append(gap)
                if offset + 1 < len(record["target_tokens"]):
                    position = len(record["prompt_ids"]) + offset
                    logits = draft.step(token, position)
                    if args.debug_cache and position % 128 == 127:
                        snapshots[(record["question_id"], record["turn_index"], position)] = {
                            name: value.clone() for name, value in cache_buffers.items()
                        }
            result.append({
                **record, "target_qconfig": record["qconfig"],
                "target_residual_length": record["residual_length"],
                "draft_residual_length": draft.residual_length,
                "draft_argmax": predictions, "draft_confidence": confidence,
                "draft_margin": margin,
            })
            payload = {
                "status": "complete" if len(result) == len(records) else "running",
                "draft_model": args.draft_model, "draft_qconfig": args.qconfig,
                "draft_kivi": args.kivi, "target_trace_sha256": hashlib.sha256(raw).hexdigest(),
                "prediction_rule": "torch_argmax_first_index",
                "target_trace_source": str(args.target_traces),
                "voyager_commit": args.voyager_commit,
                "draft_revision": draft_revision,
                "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
                "build_seconds": build_seconds, "total_seconds": time.monotonic() - start,
                "records": result,
            }
            write_json(args.output, payload)
            print(f"agreement {record['question_id']}/{record['turn_index']}: "
                  f"{sum(a == b for a, b in zip(predictions, record['target_tokens']))}/{len(predictions)} matches; "
                  f"elapsed={time.monotonic() - start:.1f}s", flush=True)
    if args.validate:
        validation = validate_rollouts(draft, common, result, args.validate, snapshots)
        payload["validation"] = validation
        payload["total_seconds"] = time.monotonic() - start
        write_json(args.output, payload)


def collect_raw(args):
    """Collect BF16 teacher-forced agreement for an unsupported quantized runtime.

    The resulting policies may be priced with ``args.qconfig``, but the payload
    records that acceptance itself came from the unquantized checkpoint.
    """
    import torch
    import transformers

    torch.set_num_threads(args.threads)
    raw = args.target_traces.read_bytes()
    records = [json.loads(line) for line in raw.decode().splitlines() if line.strip()]
    if args.turn_limit:
        records = records[: args.turn_limit]
    device = torch.device(args.device)
    config = transformers.AutoConfig.from_pretrained(args.draft_model)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.draft_model,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval().to(device)
    started = time.monotonic()
    result = []
    with torch.inference_mode():
        for record in records:
            target_vocab_size = int(record["target_tokenizer_size"])
            if int(config.vocab_size) != target_vocab_size:
                raise ValueError("Incompatible model vocabulary size")
            sequence = record["prompt_ids"] + record["target_tokens"][:-1]
            if sequence and not all(0 <= int(token) < target_vocab_size for token in sequence):
                raise ValueError("Target trace contains an out-of-range token ID")
            input_ids = torch.tensor([sequence], device=device)
            scores = model(input_ids=input_ids, use_cache=False).logits[
                0, len(record["prompt_ids"]) - 1 :
            ].float()
            top = scores.topk(2, dim=-1).values
            predictions = scores.argmax(dim=-1).tolist()
            confidence = (top[:, 0] - scores.logsumexp(dim=-1)).exp().tolist()
            margins = (top[:, 0] - top[:, 1]).tolist()
            result.append(
                {
                    **record,
                    "target_qconfig": record["qconfig"],
                    "target_residual_length": record["residual_length"],
                    "draft_residual_length": 128,
                    "draft_argmax": predictions,
                    "draft_confidence": confidence,
                    "draft_margin": margins,
                }
            )
            payload = {
                "status": "complete" if len(result) == len(records) else "running",
                "draft_model": args.draft_model,
                "draft_qconfig": args.qconfig,
                "draft_kivi": args.kivi,
                "acceptance_runtime": "raw_bf16_teacher_forced",
                "target_trace_sha256": hashlib.sha256(raw).hexdigest(),
                "prediction_rule": "torch_argmax_first_index",
                "target_trace_source": str(args.target_traces),
                "voyager_commit": args.voyager_commit,
                "draft_revision": config._commit_hash,
                "collector_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "versions": {"torch": torch.__version__, "transformers": transformers.__version__},
                "total_seconds": time.monotonic() - started,
                "records": result,
            }
            write_json(args.output, payload)
            print(
                f"raw agreement {record['question_id']}/{record['turn_index']}: "
                f"{sum(a == b for a, b in zip(predictions, record['target_tokens']))}/"
                f"{len(predictions)} matches",
                flush=True,
            )


def validate_rollouts(draft, common, records, policy_names, snapshots=None):
    import torch
    from tools.run_quantized_sd_two_phase import initialize_one
    selected = {p["name"]: p for p in policies()}
    output = []
    def step_checked(token, position, record):
        result = draft.step(token, position)
        key = (record["question_id"], record["turn_index"], position)
        if snapshots and key in snapshots:
            differences = []
            for name, expected in snapshots[key].items():
                actual = draft.decode.get_buffer(name)
                unequal = (actual != expected) & ~(actual.isnan() & expected.isnan())
                if unequal.any():
                    differences.append({"buffer": name, "different_values": int(unequal.sum().item()),
                                        "max_abs_diff": float((actual.float() - expected.float()).abs().max().item())})
            print("CACHE_BOUNDARY " + json.dumps({"key": key, "differences": differences[:12]}), flush=True)
        return result
    with torch.inference_mode():
        for name in policy_names.split(","):
            policy = selected[name]
            checks = 0
            for record in records:
                logits = initialize_one(draft, torch.tensor([record["prompt_ids"]], device=draft.device), common.SEQ_BLOCK)
                rows = simulate_turn(record, policy)
                state = {"budget": policy.get("initial", 8), "agreement": 0.5}
                for row in rows:
                    offset, prefix, k = row["offset"], row["prefix_length"], row["k"]
                    actual_confidence = draft_logit_statistics(logits)[1]
                    requested = choose_budget(policy, actual_confidence, state)
                    actual_k = cap_budget(requested, prefix, len(record["target_tokens"]) - offset,
                                          record.get("target_residual_length", 128))
                    if actual_k != k:
                        raise AssertionError(f"Policy budget mismatch: {name}, offset={offset}, "
                                             f"rollout={actual_k}, table={k}")
                    proposal = []
                    for i in range(k):
                        token = int(logits.argmax().item())
                        proposal.append(token)
                        if i + 1 < k:
                            logits = step_checked(token, prefix + i, record)
                    accepted = 0
                    for guessed, target in zip(proposal, record["target_tokens"][offset:]):
                        if guessed != target:
                            break
                        accepted += 1
                    if accepted != row["accepted"]:
                        raise AssertionError(f"Replay mismatch: {name}, q={record['question_id']}, "
                                             f"turn={record['turn_index']}, offset={offset}: "
                                             f"rollout={accepted}, table={row['accepted']}; "
                                             f"proposals={proposal}; "
                                             f"teacher={record['draft_argmax'][offset:offset+k]}; "
                                             f"target={record['target_tokens'][offset:offset+k]}; "
                                             f"margin={record['draft_margin'][offset:offset+k]}")
                    checks += 1
                    update_state(policy, state, k, accepted)
                    if offset + accepted + 1 < len(record["target_tokens"]):
                        if k and accepted == k:
                            step_checked(proposal[-1], prefix + k - 1, record)
                        logits = step_checked(record["target_tokens"][offset + accepted], prefix + accepted, record)
                print(f"validated {name} {record['question_id']}/{record['turn_index']}", flush=True)
            output.append({"policy": name, "matched_steps": checks, "status": "passed"})
    return output


def validate_existing(args):
    import torch
    from tools.run_quantized_sd_two_phase import build_one
    payload = json.loads(args.agreement.read_text())
    if payload.get("prediction_rule") != "torch_argmax_first_index":
        raise ValueError("Recollect agreement with corrected argmax tie order")
    if (payload["draft_model"] != args.draft_model
            or payload["draft_qconfig"] != args.qconfig
            or payload["draft_kivi"] != args.kivi):
        raise ValueError("Validation model settings differ from agreement settings")
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    common, draft, _, _ = build_one(generator_args(args), args.draft_model)
    checked = validate_rollouts(draft, common, payload["records"], args.validate)
    merged = {row["policy"]: row for row in payload.get("validation", [])}
    merged.update({row["policy"]: row for row in checked})
    payload["validation"] = list(merged.values())
    payload.setdefault("validation_runs", []).append({
        "policies": args.validate, "seconds": time.monotonic() - started,
        "validator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    })
    write_json(args.output, payload)


def analyze(args):
    source = json.loads(args.agreement.read_text())
    if source.get("prediction_rule") != "torch_argmax_first_index":
        raise ValueError("Agreement source predates the argmax tie-order correction; recollect it")
    costs = json.loads(args.costs.read_text()) if args.costs else None
    records = source["records"]
    train = [r for r in records if int(r["question_id"]) in (81, 82, 83)]
    heldout = [r for r in records if int(r["question_id"]) not in (81, 82, 83)]
    results = []
    for policy in policies():
        entry = evaluate(records, policy, costs)
        if train and heldout:
            entry["training"] = evaluate(train, policy, costs)
            entry["heldout"] = evaluate(heldout, policy, costs)
        results.append(entry)
    metric = "tokens_per_second" if costs else "tokens_per_step"
    ranked = sorted(results, key=lambda r: r[metric], reverse=True)
    has_selection_split = bool(train and heldout)
    selected = (max(results, key=lambda r: r["training"][metric])
                if has_selection_split else None)
    payload = {"source": str(args.agreement), "draft_model": source["draft_model"],
               "draft_qconfig": source["draft_qconfig"], "costs": costs,
               "acceptance_runtime": source.get("acceptance_runtime", "quantized_generator"),
               "policy_count": len(results), "training_selected": selected,
               "selection_mode": ("questions_81_83_training_remainder_heldout"
                                  if has_selection_split
                                  else "evaluation_only_no_training_questions"),
               "results": ranked,
               "scope": "Greedy single neural draft chain. Teacher-forced acceptance; no target block execution. "
                        "Pending-root boundary guard and explicit draft catch-up cost. No lookup or tree."}
    write_json(args.output, payload)
    for row in ranked[:12]:
        print(row["policy"]["name"], f"{row[metric]:.4f}", metric, flush=True)
    if selected is not None:
        print("TRAINING SELECTED", selected["policy"]["name"], flush=True)
    else:
        print("EVALUATION ONLY: no policy selected on this question set", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "collect_raw", "validate", "analyze"))
    parser.add_argument("--target-traces", type=Path)
    parser.add_argument("--draft-model")
    parser.add_argument("--qconfig", default="mxnf4_attn_head_int6")
    parser.add_argument("--kivi", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--build-device", default=None)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--turn-limit", type=int, default=0)
    parser.add_argument("--validate", default=None)
    parser.add_argument("--debug-cache", action="store_true")
    parser.add_argument("--voyager-root", type=Path, default=ROOT / "scratch/standard_sd_search_20260907/voyager-compiler")
    parser.add_argument("--voyager-commit", default="67a0e907f02c8af29ec4061187e786fb89b97d23")
    parser.add_argument("--agreement", type=Path)
    parser.add_argument("--costs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.phase in {"collect", "collect_raw"}:
        if not args.target_traces or not args.draft_model:
            parser.error(f"{args.phase} requires --target-traces and --draft-model")
        (collect_raw if args.phase == "collect_raw" else collect)(args)
    elif args.phase == "validate":
        if not args.agreement or not args.draft_model or not args.validate:
            parser.error("validate requires --agreement, --draft-model and --validate")
        validate_existing(args)
    else:
        if not args.agreement:
            parser.error("analyze requires --agreement")
        analyze(args)


if __name__ == "__main__":
    main()
