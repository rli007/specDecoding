"""Replay repository lookup proposals against saved quantized target tokens.

Run from the repository root:
    python scratch/repo_review_20260907/replay_lookup_audit.py

This measures acceptance conditional on the saved sequential continuation.
It does not execute a batched target or measure hardware throughput.
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from decoders.ngram_speculative_decoder import find_prompt_lookup_draft


def main():
    output = {
        "scope": (
            "Offline deterministic lookup replay on saved quantized sequential "
            "target continuations; no batched verifier executed and no hardware "
            "timing measured. KIVI boundary guard matches current replay runner."
        ),
        "pairs": {},
    }
    source = ROOT / "run_logs/modal/quantized_standard_sd_20260907"
    summaries = sorted(source.rglob("summary.json"))
    if not summaries:
        raise FileNotFoundError(f"No quantized summaries under {source}")
    for path in summaries:
        summary = json.loads(path.read_text())
        records = [
            json.loads(line)
            for line in (path.parent / "target_traces.jsonl").read_text().splitlines()
            if line.strip()
        ]
        turns = {
            (str(record["question_id"]), int(record["turn_index"])): record
            for record in records
        }
        segments = defaultdict(Counter)
        with (path.parent / "steps.csv").open(newline="") as handle:
            for row in csv.DictReader(handle):
                record = turns[(row["question_id"], int(row["turn_index"]))]
                offset = int(row["prefix_length"]) - len(record["prompt_ids"])
                segment = "first_128" if offset < 128 else "after_128"
                segments[segment]["steps"] += 1
                segments[segment]["tokens"] += int(row["appended_tokens"])
        result = {
            "neural_tokens_per_step": summary["output_tokens_per_target_verification"],
            "neural_by_step_start": {
                key: dict(value, tokens_per_step=value["tokens"] / value["steps"])
                for key, value in segments.items()
            },
            "lookup": [],
        }
        for width in (8, 16, 32, 64, 96):
            for minimum in (3, 4):
                counts, widths = Counter(), Counter()
                for record in records:
                    prompt, target = record["prompt_ids"], record["target_tokens"]
                    residual = record["residual_length"]
                    offset = 0
                    while offset < len(target):
                        prefix = prompt + target[:offset]
                        requested = min(width, len(target) - offset - 1)
                        if residual is not None:
                            boundary = residual - len(prefix) % residual
                            requested = min(requested, boundary - 1)
                        draft, *_ = find_prompt_lookup_draft(prefix, requested, 4, minimum)
                        accepted = 0
                        for proposed, expected in zip(draft, target[offset:]):
                            if proposed != expected:
                                break
                            accepted += 1
                        appended = min(accepted + 1, len(target) - offset)
                        offset += appended
                        counts["steps"] += 1
                        counts["tokens"] += appended
                        counts["lookup_steps"] += bool(draft)
                        widths[len(draft) + 1] += 1
                assert counts["tokens"] == sum(len(r["target_tokens"]) for r in records)
                result["lookup"].append({
                    "width": width,
                    "minimum_match": minimum,
                    **counts,
                    "tokens_per_step": counts["tokens"] / counts["steps"],
                    "width_histogram": dict(sorted(widths.items())),
                })
        output["pairs"][path.parent.name] = result
        print(path.parent.name)
        for row in result["lookup"]:
            print(f"  n={row['width']:2}, m={row['minimum_match']}: {row['tokens_per_step']:.3f} tokens/step")
    destination = Path(__file__).with_name("acceptance_audit.json")
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
