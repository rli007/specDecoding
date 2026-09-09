"""Assemble matched cost bundles and rank the standard-SD policy campaign."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.standard_sd_search import evaluate, policies, write_json

DRAFT_KEYS = {"amd/AMD-Llama-135m": "amd135", "JackFram/llama-68m": "jack68",
              "JackFram/llama-160m": "jack160", "meta-llama/Llama-3.2-1B": "llama1b",
              "turboderp/Qwama-0.5B-Instruct": "qwama"}


def anchors(folder):
    output, paths = {}, []
    for path in sorted(folder.glob("N*/summary.json")):
        data = json.loads(path.read_text())
        output[str(data["tokens"])] = data["extrapolated_full_model_ms"]
        paths.append(str(path))
    return output, paths


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agreement-root", type=Path, default=ROOT / "run_logs/standard_sd_search_20260907/results")
    parser.add_argument("--validation-root", type=Path, default=ROOT / "run_logs/standard_sd_search_20260907/separate_checks")
    parser.add_argument("--output", type=Path, default=ROOT / "voyager_out/standard_sd_search_20260907/policy_search")
    args = parser.parse_args()
    costs_root = ROOT / "voyager_out/standard_sd_search_20260907"
    summaries = []
    candidates = []
    for source_path in sorted(args.agreement_root.rglob("agreement.json")):
        source = json.loads(source_path.read_text())
        if (source.get("status") != "complete" or len(source.get("records", [])) != 10
                or source.get("prediction_rule") != "torch_argmax_first_index"):
            continue
        question_ids = {int(record["question_id"]) for record in source["records"]}
        if not question_ids <= {81, 82, 83, 84, 85}:
            continue
        candidates.append((source_path, source))
    preferred = {}
    for source_path, source in candidates:
        identity = (source["draft_model"], source["draft_qconfig"])
        quantized = source.get("acceptance_runtime", "quantized_generator") == "quantized_generator"
        current = preferred.get(identity)
        if current is None or quantized > current[0]:
            preferred[identity] = (quantized, source_path, source)
    for _, source_path, source in sorted(preferred.values(), key=lambda row: str(row[1])):
        for record in source["records"]:
            if (record["target_qconfig"] != "mxnf4_attn_head_int6"
                    or not record["kivi"] or record["target_residual_length"] != 128):
                raise ValueError(f"Unexpected target numerical settings in {source_path}")
        validation = {row["policy"]: row for row in source.get("validation", [])}
        validation_sources = []
        for extra_path in args.validation_root.rglob("agreement.json"):
            extra = json.loads(extra_path.read_text())
            match_fields = ("draft_model", "draft_qconfig", "draft_kivi", "draft_revision",
                            "target_trace_sha256", "prediction_rule")
            if all(extra.get(field) == source.get(field) for field in match_fields):
                validation.update({row["policy"]: row for row in extra.get("validation", [])})
                validation_sources.append(str(extra_path))
        key = DRAFT_KEYS[source["draft_model"]]
        target = "llama31" if key in {"llama1b", "qwama"} else "llama2"
        qconfig = source["draft_qconfig"]
        draft_folder = "costs" if qconfig == "mxnf4_attn_head_int6" else f"costs_{qconfig}"
        target_costs, target_sources = anchors(costs_root / "costs" / target)
        draft_costs, draft_sources = anchors(costs_root / draft_folder / key)
        if not {"1", "33"} <= target_costs.keys() or not {"1", "2"} <= draft_costs.keys():
            print("SKIP missing costs", key, qconfig, flush=True)
            continue
        costs = {"target_ms": target_costs, "draft_ms": draft_costs,
                 "target_sources": target_sources, "draft_sources": draft_sources,
                 "hardware": "32 GB/s, 1.75 MiB, 16 banks x 32 B, 64x64, inherited vector width 64, 1 GHz",
                 "numerics": "NF4 target with INT6 attention/head input, BF16 norm/softmax, KIVI uint2 signed FP8 parameters",
                 "context": 1024, "cache_slots": 2048,
                 "extrapolation": "One-layer decoder span extrapolated to full model; direct shape anchors, linear interpolation between anchors"}
        train = [r for r in source["records"] if int(r["question_id"]) in (81, 82, 83)]
        heldout = [r for r in source["records"] if int(r["question_id"]) in (84, 85)]
        rows = []
        for policy in policies():
            row = evaluate(source["records"], policy, costs)
            row["training"] = evaluate(train, policy, costs)
            row["heldout"] = evaluate(heldout, policy, costs)
            rows.append(row)
        rows.sort(key=lambda r: r["tokens_per_second"], reverse=True)
        train_winner = max(rows, key=lambda r: r["training"]["tokens_per_second"])
        fixed = max((r for r in rows if r["policy"]["kind"] == "fixed"), key=lambda r: r["tokens_per_second"])
        baseline_k = 10 if key == "qwama" else (12 if key == "llama1b" else 14)
        reference = next(r for r in rows if r["policy"]["name"] == f"fixed_k{baseline_k}")
        families = {kind: next(row for row in rows if row["policy"]["kind"] == kind)
                    for kind in ("fixed", "confidence", "recent", "heuristic")}
        summary = {"draft_key": key, "target_key": target, "draft_model": source["draft_model"],
                   "qconfig": qconfig, "source": str(source_path),
                   "acceptance_runtime": source.get("acceptance_runtime", "quantized_generator"),
                   "validation": list(validation.values()), "validation_sources": validation_sources, "costs": costs,
                   "screen_best": rows[0], "best_fixed": fixed, "training_selected": train_winner,
                   "reference": reference, "families": families,
                   "note": "Screen best uses all five questions. Training-selected policy uses questions 81–83 only; 84–85 are held out for within-drafter policy selection."}
        tag = f"{key}_{qconfig}"
        write_json(args.output / tag / "costs.json", costs)
        write_json(args.output / tag / "all_policies.json", rows)
        write_json(args.output / tag / "summary.json", summary)
        summaries.append(summary)
        print(tag, "BEST", rows[0]["policy"]["name"], round(rows[0]["tokens_per_second"], 3),
              "FIXED", fixed["policy"]["name"], round(fixed["tokens_per_second"], 3),
              "TRAIN SELECTED", train_winner["policy"]["name"], flush=True)
    write_json(args.output / "comparison.json", summaries)


if __name__ == "__main__":
    main()
