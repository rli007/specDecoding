"""Produce a compact, reproducible decision report from the completed search."""

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.standard_sd_search import evaluate, policies, write_json

OUT = ROOT / "voyager_out/standard_sd_search_20260907"
NAMES = {"amd135": "AMD 135M", "jack68": "JackFram 68M", "jack160": "JackFram 160M",
         "llama1b": "Llama 3.2 1B"}
PRECISION = {"mxnf4_attn_head_int6": "Original NF4/INT6 mix",
             "mxnf4_int6": "NF4 weights / INT6 activations", "w4a16": "NF4 weights / BF16 activations"}


def records(summary, limit=None):
    rows = json.loads(Path(summary["source"]).read_text())["records"]
    if limit:
        rows = [{**r, **{k: r[k][:limit] for k in
                        ("target_tokens", "draft_argmax", "draft_confidence", "draft_margin")}}
                for r in rows]
    return rows


def brief(summary, row):
    return {"draft_key": summary["draft_key"], "qconfig": summary["qconfig"],
            "policy": row["policy"], "tokens_per_second": row["tokens_per_second"],
            "speedup": row["speedup"], "target_time_fraction": row["target_ms"] / row["total_ms"],
            "training_tps": row["training"]["tokens_per_second"],
            "heldout_tps": row["heldout"]["tokens_per_second"],
            "rollout_validated": row["policy"]["name"] in
                {v["policy"] for v in summary["validation"] if v["status"] == "passed"}}


def main():
    summaries = json.loads((OUT / "policy_search/comparison.json").read_text())
    lines = ["Standard speculative decoding search — September 7, 2026", "",
             "**Scope:** the existing Llama-2-7B and Llama-3.1-8B base targets, greedy single-chain neural speculative decoding. "
             "All rates below are **Sphinx projections**, using measured draft agreement on saved quantized target continuations. "
             "They are not measured GPU throughput or end-to-end Sphinx runs.", "",
             "**Hardware:** 32 GB/s DRAM, 1.75 MiB scratchpad, 16 banks × 32 bytes, 64×64 array, 1 GHz; "
             "the newer profiler's inherited vector width is 64. Cost context is 1024 with a static 2048-slot cache. "
             "Targets use `mxnf4_attn_head_int6`, BF16 norms/softmax and KIVI uint2 caches with 128-token residuals. "
             "Only draft precision and draft policy change.", "",
             "**Evidence:** ten completed drafter/precision configurations, 302 policies per configuration, "
             "five writing questions × two turns × 512 target tokens per configuration. "
             "Fixed lengths 1–32, confidence-selected lengths, recent-acceptance controllers, and +2/−1 controllers were screened. "
             "The target checkpoint and saved continuation stay fixed within each target. No trees, lookup, new training, or target precision changes.", "",
             "| Target | Matched current control | Best screened setting | Projected tok/s | Speedup over normal decoding | Gain over control |",
             "|---|---|---|---:|---:|---:|"]
    decisions = {}
    for target, base_key in (("llama2", "amd135"), ("llama31", "llama1b")):
        candidates = [s for s in summaries if s["target_key"] == target]
        baseline = next(s for s in candidates if s["draft_key"] == base_key
                        and s["qconfig"] == "mxnf4_attn_head_int6")
        best = max(candidates, key=lambda s: s["screen_best"]["tokens_per_second"])
        trained = max(candidates, key=lambda s: s["training_selected"]["training"]["tokens_per_second"])
        row, control = best["screen_best"], baseline["reference"]
        selected = trained["training_selected"]
        early = evaluate(records(best, 128), row["policy"], best["costs"])
        early_control = evaluate(records(baseline, 128), control["policy"], baseline["costs"])
        by_question = []
        for q in range(81, 86):
            a = sum(r["target_ms"] + r["draft_ms"] for r in row["turns"] if r["question_id"] == q)
            b = sum(r["target_ms"] + r["draft_ms"] for r in control["turns"] if r["question_id"] == q)
            by_question.append({"question_id": q, "gain_over_control": b / a - 1})
        decisions[target] = {"screen_best": brief(best, row), "training_selected": brief(trained, selected),
            "control": brief(baseline, control), "normal_tps": 1000 / best["costs"]["target_ms"]["1"],
            "screen_gain_over_control": row["tokens_per_second"] / control["tokens_per_second"] - 1,
            "heldout_gain_training_selected": selected["heldout"]["tokens_per_second"] / control["heldout"]["tokens_per_second"] - 1,
            "first_128_tps": early["tokens_per_second"], "first_128_control_tps": early_control["tokens_per_second"],
            "question_gains": by_question}
        label = "Llama-2-7B" if target == "llama2" else "Llama-3.1-8B"
        lines.append(f"| {label} | {NAMES[base_key]}, {control['policy']['name']}, {control['tokens_per_second']:.2f} tok/s | "
                     f"{NAMES[best['draft_key']]}, {PRECISION[best['qconfig']]}, `{row['policy']['name']}` | "
                     f"{row['tokens_per_second']:.2f} | {row['speedup']:.2f}× | {100 * decisions[target]['screen_gain_over_control']:+.1f}% |")
    lines += ["", "The top two 8B precision variants differ by less than 0.3%, so treat them as tied. "
              "Selecting both precision and policy on the tuning questions favors INT6 with the recent-acceptance controller listed below; "
              "that combination is the practical default for the next implementation check.", "",
              "**How to run the leading policies:**", "",
              "- 7B screen winner: JackFram 160M, NF4 weights with INT6 activations. Before each chain, use k=24 when the carried draft distribution's maximum probability is at least 0.8; otherwise k=6.",
              "- 7B policy selected without looking at held-out questions: the same drafter/precision, start k=8, add 2 after full acceptance and subtract 1 after a rejection, bounded to [4,32].",
              "- 8B screen winner: Llama 3.2 1B, start k=8, use the same +2/−1 update bounded to [2,24]. INT6 and BF16 draft activations are effectively tied.",
              "- 8B policy selected without looking at held-out questions: INT6 draft activations; initialize recent agreement to 0.5, update it as 0.75×old + 0.25×accepted/k after speculative steps, and choose k=12 if it is at least 0.8, otherwise k=4.",
              "", "All budgets are capped by remaining output and the pending-root KIVI boundary guard. State resets per turn. "
              "Confidence means the current carried draft distribution, not future target agreement. The confidence policy chooses the whole budget before drafting; per-token confidence stopping is a separate, untested controller.", "",
              "**Every completed candidate:**", "",
              "| Drafter | Draft precision | Best fixed k | Fixed tok/s | Best adaptive policy | Adaptive tok/s |",
              "|---|---|---:|---:|---|---:|"]
    for s in sorted(summaries, key=lambda s: (s["target_key"], -s["screen_best"]["tokens_per_second"])):
        fixed, adaptive = s["best_fixed"], s["screen_best"]
        lines.append(f"| {NAMES[s['draft_key']]} | {PRECISION[s['qconfig']]} | {fixed['policy']['k']} | "
                     f"{fixed['tokens_per_second']:.2f} | `{adaptive['policy']['name']}` | {adaptive['tokens_per_second']:.2f} |")
    lines += ["", "Plain `mxint4` was also attempted. Its two-token cost probe fails inside the compiler tiler with "
              "`ValueError: dtype is not a valid dtype: None`. The remote sweep was stopped once this was identified. "
              "This is a blocked compiler path, not evidence that INT4 has poor acceptance.", "",
              "**Selection and workload checks:** questions 81–83 select a policy and drafter; questions 84–85 are then evaluated without retuning. "
              "The all-five-question screen winner above uses evaluation data for selection and is consequently optimistic.", "",
              "| Target | Training-selected policy | Held-out tok/s | Held-out control tok/s | Held-out gain | Screen winner, first 128 tokens | First-128 control |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for target, d in decisions.items():
        selected, control = d["training_selected"], d["control"]
        lines.append(f"| {target} | `{selected['policy']['name']}` | {selected['heldout_tps']:.2f} | "
                     f"{control['heldout_tps']:.2f} | {100 * d['heldout_gain_training_selected']:+.1f}% | "
                     f"{d['first_128_tps']:.2f} | {d['first_128_control_tps']:.2f} |")
    lines += ["", "The first-128 result reruns each policy with generation truncated to 128 tokens, including its terminal budget cap. "
              "The saved base-model continuations are often repetitive; the full 512-token results do not establish performance on natural, diverse continuations. "
              "In particular, the 8B held-out gain is much smaller than the best all-five-question screen gain.", "",
              "**Cost accounting and verification:**", "",
              "- A target verification prices N=k+1 positions: the pending committed token plus k guesses. The initial prompt prefill is excluded.",
              "- The first draft guess uses carried logits. Remaining guesses require k−1 single-token forwards. Rejection costs one correction forward; full acceptance requires processing the last guess plus the bonus token. A two-position catch-up is priced explicitly, or as two single-token calls across a residual boundary.",
              "- Token rate is total committed tokens divided by total modeled target and draft time. It is not an average of per-turn rates. No free assistant maintenance or future-target budget oracle is used.",
              "- Native compiler graphs use the acceptance runner's quantization definitions and signed FP8 KIVI scale parameters. The compiler is pinned to `67a0e907f02c8af29ec4061187e786fb89b97d23`; its relevant acceptance/quantization files are unchanged from the saved target traces' `4439baa` revision.",
              "- Target N={1,2,5,9,13,17,25,33}, additional leading widths, and each drafter N={1,2} have direct local compiler probes. Other widths use linear interpolation. One- and two-layer probes agree at target N=1 and N=17 within 0.11%; this is a consistency check, not full-model hardware validation.",
              "- The 7B cost probes use seeded random weights with the exact target architecture because its checkpoint is cached remotely. Dense schedule shapes drive the estimate; these probes do not measure target output quality. Other probes use cached checkpoint weights.",
              "- Five no-download tests check replay against autoregressive proposals, BF16 tie ordering, cache-boundary safety, and correction/bonus accounting. A real BF16 argmax/tie bug in the first collector was fixed; older uncorrected smoke data is rejected by the analyzer.",
              "- GPU rollout checks compare accepted prefixes and adaptive budget decisions against the agreement replay. The separate tables record which policies were actually checked.", "",
              "**Remaining crucial assumptions and next directions, in order:**", "",
              "1. Execute the actual quantized target block verifier and two-token draft catch-up, comparing logits/argmax and committed cache against single-token execution, especially near residual folds. This search executes the draft autoregressively against a saved sequential target. It does not prove that the deployed N>1 target or draft catch-up produces identical numerical results. Whole-request throughput also needs prefill, cache fold/commit, controller, and transfer costs.",
              "2. Use the 7B INT6-activation 160M drafter as the next default candidate. Its original precision was inferior to AMD; changing activation precision reverses that ranking. Selecting a drafter by parameter count or by one fixed precision would miss this result.",
              "3. For 8B, cut wasted sequential draft work. Fixed k=12 is too long for difficult prefixes in this workload; adaptive lengths produce the major gain. Test per-token confidence stopping next, using actual wrong-path rollouts to price every generated guess. A pre-step confidence table alone cannot recover those costs after the first wrong guess.",
              "4. Collect additional held-out target continuations before claiming a general winner. The two-question held-out result gives little evidence for a durable 8B gain. Keep early-output and full-output rates separate.",
              "5. Optimize the remaining cost shares shown in `recommendations.json`: target verification dominates the 7B candidate; the 1B sequential drafter remains a large part of 8B time. A smaller quantization-aware distilled 8B drafter is a longer-term standard-SD direction, but no training result is claimed here.", "",
              "**Artifacts and reproduction:**", "",
              "- [Policy rankings and source cost bundles](../voyager_out/standard_sd_search_20260907/policy_search/)",
              "- [Compact recommendations and checks](../voyager_out/standard_sd_search_20260907/recommendations.json)",
              "- [Collector, policy definitions, and rollout validator](../tools/standard_sd_search.py)",
              "- [Pinned native cost profiler](../tools/profile_standard_sd_cost.py) and [resumable cost sweep](../tools/run_standard_sd_cost_sweep.py)",
              "- [Modal runner](../scripts/run_standard_sd_search_on_modal.py): code-only uploads; model cache and target traces already on the existing Modal volumes.", "",
              "Run `python tools/summarize_standard_sd_search.py` then `python tools/report_standard_sd_search.py`. "
              "Run `python -m unittest tools.test_standard_sd_search -v` for local correctness checks. "
              "Raw agreement/validation files are under gitignored `run_logs/standard_sd_search_20260907/` and the existing "
              "`specdecoding-results` Modal volume's `standard_sd_search_20260907/` directory. Preserve those files to reproduce acceptance. "
              "The frozen compiler snapshot is ignored; recreate it from the pinned commit if needed.", "",
              "GPU spending is tracked separately in [spend.json](../voyager_out/standard_sd_search_20260907/spend.json). Resource estimates use [Modal's published rates](https://modal.com/pricing), "
              "not an invoice; stopped jobs, startup and image build may add charges. Cost compilation and all 3,020-policy screening evaluations run locally.", ""]
    decisions["scope"] = "Projected steady-state decode on five writing questions; target block numerical equivalence unvalidated"
    decisions["configurations"] = len(summaries)
    decisions["policies_per_configuration"] = len(policies())
    decisions["validation"] = [{"draft": s["draft_key"], "qconfig": s["qconfig"], "checks": s["validation"]} for s in summaries]
    write_json(OUT / "recommendations.json", decisions)
    sources = [ROOT / "tools" / name for name in ("standard_sd_search.py", "profile_standard_sd_cost.py",
        "run_standard_sd_cost_sweep.py", "summarize_standard_sd_search.py", "report_standard_sd_search.py", "account_standard_sd_spend.py", "test_standard_sd_search.py")]
    sources += [ROOT / "scripts/run_standard_sd_search_on_modal.py"]
    sources += [Path(s["source"]) for s in summaries]
    sources += sorted(OUT.glob("costs*/**/summary.json"))
    write_json(OUT / "manifest.json", {"compiler_commit": "67a0e907f02c8af29ec4061187e786fb89b97d23",
        "files": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}})
    report = ROOT / "docs/standard_sd_search_results_2026-09-07.md"
    report.write_text("\n".join(lines))
    print(report)
    for target in ("llama2", "llama31"):
        print(target, json.dumps(decisions[target]["screen_best"]))


if __name__ == "__main__":
    main()
