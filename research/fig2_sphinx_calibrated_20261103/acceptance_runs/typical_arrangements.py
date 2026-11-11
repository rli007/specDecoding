"""Rank EAGLE-3 tree arrangements under typical acceptance: tokens per round
and modelled throughput on each compiled hardware line.

    python -B research/fig2_sphinx_calibrated_20261103/acceptance_runs/typical_arrangements.py \
        --stages run_logs/eagle3_search_20261103/typsweep_1 ... --out research/.../out_typical

Acceptance: live BF16 runs of ``tools/eagle3_search.py`` (``--typical`` or
greedy), one JSON per tree shape (nodes N incl. root, depth D, top-K).
Cost: compiled Sphinx costs at 64 GB/s from ``runs/`` and ``runs_typical/``:
    round_ms = target(N) + D * frontier(K) + carry
(one carry pass plus exactly D frontier passes of width K; reviewed against
``topK_genrate`` 2026-11-10).  ``target`` is taken at compiled N; only the three K=1 chains are
interpolated linearly (N=10, 12 inside the flat 8..16 span; on the 64x128 /
64x256 arrays, which have no N=8 compile, N=8, 10, 12 inside the flat 1..16
span).  A line with no width-1 frontier compile (BF16, INT8) charges chains
the width-4 pass, so chains are over-priced there.  ``frontier`` uses the compiled width at or above K on that line's
array (1, 4, 6, 10 where compiled); ``carry`` is the compiled width-4 pass
(under 0.1 ms sensitive to width).  The NF4 iso-area lines use drafter costs
compiled on the same array (``runs_typical/*_c128`` / ``_c256``); a line
without its own drafter borrows the 64x64 one and says so.
Acceptance is measured on BF16 and applied unchanged to every hardware line
(quantised targets accept about 5-7% fewer tokens under greedy; see README),
so per-line rankings differ only through cost.

Statistics: pooled tokens per round (sum of tokens / sum of rounds), with a
95% percentile bootstrap over questions.  Shapes are compared by a PAIRED
bootstrap (questions resampled jointly) of each shape's throughput ratio to
the best shape on that line; a shape whose interval reaches 1.0 is tied with
the best ("plateau").  With 48 questions two typical shapes must differ by
several percent to separate: read the plateau, not the top row.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
VARIANT = re.compile(r"_c(\d+)$")
# name -> (target precision, array variant, drafter precision)
LINES = {
    "BF16 64x64": ("bf16", "", "bf16"),
    "INT8 64x64": ("int8", "", "int8"),
    "NF4 64x64": ("nf4", "", "nf4"),
    "INT8 64x128": ("int8", "_c128", "int8"),
    "NF4 64x128": ("nf4", "_c128", "nf4"),
    "NF4 64x256": ("nf4", "_c256", "nf4"),
}
DRAWS = 2000


def load_costs(dirs):
    target, frontier, carry = {}, {}, {}
    for runs in dirs:
        if not runs.exists():
            continue
        for d in sorted(runs.iterdir()):
            s = d / "summary.json"
            if not s.exists() or d.name.endswith("f"):          # *_c128f: feed-scaled variants, not used
                continue
            js = json.loads(s.read_text())
            if js.get("status") != "complete":
                continue
            hw = js.get("hardware", {})
            if float(hw.get("dram_bandwidth", 64.0)) != 64.0 or js.get("probe_layers", 1) != 1:
                continue
            m = VARIANT.search(d.name)
            key = (js["precision"], m.group(0) if m else "")
            ms = js.get("extrapolated_full_model_ms", js["latency_ms"])
            if js["kind"] == "target":
                target.setdefault(key, {})[js["tokens"]] = ms
            elif js["kind"] == "eagle3_frontier":
                frontier.setdefault(key, {})[js["tokens"]] = ms
            elif js["kind"] == "eagle3_carry":
                carry[key] = ms
    return target, frontier, carry


def interp(table, n):
    if n in table:
        return table[n]
    lo, hi = max(k for k in table if k < n), min(k for k in table if k > n)
    return table[lo] + (table[hi] - table[lo]) * (n - lo) / (hi - lo)


def frontier_ms(table, k):
    at = [w for w in sorted(table) if w >= k]
    return table[at[0] if at else max(table)]


def line_costs(line, target, frontier, carry):
    tp, var, dp = LINES[line]
    tt = target.get((tp, var))
    if not tt:
        return None
    own = (dp, var) in frontier and (dp, var) in carry
    dkey = (dp, var) if own else (dp, "")
    return {"target": tt, "frontier": frontier[dkey], "carry": carry[dkey],
            "drafter": "own array" if own or var == "" else "borrowed from 64x64"}


def summarize(d):
    recs = sorted(d["records"], key=lambda r: r["question_id"])
    steps = [s for r in recs for s in r["steps"]]
    tokens, rounds = sum(len(r["tokens"]) for r in recs), len(steps)
    cfg = d["config"]
    drafted = sum(s.get("drafted_accepted", s["raw_appended"] - 1) for s in steps)
    longer = [s for s in steps if s["raw_appended"] > s.get("greedy_appended", s["raw_appended"])]
    extra = sum(s["raw_appended"] - s["greedy_appended"] for s in longer)
    switch = sum(s["raw_appended"] - s["greedy_appended"] for s in longer if not s.get("on_greedy_path", True))
    contested = sum(s.get("greedy_contested", False) for s in steps)
    waived = sum(1 for s in longer if s.get("greedy_contested") and s.get("on_greedy_path", True))
    relaxed = sum(s.get("relaxed_tokens", 0) for s in steps)
    detail = [x for s in steps for x in s.get("relaxed_detail", [])]
    return {"name": cfg["name"], "N": cfg["nodes"], "D": cfg["depth"], "K": cfg["width"], "spine": bool(cfg.get("spine")),
            "rule": "typical" if d.get("typical") else "greedy",
            "fill": (cfg["nodes"] - 1) / (cfg["width"] + cfg["depth"] * cfg["width"] ** 2),
            "questions": len(recs), "tokens": tokens, "rounds": rounds, "tpr": tokens / rounds,
            "relaxed_pct": 100 * relaxed / tokens,
            "tie_pct_of_relaxed": 100 * sum(s.get("tie_tokens", 0) for s in steps) / relaxed if relaxed else 0.0,
            "relaxed_median_prob": sorted(q for _, q in detail)[len(detail) // 2] if detail else None,
            # rank = number of logits strictly above the token's (argmax = 0), so r >= 5 is "outside the top five"
            "relaxed_outside_top5_pct": 100 * sum(r >= 5 for r, _ in detail) / len(detail) if detail else 0.0,
            "mean_logprob_drafted": sum(s.get("logprob_sum", 0.0) for s in steps) / drafted if drafted else 0.0,
            "waived_pct": 100 * waived / contested if contested else 0.0,
            "switch_tokens_pct": 100 * switch / extra if extra else 0.0,
            "stop_relaxed": sum(s.get("stop_relaxed", False) for s in steps),
            "cap_pct": 100 * sum(s["raw_appended"] >= s["tree_max_depth"] + 1 for s in steps) / rounds,
            "full_depth_pct": 100 * sum(s["tree_max_depth"] == cfg["depth"] + 1 for s in steps) / rounds,
            "mean_answer_tokens": tokens / len(recs),
            "hit_cap": sum(len(r["tokens"]) >= d["max_tokens"] for r in recs),
            "gpu_ms_per_round": 1000 * sum(r["decode_seconds"] for r in recs) / rounds,
            "per_q": [(len(r["tokens"]), len(r["steps"])) for r in recs],
            "qids": [r["question_id"] for r in recs]}


def boot_single(per_q, rng):
    out = []
    for _ in range(DRAWS):
        pick = [per_q[rng.randrange(len(per_q))] for _ in per_q]
        out.append(sum(t for t, _ in pick) / sum(s for _, s in pick))
    out.sort()
    return out[int(.025 * DRAWS)], out[int(.975 * DRAWS)]


def boot_ratio(a, b, rng):
    """Paired bootstrap of tpr(a) / tpr(b) over shared questions: (lo, hi)."""
    n, out = len(a), []
    for _ in range(DRAWS):
        idx = [rng.randrange(n) for _ in range(n)]
        ta, ra = sum(a[i][0] for i in idx), sum(a[i][1] for i in idx)
        tb, rb = sum(b[i][0] for i in idx), sum(b[i][1] for i in idx)
        out.append((ta / ra) / (tb / rb))
    out.sort()
    return out[int(.025 * DRAWS)], out[int(.975 * DRAWS)]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stages", nargs="+", type=Path, required=True)
    ap.add_argument("--runs", nargs="+", type=Path, default=[HERE / "runs", HERE / "runs_typical"])
    ap.add_argument("--out", type=Path, default=HERE / "out_typical")
    ap.add_argument("--reference", default="N64_D5_K10", help="shape every row's tokens/round is compared with (same rule)")
    ap.add_argument("--top", type=int, default=12)
    own = ap.parse_args()
    own.out.mkdir(parents=True, exist_ok=True)
    target, frontier, carry = load_costs(own.runs)
    seq_bf16 = target[("bf16", "")][1]
    rows = []
    for stage in own.stages:
        for f in sorted(stage.glob("N*_D*_K*.json")):
            d = json.loads(f.read_text())
            if d.get("status") != "complete":
                continue
            s = summarize(d)
            s["stage"] = stage.name
            rows.append(s)
    costs = {line: line_costs(line, target, frontier, carry) for line in LINES}
    rng = random.Random(0)
    for s in rows:
        s["tpr_lo"], s["tpr_hi"] = boot_single(s["per_q"], rng)
        for line, c in costs.items():
            if not c or min(c["target"]) > s["N"] or max(c["target"]) < s["N"]:
                continue
            r = interp(c["target"], s["N"]) + s["D"] * frontier_ms(c["frontier"], s["K"]) + c["carry"]
            s[f"round_ms|{line}"] = r
            s[f"tok_s|{line}"] = 1000 * s["tpr"] / r
            s[f"x_bf16seq|{line}"] = s["tpr"] / r * seq_bf16
            s[f"x_lineseq|{line}"] = s["tpr"] / r * c["target"][1]      # vs N=1 decode on the same line: speculation alone
    by = {(s["rule"], s["name"]): s for s in rows}
    for s in rows:
        ref = by.get((s["rule"], own.reference))
        if ref and ref is not s and ref["qids"] == s["qids"]:
            s["vs_ref_lo"], s["vs_ref_hi"] = boot_ratio(s["per_q"], ref["per_q"], rng)
            s["vs_ref"] = s["tpr"] / ref["tpr"]
        g = by.get(("greedy", s["name"]))
        if s["rule"] == "typical" and g and g["qids"] == s["qids"]:
            s["vs_greedy"] = s["tpr"] / g["tpr"]
            s["vs_greedy_lo"], s["vs_greedy_hi"] = boot_ratio(s["per_q"], g["per_q"], rng)
    L = [f"# Tree arrangements under typical acceptance ({sum(r['rule'] == 'typical' for r in rows)} typical shapes, "
         f"{sum(r['rule'] == 'greedy' for r in rows)} greedy controls, {rows[0]['questions']} questions)\n",
         "Rule: " + json.dumps(next((json.loads(f.read_text()).get("typical") for st in own.stages
                                      for f in sorted(st.glob("N*_D*_K*.json"))
                                      if json.loads(f.read_text()).get("typical")), None)) + "\n"]
    typ = [r for r in rows if r["rule"] == "typical"]
    L += ["## Tokens per round (typical), top shapes\n",
          "| shape | tokens/round | 95% CI | vs N64_D5_K10 (paired) | non-argmax tokens | from branch switches | rounds at cap | tree reaches full depth |",
          "|---|---:|---|---|---:|---:|---:|---:|"]
    for r in sorted(typ, key=lambda r: -r["tpr"])[:own.top]:
        vs = f"{r['vs_ref']:.3f} [{r['vs_ref_lo']:.2f}, {r['vs_ref_hi']:.2f}]" if "vs_ref" in r else "reference"
        L.append(f"| {r['name']} | {r['tpr']:.3f} | {r['tpr_lo']:.2f}-{r['tpr_hi']:.2f} | {vs} | {r['relaxed_pct']:.1f}% | "
                 f"{r['switch_tokens_pct']:.0f}% | {r['cap_pct']:.0f}% | {r['full_depth_pct']:.0f}% |")
    best = {}
    for line, c in costs.items():
        key = f"tok_s|{line}"
        have = [r for r in rows if key in r]
        if not have:
            continue
        top = max((r for r in have if r["rule"] == "typical"), key=lambda r: r[key], default=None)
        gtop = max((r for r in have if r["rule"] == "greedy"), key=lambda r: r[key], default=None)
        best[line] = (top, gtop)
        L += [f"\n## Throughput on {line} (drafter cost: {c['drafter']}; same-line sequential decode "
              f"{c['target'][1]:.1f} ms = {1000 / c['target'][1]:.2f} tok/s)\n",
              "| shape | rule | tokens/round | round ms | tok/s | x BF16 sequential | x same-line sequential | vs best typical (paired 95%) | tied with best |",
              "|---|---|---:|---:|---:|---:|---:|---|---|"]
        plateau = []
        for r in sorted(have, key=lambda r: -r[key]):
            if r["rule"] == "typical" and top and r is not top and r["qids"] == top["qids"]:
                lo, hi = boot_ratio(r["per_q"], top["per_q"], rng)
                scale = top[f"round_ms|{line}"] / r[f"round_ms|{line}"]
                r[f"vs_best|{line}"] = (r[key] / top[key], lo * scale, hi * scale)
                if hi * scale >= 1.0:
                    plateau.append(r["name"])
        for r in sorted(have, key=lambda r: -r[key])[:own.top]:
            vb = r.get(f"vs_best|{line}")
            L.append(f"| {r['name']} | {r['rule']} | {r['tpr']:.3f} | {r[f'round_ms|{line}']:.1f} | {r[key]:.2f} | "
                     f"{r[f'x_bf16seq|{line}']:.2f}x | {r[f'x_lineseq|{line}']:.2f}x | " + (f"{vb[0]:.3f} [{vb[1]:.2f}, {vb[2]:.2f}]" if vb else "best" if r is top else "-")
                     + " | " + ("yes" if (vb and vb[2] >= 1.0) or r is top else "no" if vb else "-") + " |")
        if top and gtop:
            L.append(f"\nBest typical {top['name']} {top[key]:.2f} tok/s vs best greedy control {gtop['name']} {gtop[key]:.2f} tok/s: "
                     f"{top[key] / gtop[key]:.3f}x.  Plateau (typical shapes not separable from the best): "
                     f"{len(plateau) + 1} of {sum(r['rule'] == 'typical' for r in have)}: {', '.join([top['name']] + plateau[:14])}"
                     + (" ..." if len(plateau) > 14 else ""))
    pairs = [r for r in typ if "vs_greedy" in r]
    if pairs:
        L += ["\n## Typical vs greedy at the same shape (paired)\n", "| shape | greedy | typical | ratio | 95% CI |", "|---|---:|---:|---:|---|"]
        for r in sorted(pairs, key=lambda r: r["name"]):
            L.append(f"| {r['name']} | {by[('greedy', r['name'])]['tpr']:.3f} | {r['tpr']:.3f} | {r['vs_greedy']:.3f} | "
                     f"[{r['vs_greedy_lo']:.2f}, {r['vs_greedy_hi']:.2f}] |")
    cols = []
    for r in rows:
        for k in r:
            if k not in cols and k not in ("per_q", "qids") and not k.startswith("vs_best|"):
                cols.append(k)
    with (own.out / "arrangements.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in cols})
    (own.out / "arrangements.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
