"""Greedy-live vs typical-acceptance EAGLE-3 (BF16, live tree verification).

    python -B research/fig2_sphinx_calibrated_20261103/acceptance_runs/typical_probe.py \
        --greedy run_logs/eagle3_search_20261103/typ16_greedy_live \
        --typical run_logs/eagle3_search_20261103/typ16_typical_t07

Both stages come from ``tools/eagle3_search.py`` without ``--oracle`` (the
typical one with ``--typical 0.7,0.09,0.3``, Medusa's rule and defaults).
Each round records what greedy matching would have accepted on the same
tree logits (``greedy_appended``), whether that greedy stop was contested
(the tree held a child of the last greedy-accepted node) and how many
accepted tokens were not the target's argmax (``relaxed_tokens``).  So the
typical run measures x = contested misses the rule waives / contested
misses, the quantity the depth model in depth_probe_20261110.md assumed.
Throughput prices a round as target(64) + depth x frontier(10) + carry(4)
with the compiled Sphinx costs; typical output is lossy and unjudged here.
"""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

COSTS = {"bf16": (285.66, 12.602, 14.114), "nf4": (153.48, 6.474, 6.224)}  # target N=64, frontier K=10, carry 4 (ms)


def load(stage):
    out = {}
    for f in sorted(Path(stage).glob("N*_D*_K*.json")):
        d = json.loads(f.read_text())
        if d.get("status") == "complete":
            out[d["config"]["depth"]] = d
    return out


def stats(d):
    steps = [s for r in d["records"] for s in r["steps"]]
    tokens = sum(len(r["tokens"]) for r in d["records"])
    rounds = len(steps)
    contested = sum(s["greedy_contested"] for s in steps)
    extended = [s["raw_appended"] - s["greedy_appended"] for s in steps if s["raw_appended"] > s["greedy_appended"]]
    # A round can only be a *waived miss* if greedy stopped at a contested node; a longer typical
    # path after an uncontested greedy stop is a switch to another branch.  Review 2026-11-10:
    # the first version divided all extended rounds by contested rounds and overstated the rate.
    waived = [s["raw_appended"] - s["greedy_appended"] for s in steps
              if s["raw_appended"] > s["greedy_appended"] and s["greedy_contested"]]
    relaxed = sum(s["relaxed_tokens"] for s in steps)
    cap = sum(s["raw_appended"] >= s["tree_max_depth"] + 1 for s in steps)
    return {"rounds": rounds, "tokens": tokens, "tpr": tokens / rounds, "contested": contested,
            "extended": len(extended), "extra": sum(extended) / len(extended) if extended else 0.0,
            "waived": len(waived), "switch_tokens_pct": 100 * (sum(extended) - sum(waived)) / sum(extended) if extended else 0.0,
            "relaxed": relaxed, "cap": cap,
            "equal": sum(r["greedy_equal"] for r in d["records"]), "questions": len(d["records"]),
            "prefix": sum(r["matching_prefix"] for r in d["records"]) / len(d["records"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--greedy", type=Path, required=True)
    ap.add_argument("--typical", type=Path, required=True)
    own = ap.parse_args()
    G, T = load(own.greedy), load(own.typical)
    rule = next(iter(T.values())).get("typical")
    print(f"typical rule: {rule}")
    print("\n| depth | greedy tok/round | lossless | typical tok/round | gain | contested misses | waived, upper bound | "
          "extra tokens from branch switches | extra tok per longer round | "
          "non-argmax tokens | rounds at cap g -> t | mean matching prefix |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    S = {}
    for depth in sorted(G):
        g, t = stats(G[depth]), stats(T[depth]) if depth in T else None
        S[depth] = (g, t)
        if t is None:
            continue
        print(f"| {depth} | {g['tpr']:.3f} | {g['equal']}/{g['questions']} | {t['tpr']:.3f} | {100 * (t['tpr'] / g['tpr'] - 1):+.1f}% | "
              f"{t['contested']} of {t['rounds']} | {100 * t['waived'] / t['contested']:.1f}% | {t['switch_tokens_pct']:.0f}% | {t['extra']:.2f} | "
              f"{100 * t['relaxed'] / t['tokens']:.1f}% | {100 * g['cap'] / g['rounds']:.0f}% -> {100 * t['cap'] / t['rounds']:.0f}% | "
              f"{t['prefix']:.0f} of {t['tokens'] / t['questions']:.0f} |")
    base = {p: S[min(S)][0]["tpr"] / (c[0] + min(S) * c[1] + c[2]) for p, c in COSTS.items()}
    print("\nthroughput vs greedy at the shallowest depth (round = target + depth x frontier + carry)")
    print("| depth | greedy, BF16 costs | typical, BF16 costs | greedy, NF4 costs | typical, NF4 costs |")
    print("|---:|---:|---:|---:|---:|")
    for depth, (g, t) in sorted(S.items()):
        cells = []
        for p, c in COSTS.items():
            r = c[0] + depth * c[1] + c[2]
            cells += [f"{100 * (g['tpr'] / r / base[p] - 1):+.1f}%", f"{100 * (t['tpr'] / r / base[p] - 1):+.1f}%" if t else "-"]
        print(f"| {depth} | " + " | ".join(cells) + " |")
    depth = min(T)
    cat = collections.defaultdict(lambda: [0, 0, 0, 0])
    for which, d in ((0, G[depth]), (2, T[depth])):
        for r in d["records"]:
            cat[r["category"]][which] += len(r["tokens"]); cat[r["category"]][which + 1] += len(r["steps"])
    print(f"\nby category at depth {depth}: greedy -> typical tokens/round")
    for k, v in sorted(cat.items()):
        print(f"  {k:11} {v[0] / v[1]:.2f} -> {v[2] / v[3]:.2f}  ({100 * (v[2] / v[3] / (v[0] / v[1]) - 1):+.0f}%)")


if __name__ == "__main__":
    main()
