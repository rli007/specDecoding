"""Exact drafter-side accounting of why EAGLE-3 rounds end, from tree replay dumps.

    python tools/eagle3_tree_replay.py replay --free-run --nodes 64 --depth 7 --width 10 \
        --trace run_logs/eagle3_search_20261103/ckpt16_bf16/N64_D5_K10.json \
        --output run_logs/eagle3_tree_replay/ckpt16_bf16_N64_D7_K10
    python research/fig2_sphinx_calibrated_20261103/acceptance_runs/probe_round_endings.py \
        run_logs/eagle3_tree_replay/ckpt16_bf16_N64_D7_K10

Per replay directory: tokens per round, selected nodes per tree level, the
share of rounds that attempt each level and its hit rate, and why each round
ended (cap / ran out of tree on the accepted branch / tree offered a child
but the target chose another token).  Target probabilities are not saved (the
feature files hold EAGLE-3's three fused layers, not the final hidden state),
so this cannot say whether a typical-acceptance test would pass; it bounds
the rounds where such a test could apply (the "wrong" endings).
"""
import json, math, sys, collections, statistics
from pathlib import Path

def probe(d):
    files = sorted(Path(d).glob("q*.json"))
    C = collections.Counter(); tokens = rounds = 0
    level_nodes = collections.Counter(); reach = collections.Counter(); hit = collections.Counter()
    best_child_p, true_rank_in_pool = [], []
    maxdepth = 0
    for f in files:
        q = json.loads(f.read_text())
        for r in q["rounds_detail"]:
            tok, lp, par = r["pool_tokens"], r["pool_logp"], r["pool_parent"]
            sel = set(r["selected"]); acc = r["accepted"]; ref = r["reference_next"]
            depth = {}
            def dep(i):
                if i not in depth: depth[i] = 1 if par[i] < 0 else dep(par[i]) + 1
                return depth[i]
            for i in sel: level_nodes[dep(i)] += 1
            maxdepth = max(maxdepth, r["tree_max_depth"])
            rounds += 1; tokens += r["appended"]
            a = len(acc)
            for k in range(1, a + 2):          # level k attempted when a >= k-1
                reach[k] += 1
                if a >= k: hit[k] += 1
            last = acc[-1] if acc else -1
            kids = [i for i in range(len(tok)) if par[i] == last]
            kids_sel = [i for i in kids if i in sel]
            if a >= r["tree_max_depth"]:
                C["cap: accepted the deepest level the tree has"] += 1; reach[a + 1] -= 1; continue
            if a + 1 >= len(ref):
                C["end of answer"] += 1; reach[a + 1] -= 1; continue
            true = ref[a + 1]
            if not kids_sel:
                if not kids: C["ran out: accepted node was never expanded (beam top-K)"] += 1
                elif any(tok[i] == true for i in kids): C["ran out: next token was drafted but not among the 64 nodes"] += 1
                else: C["ran out: children not among the 64 nodes, next token not in top-K either"] += 1
                reach[a + 1] -= 1
                continue
            base = lp[last] if last >= 0 else 0.0
            best_child_p.append(math.exp(max(lp[i] for i in kids_sel) - base))
            if any(tok[i] == true for i in kids): C["wrong: next token was drafted (in top-K) but not among the 64 nodes"] += 1
            else: C["wrong: next token not in the drafter top-K at all"] += 1
    n = rounds
    print(f"\n=== {Path(d).name}: {len(files)} questions, {n} rounds, {tokens} tokens, {tokens/n:.3f} tokens/round")
    print("selected nodes per level (mean/round): " + ", ".join(f"L{k}:{level_nodes[k]/n:.1f}" for k in sorted(level_nodes)))
    print("level: reached (share of rounds), hit rate given a tree child existed")
    for k in sorted(reach):
        if reach[k] > 0: print(f"  L{k}: attempted in {100*reach[k]/n:5.1f}% of rounds, hit {100*hit[k]/reach[k]:5.1f}%")
    print("why the round ended:")
    for k, v in C.most_common(): print(f"  {100*v/n:5.1f}%  {k}")
    if best_child_p:
        b = sorted(best_child_p); m = len(b)
        print(f"contested misses ({m}): drafter prob of its best wrong child: median {b[m//2]:.2f}, "
              f"share >0.5: {100*sum(x>0.5 for x in b)/m:.0f}%, share >0.9: {100*sum(x>0.9 for x in b)/m:.0f}%")

for d in sys.argv[1:]: probe(d)
