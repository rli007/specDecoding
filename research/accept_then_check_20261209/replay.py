#!/usr/bin/env python3
"""Card H28, rung 1.  Saved NF4 data, CPU, one thread, minutes.

PATCH (bound, 80 MT-Bench first turns).  Strict greedy replay of DDTree on the saved lists.  When a round stops because
the tree holds a wrong token d where the target wanted t, the next round verifies a fresh tree after t plus a patched
path: the m tokens the tree held after d that match the target's own text, one more target token, then a second tree
drafted after them.  BOUND: assumes the target's text after d always equals its text after t.  `merge` < 1 lets that
hold for only that share of stops (seeded coin, averaged over 5 seeds).  Charged: all rows, and a second 13-row block.

LOOSE (estimate, the 32 of those prompts whose target top-16 scores were saved).  At the first mismatch the drafted
child with the highest target probability is accepted if its ratio to the target's top token is at least kappa, once or
more per round.  The text after it is assumed unchanged, so this is an estimate, not a decoder.

    OMP_NUM_THREADS=1 python research/accept_then_check_20261209/replay.py
"""
import csv, glob, heapq, importlib.util, json, math, random, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('pp', ROOT/'research/path_prior_20261208/replay.py')
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)
price, B = pp.price, pp.price.REFERENCE
DRAFT = price.dflash_draft_ms(B, 13)[0]
ROW = (price.dflash_draft_ms(B, 17)[0] - DRAFT)/4
verify = lambda n: price.verify_ms(B, n)[0]
cache = {}


def tree(qid, rec, o, budget):
    """{token path: log score} of DDTree's best `budget` nodes at offset o."""
    key = (qid, o, budget)
    if key in cache:
        return cache[key]
    ids, lp = rec['ids'][o], rec['lp'][o]
    heap, nodes = [(-lp[0][0], (0,))], {}
    while len(nodes) < budget and heap:
        cost, path = heapq.heappop(heap)
        d = len(path)
        nodes[tuple(ids[i][j] for i, j in enumerate(path))] = -cost
        if d < len(ids):
            heapq.heappush(heap, (cost - lp[d][0], path + (0,)))
        j = path[-1]
        if j + 1 < len(ids[d - 1]):
            heapq.heappush(heap, (cost + lp[d - 1][j] - lp[d - 1][j + 1], path[:-1] + (j + 1,)))
    cache[key] = nodes
    return nodes


def walk(nodes, truth):
    k = 0
    while k < len(truth) and tuple(truth[:k + 1]) in nodes:
        k += 1
    return k


def tail(nodes, truth, k):
    """(d, m): the best-scored wrong child at the stop, and how many tokens under it match the target's text; None if no child."""
    pre = tuple(truth[:k])
    kids = [p for p in nodes if len(p) == k + 1 and p[:k] == pre]
    if not kids:
        return None
    d = max(kids, key=nodes.get)
    m = 0
    while k + 1 + m < len(truth) and d + tuple(truth[k + 1:k + 2 + m]) in nodes:
        m += 1
    return m


def patch(records, r1, r2, merge, seed):
    rng, out = random.Random(seed), []
    for rec in records:
        T, o, rounds, ms, patched, m = rec['tokens'], 0, 0, 0.0, 0, None
        q = rec['question_id']
        while o < len(T):
            truth = T[o + 1:o + 13]
            fresh = tree(q, rec, o, r1 - 1)
            best, nodes, base = walk(fresh, truth), fresh, o
            if m is None:
                ms += verify(r1) + DRAFT
            else:
                ms += verify(r1 + m + 1 + r2) + DRAFT + 13*ROW
                a = o + m + 1                                     # the patched path's last known token
                if a < len(T) and rng.random() < merge:
                    ext = tree(q, rec, a, r2)
                    k2 = walk(ext, T[a + 1:a + 13])
                    if m + 1 + k2 > best:
                        best, nodes, base, patched = m + 1 + k2, ext, a, patched + 1
            k = best - (base - o)
            m = tail(nodes, T[base + 1:base + 13], k)
            o += best + 1
            rounds += 1
        out.append((len(T), rounds, ms, patched))
    return out


def loose(records, scores, rows, kappa):
    out = []
    for rec in records:
        T, o, rounds, swaps = rec['tokens'], 0, 0, 0
        S = scores[rec['question_id']]
        while o < len(T):
            nodes = tree(rec['question_id'], rec, o, rows - 1)
            truth, path, k = T[o + 1:o + 13], (), 0
            while k < len(truth):
                if path + (truth[k],) in nodes:
                    path += (truth[k],)
                else:
                    ids, lg = S[o + 1 + k] if o + 1 + k < len(S) else ((), ())
                    kids = [(math.exp(lg[i] - lg[0]), t) for i, t in enumerate(ids) if path + (t,) in nodes]
                    if not kids or max(kids)[0] < kappa:
                        break
                    path += (max(kids)[1],)
                    swaps += 1
                k += 1
            o += k + 1
            rounds += 1
        out.append((len(T), rounds, rounds*(verify(rows) + DRAFT), swaps))
    return out


def rate(x): return 1000*sum(a[0] for a in x)/sum(a[2] for a in x)
def tpr(x): return sum(a[0] for a in x)/sum(a[1] for a in x)


def main():
    recs = pp.load()
    strict = {n: [(len(r['tokens']), *(lambda c: (c, c*(verify(n) + DRAFT)))(sum_rounds(r, n)), 0) for r in recs] for n in (16, 24, 32, 48, 64)}
    base, table = strict[24], []
    for n, x in strict.items():
        table.append({'arm': 'strict', 'rows': n, 'setting': '', 'prompts': 80, 'tokens_per_round': round(tpr(x), 4), 'gain_tpr_pct': round(100*(tpr(x)/tpr(base) - 1), 2),
                      'gain_tok_s_pct': round(100*(rate(x)/rate(base) - 1), 2), 'changed_pct': 0.0})
    for r1, r2 in ((24, 24), (16, 16), (20, 12), (24, 8)):
        for merge in (1.0, 0.75, 0.5, 0.25):
            seeds = [patch(recs, r1, r2, merge, s) for s in range(1 if merge == 1.0 else 5)]
            x = [a for s in seeds for a in s]
            table.append({'arm': 'patch', 'rows': f'{r1}+{r2}', 'setting': merge, 'prompts': 80, 'tokens_per_round': round(tpr(x), 4), 'gain_tpr_pct': round(100*(tpr(x)/tpr(base) - 1), 2),
                          'gain_tok_s_pct': round(100*(rate(x)/rate(base) - 1), 2), 'changed_pct': 0.0})
    scores = {}
    for p in glob.glob(str(ROOT/'run_logs/weight_sparse_verify_20261201/target_v2/q*.json')):
        j = json.load(open(p))
        scores[j['question_id']] = (list(zip(j['sequential_top_ids'], j['sequential_top_logits'])), j['archive'])
    sub = [r for r in recs if r['question_id'] in scores and r['tokens'][:len(scores[r['question_id']][1])] == scores[r['question_id']][1][:len(r['tokens'])]]
    sc = {q: v[0] for q, v in scores.items()}
    print('prompts with matching target scores:', len(sub), 'of', len(scores))
    sb = [(len(r['tokens']), c, c*(verify(24) + DRAFT), 0) for r in sub for c in [sum_rounds(r, 24)]]
    for kappa in (1.01, 0.5, 0.3, 0.2, 0.1):
        for n in (8, 16, 24, 32, 48, 64):
            x = loose(sub, sc, n, kappa)
            table.append({'arm': 'loose' if kappa <= 1 else 'loose_strict', 'rows': n, 'setting': kappa, 'prompts': len(sub), 'tokens_per_round': round(tpr(x), 4), 'gain_tpr_pct': round(100*(tpr(x)/tpr(sb) - 1), 2),
                          'gain_tok_s_pct': round(100*(rate(x)/rate(sb) - 1), 2), 'changed_pct': round(100*sum(a[3] for a in x)/sum(a[0] for a in x), 2)})
    # how often a stop leaves a tail, on the 24-row strict decoder
    n_stop = n_kid = n_m = 0
    for r in recs:
        o = 0
        while o < len(r['tokens']):
            t = tree(r['question_id'], r, o, 23)
            truth = r['tokens'][o + 1:o + 13]
            k = walk(t, truth)
            if k < len(truth):
                n_stop += 1
                m = tail(t, truth, k)
                n_kid += m is not None
                n_m += bool(m)
            o += k + 1
    stats = {'stops': n_stop, 'stops_with_wrong_child_pct': round(100*n_kid/n_stop, 2), 'stops_with_matching_tail_pct': round(100*n_m/n_stop, 2), 'loose_prompts': len(sub),
             'rows_24_to_64_cost_pct': round(100*((verify(64) + DRAFT)/(verify(24) + DRAFT) - 1), 2)}
    with (HERE/'replay.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (HERE/'summary.json').write_text(json.dumps(stats, indent=1) + '\n')
    for t in table:
        print(*t.values())
    print(stats)


def sum_rounds(r, n):
    o = c = 0
    while o < len(r['tokens']):
        o += walk(tree(r['question_id'], r, o, n - 1), r['tokens'][o + 1:o + 13]) + 1
        c += 1
    return c


if __name__ == '__main__':
    main()
