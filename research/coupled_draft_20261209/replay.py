#!/usr/bin/env python3
"""Card H26: couple DFlash's independent slots.  Saved NF4 lists, 80 MT-Bench first turns, oracle replay; CPU, one thread.

Reuses the counts, smoothing and replay of research/path_prior_20261208/replay.py.  Arms (M = 16 candidates):
  ddtree    today's tree
  paper     DForkTree's path prior, lambda 0.3 on the spine and 0.6 off it (card H06's headline arm)
  flat L    the same prior with one lambda L everywhere (control for the damping)
  ot L      neighbouring slots coupled by Sinkhorn: the kernel is exp(L * T(b, c)) from bigram counts, the marginals are
            the drafter's slot probabilities (a tail class holds the rest, T = 0).  The tree scores a child by
            v_k(c) exp(L * T(a, b, c)), renormalised with the tail, where v_k is the column scale.
  contrast L  spine children keep the drafter's probabilities; off the spine q_k(c) exp(L * (T(a, b, c) - T(spine)))
The lambda of flat, ot and contrast is picked on four folds and scored on the fifth.

    OMP_NUM_THREADS=1 python research/coupled_draft_20261209/replay.py
"""
import csv, heapq, importlib.util, json, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'research/path_prior_20261208'))
spec = importlib.util.spec_from_file_location('pp', ROOT/'research/path_prior_20261208/replay.py')
pp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pp)
M, SLOTS, V, B2 = 16, pp.SLOTS, pp.V, pp.B2
ROWS, LAMS, ITERS = (24, 64), (0.3, 0.6, 1.0), 12


def bigram_T(prior, b, c):
    p1 = prior.p1[c]
    n2 = prior._get(prior.bk, prior.bn, b*V + c)
    return np.clip(np.log((n2 + B2*p1)/(prior.b_ctx[b] + B2)) - np.log(p1), -10, 10)


def column_scales(prior, cand, q, lam):
    """v[k] (candidates, then tail) for slots 1.., from the Sinkhorn coupling of slots k-1 and k."""
    full = [np.append(x, max(1 - x.sum(), 1e-9)) for x in q]
    full = [x/x.sum() for x in full]
    out = [None]*SLOTS
    for k in range(1, SLOTS):
        K = np.ones((M + 1, M + 1))
        for i, b in enumerate(cand[k - 1]):
            K[i, :M] = np.exp(lam*bigram_T(prior, int(b), cand[k]))
        u, v = np.ones(M + 1), full[k].copy()
        for _ in range(ITERS):
            u = full[k - 1]/(K @ v)
            v = full[k]/(K.T @ u)
        out[k] = v
    return out


def tree(prior, ids, lp, budget, kind, la, lb, root):
    cand = [np.array(ids[k][:M], dtype=np.int64) for k in range(SLOTS)]
    q = [np.exp(np.array(lp[k][:M], dtype=np.float64)) for k in range(SLOTS)]
    v = column_scales(prior, cand, q, lb) if kind == 'ot' else None
    spine = [int(c[0]) for c in cand]

    def children(k, a, b, on_spine):
        if k == 0:
            qt = q[0]
        elif kind == 'prior':
            w = q[k]*np.exp((la if on_spine else lb)*prior.T(a, b, cand[k]))
            qt = w/(max(1 - q[k].sum(), 0.0) + w.sum())
        elif kind == 'ot':
            w = v[k][:M]*np.exp(lb*prior.T(a, b, cand[k]))
            qt = w/(v[k][M] + w.sum())
        else:                                                       # contrast
            if on_spine:
                qt = q[k]
            else:
                sa = spine[k - 2] if k >= 2 else root
                d = prior.T(a, b, cand[k]) - prior.T(sa, spine[k - 1], cand[k])
                w = q[k]*np.exp(lb*d)
                qt = w/(max(1 - q[k].sum(), 0.0) + w.sum())
        order = np.argsort(-qt, kind='stable')
        return [(math.log(max(qt[r], 1e-300)), int(r)) for r in order]

    chosen, heap = set(), []
    first = children(0, None, root, True)
    heapq.heappush(heap, (-first[0][0], (), (), 0, first))
    while heap and len(chosen) < budget:
        neg, pt, pr, idx, sib = heapq.heappop(heap)
        logq, r = sib[idx]
        toks, ranks = pt + (int(cand[len(pt)][r]),), pr + (r,)
        chosen.add(toks)
        parent = -neg - logq
        if idx + 1 < len(sib):
            heapq.heappush(heap, (-(parent + sib[idx + 1][0]), pt, pr, idx + 1, sib))
        k = len(toks)
        if k < SLOTS:
            kids = children(k, toks[-2] if k >= 2 else root, toks[-1], all(x == 0 for x in ranks))
            heapq.heappush(heap, (neg - kids[0][0], toks, ranks, 0, kids))
    return chosen


def replay(prior, rec, rows, arm):
    if arm == ('ddtree',):
        return pp.replay(prior, rec, rows, arm)
    tokens, o, n = rec['tokens'], 0, 0
    while o < len(tokens):
        t = tree(prior, rec['ids'][o], rec['lp'][o], rows - 1, *arm, tokens[o])
        o += pp.accepted(t, tokens[o + 1:o + 1 + SLOTS])
        n += 1
    return len(tokens), n


def main():
    prior, records = pp.Prior(ROOT/'run_logs/path_prior_20261208/answers_10000.npz'), pp.load()
    tpr = lambda xs: sum(t for t, _ in xs)/sum(n for _, n in xs)
    table, picks = [], {}
    for rows in ROWS:
        runs = {'ddtree': [replay(prior, r, rows, ('ddtree',)) for r in records],
                'paper': [replay(prior, r, rows, ('prior', 0.3, 0.6)) for r in records]}
        for name, kind in (('flat', 'prior'), ('ot', 'ot'), ('contrast', 'contrast')):
            got = {}
            for L in LAMS:
                got[L] = [replay(prior, r, rows, (kind, L, L)) for r in records]
                print(rows, name, L, round(tpr(got[L]), 4), flush=True)
            out = [None]*len(records)
            for f in range(5):
                tr = [i for i, r in enumerate(records) if pp.fold(r['question_id']) != f]
                best = max(LAMS, key=lambda L: tpr([got[L][i] for i in tr]))
                picks[f'{rows}_{name}_{f}'] = best
                for i, r in enumerate(records):
                    if pp.fold(r['question_id']) == f:
                        out[i] = got[best][i]
            runs[name] = out
            for L in LAMS:
                runs[f'{name}_{L}'] = got[L]
        for name, xs in runs.items():
            row = {'rows': rows, 'arm': name, 'tokens_per_round': round(tpr(xs), 4)}
            for b in ('ddtree', 'paper'):
                lo, hi = pp.bootstrap(list(zip(xs, runs[b])))
                row.update({f'gain_vs_{b}_pct': round(100*(tpr(xs)/tpr(runs[b]) - 1), 2), f'vs_{b}_lo95': round(lo, 2), f'vs_{b}_hi95': round(hi, 2)})
            table.append(row)
            print(row, flush=True)
    with (HERE/'replay.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (HERE/'summary.json').write_text(json.dumps({'lambda_picks': picks, 'rows': table}, indent=1) + '\n')


if __name__ == '__main__':
    main()
