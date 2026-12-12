#!/usr/bin/env python3
"""Card H34: the 1B model's real cost, and the best use of it.  Saved scores and compiles, one thread, minutes.  Exploratory:
the best combination is chosen on the prompts it is scored on.

The 1B reads `read` guesses (the best of the three-evidence judge) and the 4-bit target then checks `rows` rows.  Time of
the 1B pass: its saved one-row compile at 4 bits and 32 GB/s, plus half the 8B target's compiled price per extra row, since
it has half the layers with the same number of attention heads.  That is an estimate: no many-row compile of it exists.

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/small_lm_price.py
"""
import csv, heapq, json, sys
import numpy as np
import judge as J, context as C, small_lm_judge as L
r, recs, S, price = J.r, J.recs, J.S, J.price
one_row = json.loads((r.ROOT/'research/fig2_sphinx_calibrated_20261103/runs_bw32/draft1b_nf4_n1'/sys.argv[1]).read_text())[sys.argv[2]] if len(sys.argv) > 2 else None
R = price.REFERENCE
V = {n: price.verify_ms(R, n)[0] for n in range(2, 65)}
D = price.dflash_draft_ms(R, 13)[0]
half = .5*(V[64] - V[2])/62
lm_ms = lambda n: one_row + half*(n - 1)
# the order in which the three-evidence judge picked its 63 guesses
J.features = C.features
X, Y, Q = J.examples()
F = np.array([r.fold(q) for q in Q])
three = {f: J.train(X[F != f], Y[F != f], J.DRAFT + J.PAIR + C.CTX, 0) for f in range(5)}


class Ordered(list):
    add = list.append


def order(rec, o):
    keep = J.set if hasattr(J, 'set') else None
    J.set = Ordered
    got = J.tree(three[r.fold(rec['question_id'])], rec, o, 63)
    del J.set
    return got


RANK = {}
for rec in recs:
    for o in range(len(rec['tokens']) - 1):
        got = order(rec, o)
        assert set(got) == set(L.NODE[rec['question_id']][o])
        RANK[rec['question_id'], o] = {p: i for i, p in enumerate(got)}
J.features = C.features
L.load('llama32_1b')
X, Y, Q = L.examples()
nets = {f: J.train(X[F != f], Y[F != f], L.THREE + L.LM, 0) for f in range(5)}
full = L.NODE
base = 1000*J.tpr(L.base[24])/(V[24] + D)
out = {'one_row_ms': round(one_row, 2), 'ms_per_extra_row': round(half, 3), 'today_tokens_per_s': round(base, 3), 'grid': []}
for read in (8, 12, 16, 24, 32, 48, 63):
    L.NODE = {q: [{p: i for p, i in w.items() if RANK[q, o][p] < read} for o, w in enumerate(ws)] for q, ws in full.items()}
    for rows in (8, 12, 16, 24, 32):
        d = [L.run(nets, rec, rows) for rec in recs]
        ms = V[rows] + D + .5 + lm_ms(read + 1)
        out['grid'].append({'read': read, 'rows': rows, 'tokens_per_round': round(J.tpr(d), 4), 'lm_ms': round(lm_ms(read + 1), 2), 'round_ms': round(ms, 2), 'tokens_per_s_gain_pct': round(100*(1000*J.tpr(d)/ms/base - 1), 2)})
        print(out['grid'][-1], flush=True)
out['best'] = max(out['grid'], key=lambda g: g['tokens_per_s_gain_pct'])
(C.HERE/'small_lm_price.json').write_text(json.dumps(out, indent=1) + '\n')
print(out['best'], out['one_row_ms'], out['ms_per_extra_row'])
