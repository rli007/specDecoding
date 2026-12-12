#!/usr/bin/env python3
"""Card H34: checks on context.py.  Saved data, one thread, two minutes.

  no_peeking   the evidence rebuilt from a text cut off at the current word, against what context.py used
  honest_cut   the whole replay with the future physically removed: every round gets a Text that ends at its root
  by_category  a judge never trained on the kind of question it is scored on
  by_kind      gain over the two-evidence judge, by kind of question

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/context_checks.py
"""
import json, random
import numpy as np
import judge as J, context as C
r, recs = J.r, J.recs
rng, out = random.Random(3), {}
diff = n = 0
for _ in range(3000):
    rec = rng.choice(recs)
    o = rng.randrange(len(rec['tokens']) - 1)
    k = rng.randrange(J.S)
    c = J.slot(rec, o)[0][k]
    b = rec['tokens'][min(o + k, len(rec['tokens']) - 1)]
    a = rec['tokens'][o + k - 1] if 0 < o + k <= len(rec['tokens']) else None
    cut = C.Text({'question_id': rec['question_id'], 'tokens': rec['tokens'][:o + 1]}, True)
    diff += not np.array_equal(cut.evidence(o, a, b, c), C.BOOK[True][rec['question_id']].evidence(o, a, b, c))
    n += 1
out['no_peeking'] = {'compared': n, 'different': int(diff)}
J2 = J.features
Xp, Yp, Q = J.examples()
F = np.array([r.fold(q) for q in Q])
two = {f: J.train(Xp[F != f], Yp[F != f], J.DRAFT + J.PAIR, 0) for f in range(5)}
judge = [J.run(two, rec, 24) for rec in recs]
J.features = C.features
X, Y, _ = J.examples()
cols = J.DRAFT + J.PAIR + C.CTX
nets = {f: J.train(X[F != f], Y[F != f], cols, 0) for f in range(5)}
full = [J.run(nets, rec, 24) for rec in recs]
base = [r.replay(J.P, rec, 24, ('ddtree',)) for rec in recs]
pct = lambda d, b: round(100*(J.tpr(d)/J.tpr(b) - 1), 2)


def cut_features(rec, o, k, a, b, spine, plp, prank):
    t = cuts.get((rec['question_id'], o)) or cuts.setdefault((rec['question_id'], o), C.Text({'question_id': rec['question_id'], 'tokens': rec['tokens'][:o + 1]}, True))
    return np.concatenate([J2(rec, o, k, a, b, spine, plp, prank), t.evidence(o, a, b, J.slot(rec, o)[0][k])], 1)


cuts = {}
J.features = cut_features
some = recs[::4]
out['honest_cut'] = {'tokens_per_round': round(J.tpr([J.run(nets, rec, 24) for rec in some]), 4), 'context_py': round(J.tpr(full[::4]), 4)}
J.features = C.features
K = (Q - 81)//10
nc = {c: J.train(X[K != c], Y[K != c], cols, 0) for c in range(8)}
d = [J.run({r.fold(rec['question_id']): nc[(rec['question_id'] - 81)//10]}, rec, 24) for rec in recs]
out['by_category_gain_pct'] = pct(d, base)
kinds = ['writing', 'roleplay', 'reasoning', 'math', 'coding', 'extraction', 'stem', 'humanities']
out['by_kind_over_judge_pct'] = {k: pct(full[10*i:10*i + 10], judge[10*i:10*i + 10]) for i, k in enumerate(kinds)}
out['by_kind_over_ddtree_pct'] = {k: pct(full[10*i:10*i + 10], base[10*i:10*i + 10]) for i, k in enumerate(kinds)}
(C.HERE/'context_checks.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
