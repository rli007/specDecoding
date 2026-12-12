#!/usr/bin/env python3
"""Cards H34 and H37: is any test answer inside the text the word-pair table was counted from, and does it matter?
Saved data, one thread, two minutes.

For each test answer: the share of its 13-word runs that also occur in the 10,000 counting answers.  Then the tiny judge is
rebuilt with every counting answer that shares a run with any test answer thrown out, and scored again; and the gains of
the tiny judge and the squeezed 1B are recounted without the test prompts that overlap.

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/contamination.py
"""
import json, tempfile
from pathlib import Path
import numpy as np
import judge as J, context as C, small_lm_judge as L, chooser_judge as H
r, recs, price, tok = J.r, J.recs, J.price, C.tok
N = 13
z = np.load(r.ROOT/'run_logs/path_prior_20261208/answers_10000.npz')
ids, off, src = z['ids'].astype(np.int64), z['offsets'], z['source']


def grams(a):
    if len(a) < N:
        return np.zeros(0, np.uint64)
    w = np.lib.stride_tricks.sliding_window_view(a, N)
    h = np.zeros(len(w), np.uint64)
    for i in range(N):
        h = h*np.uint64(1000003) + w[:, i].astype(np.uint64)
    return h


parts = [grams(ids[off[i]:off[i + 1]]) for i in range(len(off) - 1)]
corpus = np.unique(np.concatenate(parts))
test = [grams(np.array(x['tokens'], np.int64)) for x in recs]
share = [float(np.isin(t, corpus).mean()) if len(t) else 0.0 for t in test]
every = np.unique(np.concatenate(test))
shared = [int(np.isin(p, every).sum()) for p in parts]
bad = [i for i, s in enumerate(shared) if s]
out = {'answers_sharing_a_run': len(bad), 'test_answers_by_share_pct': {}}
for i in np.argsort(share)[::-1][:8]:
    rec, t = recs[i], test[i]
    who = max(range(len(parts)), key=lambda j: int(np.isin(parts[j], t).sum()))
    hit = np.nonzero(np.isin(t, corpus))[0]
    out['test_answers_by_share_pct'][str(rec['question_id'])] = round(100*share[i], 1)
    print(rec['question_id'], round(100*share[i], 1), '% | from', src[who], 'answer', who, 'shares', int(np.isin(parts[who], t).sum()), 'runs | how many answers share', sum(int(np.isin(p, t).any()) for p in parts))
    print('   test :', repr(tok.decode(rec['tokens'][hit[0]:hit[0] + 40]) if len(hit) else ''))
    print('   text :', repr(tok.decode(ids[off[who]:off[who] + 60].tolist())[:230]))
print('answers sharing a run', len(bad), {s: sum(src[i] == s for i in bad) for s in set(src.tolist())})
base = L.base[24]
pct = lambda d, b: round(100*(J.tpr(d)/J.tpr(b) - 1), 2)


def judge_gain(keep):
    tmp = Path(tempfile.mkdtemp())
    a = [ids[off[i]:off[i + 1]] for i in keep]
    np.savez(tmp/'a.npz', ids=np.concatenate(a).astype(np.int32), offsets=np.cumsum([0] + [len(p) for p in a]))
    J.P = r.Prior(tmp/'a.npz')
    J._pair.clear()
    J.features = C.features
    X, Y, Q = J.examples()
    F = np.array([r.fold(q) for q in Q])
    nets = {f: J.train(X[F != f], Y[F != f], L.THREE, 0) for f in range(5)}
    return [J.run(nets, rec, 24) for rec in recs]


clean = sorted(set(range(len(parts))) - set(bad))
full, scrubbed = judge_gain(range(len(parts))), judge_gain(clean)
rng = np.random.default_rng(4)
dropped = judge_gain(sorted(rng.choice(len(parts), len(clean), replace=False)))          # the same number thrown out at random
out['tiny_judge_gain_pct'] = {'all_text': pct(full, base), 'overlapping_text_removed': pct(scrubbed, base), 'as_much_removed_at_random': pct(dropped, base)}
keep = [i for i, s in enumerate(share) if s < .02]
sub = lambda d: [d[i] for i in keep]
L.load('chooser_b4_m128')
J.P = r.Prior(r.ROOT/'run_logs/path_prior_20261208/answers_10000.npz')
J._pair.clear()
X, Y, Q = L.examples()
F = np.array([r.fold(q) for q in Q])
nets = {f: J.train(X[F != f], Y[F != f], L.THREE + L.LM, 0) for f in range(5)}
big = [L.run(nets, rec, 24) for rec in recs]
out['test_answers_kept'] = len(keep)
out['without_overlapping_test_answers_pct'] = {'tiny judge': pct(sub(full), sub(base)), 'squeezed 1B (words)': pct(sub(big), sub(base))}
out['all_test_answers_pct'] = {'tiny judge': pct(full, base), 'squeezed 1B (words)': pct(big, base)}
(C.HERE/'contamination.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
