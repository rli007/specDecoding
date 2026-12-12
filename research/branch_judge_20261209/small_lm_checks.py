#!/usr/bin/env python3
"""Card H34: can the 1B result be broken?  Saved scores, one thread, minutes.

  agrees          how often the 1B's favourite of the drafter's 16 words is the target's word, at every position
  no_training     no judge at all: branches ranked by the product of the 1B's own probabilities
  inside_pool     only the 63 guesses the 1B read, none of their children: cannot beat the 63-guess tree's 5.33
  wrong_answer    each prompt given another prompt's 1B scores (should be useless)
  late_scores     the 1B's scores taken one word late, so that they are stale (should be poor)
  other_replay    the same trees counted by other code
  by_kind         gain over today's tree by kind of question; judge never trained on that kind

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/small_lm_checks.py
"""
import heapq, json
import numpy as np
import judge as J, context as C, small_lm_judge as L
r, recs, S, M = J.r, J.recs, J.S, J.M
L.load('llama32_1b')
pct = lambda d: round(100*(J.tpr(d)/J.tpr(L.base[24]) - 1), 2)
out = {}
hit = tot = 0
for rec in recs:
    T, true = rec['tokens'], L.SCORE[f'true_{rec["question_id"]}']
    for o in range(len(T) - 1):
        ids = J.slot(rec, o)[0][0]
        hit += ids[true[o, 0].argmax()] == T[o + 1]
        tot += 1
out['agrees_pct'] = round(100*hit/tot, 2)


def plain_tree(rec, o, budget, inside=False, score=None):
    """Best-first on the 1B's own probabilities; plain list, no judge."""
    q = rec['question_id']
    after, true = (score or L.SCORE)[f'after_{q}'][o], (score or L.SCORE)[f'true_{q}'][o, 0]
    ids, where = J.slot(rec, o)[0], L.NODE[q][o]
    open_, got = [(float(v), (int(w),)) for v, w in zip(true, ids[0])], set()
    while open_ and len(got) < budget:
        best = max(range(len(open_)), key=lambda i: open_[i][0])
        v, p = open_.pop(best)
        if inside and p not in where:
            continue
        got.add(p)
        if p in where and len(p) < S:
            open_ += [(v + float(s), p + (int(w),)) for s, w in zip(after[where[p]], ids[len(p)])]
    return got


def count(make):
    d = []
    for rec in recs:
        T, o, n = rec['tokens'], 0, 0
        while o < len(T):
            k = 0
            if o < len(T) - 1:
                t = make(rec, o)
                assert all(p[:-1] in t or len(p) == 1 for p in t) and len(t) <= 23
                while k < S and o + 1 + k < len(T) and tuple(T[o + 1:o + 2 + k]) in t:
                    k += 1
            o, n = o + k + 1, n + 1
        d.append((len(T), n))
    return d


out['no_training_gain_pct'] = pct(count(lambda rec, o: plain_tree(rec, o, 23)))
d = count(lambda rec, o: plain_tree(rec, o, 23, inside=True))
out['inside_pool'] = {'tokens_per_round': round(J.tpr(d), 4), 'gain_pct': pct(d)}
shift = {}
for i, rec in enumerate(recs):
    other = recs[(i + 37) % len(recs)]['question_id']
    q = rec['question_id']
    for k in ('true_', 'after_'):
        a, b = L.SCORE[k + str(q)], L.SCORE[k + str(other)]
        shift[k + str(q)] = b[np.arange(len(a)) % len(b)]
out['wrong_answer_gain_pct'] = pct(count(lambda rec, o: plain_tree(rec, o, 23, score=shift)))
late = {k: np.concatenate([v[:1], v[:-1]]) for k, v in L.SCORE.items()}
out['late_scores_gain_pct'] = pct(count(lambda rec, o: plain_tree(rec, o, 23, score=late)))

X, Y, Q = L.examples()
F, K = np.array([r.fold(q) for q in Q]), (Q - 81)//10
cols = L.THREE + L.LM
nets = {f: J.train(X[F != f], Y[F != f], cols, 0) for f in range(5)}
d = count(lambda rec, o: L.tree(nets[r.fold(rec['question_id'])], rec, o, 23))
out['other_replay'] = {'tokens_per_round': round(J.tpr(d), 4), 'gain_pct': pct(d)}
kinds = ['writing', 'roleplay', 'reasoning', 'math', 'coding', 'extraction', 'stem', 'humanities']
nc = {c: J.train(X[K != c], Y[K != c], cols, 0) for c in range(8)}
d2 = count(lambda rec, o: L.tree(nc[(rec['question_id'] - 81)//10], rec, o, 23))
out['by_category_gain_pct'] = pct(d2)
out['by_kind_gain_pct'] = {k: round(100*(J.tpr(d2[10*i:10*i + 10])/J.tpr(L.base[24][10*i:10*i + 10]) - 1), 2) for i, k in enumerate(kinds)}
(C.HERE/'small_lm_checks.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
