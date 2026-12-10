#!/usr/bin/env python3
"""Card H37: call the squeezed 1B chooser only in the rounds where it should pay.  Saved data, one thread, minutes.

At every position both trees are built out of fold, as in chooser_judge.py: the tiny judge's 23 guesses, and the chooser's 23
(4 bits, 128 words of memory, 63 guesses read, 28.08 ms).  The gate, a small boosted-tree regressor, sees only what is known
before a call: the tiny judge's own chances, the drafter's, and how the last round went.  It guesses the extra words a call
would win; the call is made when that beats speed x 28.08 ms, with the speed taken from the training prompts.

  always    call every round        never   the tiny judge alone       gate   as above
  knows     a gate that knows the true extra words (the ceiling)       random   calls as often as the gate, at random

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/gate.py
"""
import heapq, json, math, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import judge as J, context as C, small_lm_judge as L, chooser_judge as H
r, recs, S, M, price = J.r, J.recs, J.S, J.M, J.price
R = price.REFERENCE
BASE = price.verify_ms(R, 24)[0] + price.dflash_draft_ms(R, 13)[0]
CALL = H.ms(4, 16, 128, 64)
ROUND = BASE + .5


def scored_tree(net, rec, o, budget):
    """The tiny judge's guesses in the order picked, each with its chance of being accepted."""
    ids, _, lp = J.slot(rec, o)
    T = rec['tokens']

    def kids(k, a, b, spine, plp, pr):
        s = J.judge(net, C.features(rec, o, k, a, b, spine, plp, pr))
        return [(float(s[j]), int(j)) for j in np.argsort(-s, kind='stable')]
    got, first = [], kids(0, T[o - 1] if o else None, T[o], 1.0, 0.0, 0)
    heap, n = [(-first[0][0], 0, (), 1.0, 0, first)], 1
    while heap and len(got) < budget:
        cost, _, pre, spine, i, sib = heapq.heappop(heap)
        s, j = sib[i]
        k = len(pre)
        toks = pre + (int(ids[k][j]),)
        got.append((toks, math.exp(-cost)))
        if i + 1 < len(sib):
            heapq.heappush(heap, (cost + s - sib[i + 1][0], n, pre, spine, i + 1, sib))
            n += 1
        if k + 1 < S:
            sp = float(spine and j == 0)
            ch = kids(k + 1, toks[-2] if k else T[o], toks[-1], sp, float(lp[k, j]), j)
            heapq.heappush(heap, (cost - ch[0][0], n, toks, sp, 0, ch))
            n += 1
    return got


def walk(tree, T, o):
    k = 0
    while k < S and o + 1 + k < len(T) and tuple(T[o + 1:o + 2 + k]) in tree:
        k += 1
    return k


def main():
    t0 = time.time()
    L.load('chooser_b4_m128')
    X, Y, Q = L.examples()
    F = np.array([r.fold(q) for q in Q])
    three = {f: J.train(X[F != f], Y[F != f], L.THREE, 0) for f in range(5)}
    four = {f: J.train(X[F != f], Y[F != f], L.THREE + L.LM, 0) for f in range(5)}
    A = {}                                                       # (question, position) -> features, words won by the judge, by the chooser
    for rec in recs:
        q, T, f = rec['question_id'], rec['tokens'], r.fold(rec['question_id'])
        for o in range(len(T) - 1):
            got = scored_tree(three[f], rec, o, 63)
            p = np.array([x for _, x in got])
            d = np.array([len(x) for x, _ in got])
            lp = J.slot(rec, o)[2]
            feats = [p[:23].sum(), p.sum(), p[0], p[:23].min(), p[d == 1].sum(), (d[:23] == 1).sum(), d[:23].max(), p[d == 2].sum(), p[d == 3].sum(), p[d >= 4].sum(),
                     *np.exp(lp[:4, 0]), o]
            A[q, o] = feats, walk({x for x, _ in got[:23]}, T, o), walk(L.tree(four[f], rec, o, 23), T, o)
    print('trees built', round(time.time() - t0), 's', flush=True)

    def replay(rec, call):
        """(words, ms, calls, rounds); call(question, position, words won last round) says whether to ask the chooser."""
        q, T, o, ms, calls, n, last = rec['question_id'], rec['tokens'], 0, 0.0, 0, 0, 4.0
        while o < len(T):
            ms, n = ms + ROUND, n + 1
            k = 0
            if o < len(T) - 1:
                use = call(q, o, last)
                calls, ms = calls + use, ms + use*CALL
                k = A[q, o][2 if use else 1]
            last = k + 1
            o += k + 1
        return len(T), ms, calls, n
    rate = lambda d: sum(x[0] for x in d)/sum(x[1] for x in d)
    always = [replay(rec, lambda q, o, l: True) for rec in recs]
    never = [replay(rec, lambda q, o, l: False) for rec in recs]
    # rounds as they fall when the chooser is always called give the "last round" feature; every position is a training row
    rows = []
    for rec in recs:
        q = rec['question_id']
        for o in range(len(rec['tokens']) - 1):
            rows.append((q, o, *A[q, o]))
    GX = np.array([x[2] for x in rows], float)
    GY = np.array([x[4] - x[3] for x in rows], float)
    GF = np.array([r.fold(x[0]) for x in rows])
    pred, limit = {}, {}
    for f in range(5):
        m = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=.08, min_samples_leaf=50, random_state=0).fit(GX[GF != f], GY[GF != f])
        for x, v in zip([x for x, g in zip(rows, GF) if g == f], m.predict(GX[GF == f])):
            pred[x[0], x[1]] = v
        limit[f] = rate([d for d, rec in zip(always, recs) if r.fold(rec['question_id']) != f])*CALL
    gate = [replay(rec, lambda q, o, l: pred[q, o] > limit[r.fold(q)]) for rec in recs]
    knows = [replay(rec, lambda q, o, l: A[q, o][2] - A[q, o][1] > limit[r.fold(q)]) for rec in recs]
    share = sum(x[2] for x in gate)/sum(x[3] for x in gate)
    rng = np.random.default_rng(0)
    coin = [replay(rec, lambda q, o, l: rng.random() < share) for rec in recs]
    today = [(t, n*BASE) for t, n in L.base[24]]
    boot = lambda a, b: [round(v, 2) for v in r.bootstrap([((x[0], x[1]), (y[0], y[1])) for x, y in zip(a, b)])]
    out = {'call_ms': round(CALL, 2), 'extra_words_a_call_must_win': {str(k): round(v, 3) for k, v in limit.items()}, 'extra_words_a_call_wins': round(float(GY.mean()), 3),
           'calls_that_win_nothing_pct': round(100*float((GY <= 0).mean()), 1), 'guess_against_truth_correlation': round(float(np.corrcoef([pred[x[0], x[1]] for x in rows], GY)[0, 1]), 3), 'arms': {}}
    for name, d in (('never', never), ('always', always), ('gate', gate), ('knows', knows), ('random', coin)):
        a = {'called_pct': round(100*sum(x[2] for x in d)/sum(x[3] for x in d), 1), 'words_a_round': round(sum(x[0] for x in d)/sum(x[3] for x in d), 4),
             'tokens_per_s_gain_pct': round(100*(rate(d)/rate(today) - 1), 2), 'ci': boot(d, today)}
        if name not in ('always',):
            a['points_over_always'] = round(100*(rate(d) - rate(always))/rate(today), 2)
            a['over_always_pct'], a['over_always_ci'] = round(100*(rate(d)/rate(always) - 1), 2), boot(d, always)
        out['arms'][name] = a
    # check: the best cutoff chosen after the fact, so the most this gate could give
    sweep = {}
    for c in (-1, 0, .2, .3, .4, .5, .6, .7, .8, 1, 1.2):
        d = [replay(rec, lambda q, o, l: pred[q, o] > c) for rec in recs]
        sweep[str(c)] = [round(100*sum(x[2] for x in d)/sum(x[3] for x in d), 1), round(100*(rate(d)/rate(today) - 1), 2)]
    out['cutoffs_called_pct_and_gain'] = sweep
    out['best_cutoff_points_over_always'] = round(max(v[1] for v in sweep.values()) - out['arms']['always']['tokens_per_s_gain_pct'], 2)
    both = [(x[3], x[4]) for x in rows]
    out['same_words_pct'] = round(100*sum(a == b for a, b in both)/len(both), 1)
    out['chooser_worse_pct'] = round(100*sum(b < a for a, b in both)/len(both), 1)
    g = out['arms']['gate']
    out['drop_rule_met'] = bool(g['points_over_always'] < 1 or g['over_always_ci'][0] <= 0)
    out['seconds'] = round(time.time() - t0)
    (C.HERE/'gate.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
