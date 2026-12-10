#!/usr/bin/env python3
"""Card H34: where does the three-evidence judge still lose the branch?  A look at saved cases, one thread, a minute.

Every round ends at the first word the tree does not hold.  Sorted by why: the whole block was right; the answer ended; the
right word was not among the drafter's 16; or it was, and the judge left it out (then by how often the word-pair text has
that word after the one before it).

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/misses.py
"""
import collections, json
import numpy as np
import judge as J, context as C
r, recs, tok = J.r, J.recs, C.tok
J.features = C.features
X, Y, Q = J.examples()
F = np.array([r.fold(q) for q in Q])
nets = {f: J.train(X[F != f], Y[F != f], J.DRAFT + J.PAIR + C.CTX, 0) for f in range(5)}
why, left, depth, shown, rounds = collections.Counter(), collections.Counter(), collections.Counter(), [], 0
for rec in recs:
    T, o, net = rec['tokens'], 0, nets[r.fold(rec['question_id'])]
    while o < len(T):
        t = J.tree(net, rec, o, 23)
        truth, k = T[o + 1:o + 1 + J.S], 0
        while k < len(truth) and tuple(truth[:k + 1]) in t:
            k += 1
        rounds += 1
        if k == J.S:
            why['whole block right'] += 1
        elif k == len(truth):
            why['answer ended'] += 1
        elif truth[k] not in J.slot(rec, o)[0][k]:
            why['right word not in the list of 16'] += 1
        else:
            why['right word in the list, left out'] += 1
            b = truth[k - 1] if k else T[o]
            n = int(J.P._get(J.P.bk, J.P.bn, np.array([b*J.V + truth[k]]))[0])
            left['never' if n == 0 else '1 to 9 times' if n < 10 else '10 times or more'] += 1
            depth[k + 1] += 1
        old = r.tree(J.P, rec['ids'][o], rec['lp'][o], 23, 32, 0., 0., None, T[o])
        k0 = 0
        while k0 < len(truth) and tuple(truth[:k0 + 1]) in old:
            k0 += 1
        if k - k0 >= 3 and k <= 7:
            path = tuple(truth[:k0])
            alive = sorted((p for p in old if len(p) == k0 + 1 and p[:k0] == path), key=lambda p: -rec['lp'][o][k0][rec['ids'][o][k0].index(p[-1])])
            shown.append((k - k0, rec['question_id'], tok.decode(T[max(0, o - 14):o + 1]), k0, k, [tok.decode([x]) for x in truth[:k + 1]],
                          [tok.decode([p[-1]]) for p in alive][:4], [(tok.decode([x]), round(float(np.exp(y)), 2)) for x, y in list(zip(rec['ids'][o][k0], rec['lp'][o][k0]))[:4]]))
        o += k + 1
out = {'rounds': rounds, 'round_ends_pct': {a: round(100*n/rounds, 1) for a, n in why.most_common()}, 'left_out_by_pair_count_pct': {a: round(100*n/sum(left.values()), 1) for a, n in left.most_common()},
       'left_out_by_position_pct': {str(a): round(100*depth[a]/sum(depth.values()), 1) for a in sorted(depth)}}
(C.HERE/'misses.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
for s in sorted(shown, key=lambda s: (-s[0], s[1]))[:22]:
    print(s)
