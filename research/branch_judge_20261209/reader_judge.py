#!/usr/bin/env python3
"""Card H34: the reader (reader_train.py) as a fourth evidence for the judge, and as a replacement for the word-pair table.
Saved data, one thread, minutes.  Same 80 prompts, folds, seeds and training as judge.py and context.py.

  three          drafter + word pairs + text so far (context.py; must give the same numbers)
  four           the same + the reader
  reader_only    drafter + text so far + reader: no word-pair table on the chip

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/reader_judge.py
"""
import heapq, json, math, time
import numpy as np
import judge as J, context as C
r, recs, price, M, S = J.r, J.recs, J.price, J.M, J.S
Z = dict(np.load(r.ROOT/'run_logs/branch_judge_20261209/reader.npz'))
PAD, N = J.V, 4
READ = list(range(25, 29))
_read, _state = {}, {}


def reader(last4, c):
    """Reader evidence for candidates c after the last four words: its score, its lead over the best of them, its score over
    the word's own frequency, and which is its favourite.  The "none" row carries the best score."""
    key = (last4, c.tobytes())
    if key not in _read:
        if last4 not in _state:
            h = Z['ein'][list(last4)].reshape(-1)
            _state[last4] = Z['w1'] @ np.maximum(Z['w0'] @ h + Z['b0'], 0) + Z['b1']
        s = Z['eout'][c] @ _state[last4] + Z['bias'][c]
        out = np.zeros((len(c) + 1, 4), np.float32)
        out[:-1, 0], out[-1, 0] = s, s.max()
        out[:-1, 1], out[:-1, 2], out[:-1, 3] = s - s.max(), s - Z['bias'][c], s == s.max()
        _read[key] = out
    return _read[key]


def features(rec, o, k, path, spine, plp, pr, read=True):
    """path: the branch's words after the root."""
    T = rec['tokens']
    b = path[-1] if path else T[o]
    a = path[-2] if len(path) > 1 else (T[o] if path else (T[o - 1] if o else None))
    x = C.features(rec, o, k, a, b, spine, plp, pr)
    if not read:
        return x
    last = (PAD,)*N + tuple(T[max(0, o + 1 - N):o + 1]) + tuple(path)
    return np.concatenate([x, reader(last[-N:], J.slot(rec, o)[0][k])], 1)


def examples():
    X, Y, Q = [], [], []
    for rec in recs:
        T = rec['tokens']
        for o in range(len(T) - 1):
            ids, _, lp = J.slot(rec, o)
            path, spine, plp, pr = (), 1.0, 0.0, 0
            for k in range(min(S, len(T) - o - 1)):
                w = np.nonzero(ids[k] == T[o + 1 + k])[0]
                X.append(features(rec, o, k, path, spine, plp, pr))
                Y.append(int(w[0]) if len(w) else M)
                Q.append(rec['question_id'])
                if not len(w):
                    break
                path, plp, pr = path + (T[o + 1 + k],), float(lp[k, w[0]]), int(w[0])
                spine = float(spine and pr == 0)
    return np.stack(X), np.array(Y), np.array(Q)


def tree(net, rec, o, budget):
    ids, _, lp = J.slot(rec, o)

    def kids(k, path, spine, plp, pr):
        s = J.judge(net, features(rec, o, k, path, spine, plp, pr, read=USES_READER))
        return [(float(s[j]), int(j)) for j in np.argsort(-s, kind='stable')]
    chosen, first = set(), kids(0, (), 1.0, 0.0, 0)
    heap, n = [(-first[0][0], 0, (), 1.0, 0, first)], 1
    while heap and len(chosen) < budget:
        cost, _, pre, spine, i, sib = heapq.heappop(heap)
        s, j = sib[i]
        k = len(pre)
        toks = pre + (int(ids[k][j]),)
        chosen.add(toks)
        if i + 1 < len(sib):
            heapq.heappush(heap, (cost + s - sib[i + 1][0], n, pre, spine, i + 1, sib))
            n += 1
        if k + 1 < S:
            sp = float(spine and j == 0)
            ch = kids(k + 1, toks, sp, float(lp[k, j]), j)
            heapq.heappush(heap, (cost - ch[0][0], n, toks, sp, 0, ch))
            n += 1
    return chosen


def run(nets, rec, rows):
    T, o, rounds, net = rec['tokens'], 0, 0, nets[r.fold(rec['question_id'])]
    while o < len(T):
        o += r.accepted(tree(net, rec, o, rows - 1), T[o + 1:o + 1 + S])
        rounds += 1
    return len(T), rounds


THREE = J.DRAFT + J.PAIR + C.CTX
ARMS = {'three': THREE, 'four': THREE + READ, 'reader_only': J.DRAFT + C.CTX + READ}
USES_READER = True


def main():
    global USES_READER
    t0 = time.time()
    X, Y, Q = examples()
    F = np.array([r.fold(q) for q in Q])
    print('examples', len(Y), round(time.time() - t0), 's', flush=True)
    base = {n: [r.replay(J.P, rec, n, ('ddtree',)) for rec in recs] for n in r.ROWS}
    got, first = {}, {}
    for name, cols in ARMS.items():
        USES_READER = name != 'three'
        for seed in J.SEEDS:
            nets = {f: J.train(X[F != f], Y[F != f], cols, seed) for f in range(5)}
            if seed == 0:
                hit = [np.argmax(J.judge(nets[F[i]], X[i])) == Y[i] for i in range(0, len(Y), 5) if Y[i] < M]
                first[name] = round(100*float(np.mean(hit)), 2)
            for n in (r.ROWS if seed == 0 else (24,)):
                got[name, n, seed] = [run(nets, rec, n) for rec in recs]
                print(name, n, seed, round(J.tpr(got[name, n, seed]), 4), round(time.time() - t0), 's', flush=True)
    R = price.REFERENCE
    b24 = J.tpr(base[24])/(price.verify_ms(R, 24)[0] + price.dflash_draft_ms(R, 13)[0])
    out = {'prompts': len(recs), 'held_out_first_choice_right_pct': first, 'arms': {}}
    for (name, n, seed), d in got.items():
        if seed:
            continue
        ms = price.verify_ms(R, n)[0] + price.dflash_draft_ms(R, 13)[0] + .5
        lo, hi = r.bootstrap(list(zip(d, base[n])))
        row = {'tokens_per_round': round(J.tpr(d), 4), 'gain_vs_ddtree_pct': round(100*(J.tpr(d)/J.tpr(base[n]) - 1), 2), 'lo95': round(lo, 2), 'hi95': round(hi, 2),
               'tokens_per_s_gain_vs_ddtree24_pct': round(100*(J.tpr(d)/ms/b24 - 1), 2)}
        if name != 'three':
            ref = got['three', n, 0]
            lo, hi = r.bootstrap(list(zip(d, ref)))
            row.update(over_three_pct=round(100*(J.tpr(d)/J.tpr(ref) - 1), 2), over_three_lo95=round(lo, 2), over_three_hi95=round(hi, 2),
                       points_over_three=round(100*(J.tpr(d) - J.tpr(ref))/J.tpr(base[n]), 2))
        out['arms'][f'{name}_{n}'] = row
    out['seeds_points_over_three'] = {m: [round(100*(J.tpr(got[m, 24, s]) - J.tpr(got['three', 24, s]))/J.tpr(base[24]), 2) for s in J.SEEDS] for m in ('four', 'reader_only')}
    f, o = out['arms']['four_24'], out['arms']['reader_only_24']
    out['keep_as_fourth'] = bool(f['points_over_three'] >= .5 and f['over_three_lo95'] > 0)
    out['keep_as_replacement'] = bool(o['points_over_three'] >= -.5)
    out['seconds'] = round(time.time() - t0)
    (C.HERE/'reader_judge.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
