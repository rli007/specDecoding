#!/usr/bin/env python3
"""Card H34: how much can a small language model add to the judge?  Saved scores (small_lm_modal.py), one thread, minutes.

Each model read the question, the answer so far and the three-evidence judge's 63 guesses.  Its probability of every next
word joins the judge as a fourth evidence; branches may grow only from those 63 guesses.  Same 80 prompts, folds, seeds and
training as judge.py.  `free` charges the model nothing (the ceiling); `charged` adds the time to stream its numbers once a
round at 4 bits and 32 GB/s.

  three                 drafter + word pairs + text so far
  <model>               the same + the model              <model>_no_table    without the word-pair table
  <model>_alone         drafter + the model only

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/small_lm_judge.py
"""
import heapq, json, time
import numpy as np, torch
import judge as J, context as C
r, recs, price, M, S = J.r, J.recs, J.price, J.M, J.S
RUN = r.ROOT/'run_logs/branch_judge_20261209'
POOL = torch.load(RUN/'pool.pt', weights_only=True)
INFO = json.loads((C.HERE/'small_lm_run.json').read_text())
MODELS = [m for m in INFO if (RUN/f'{m}.npz').exists()]
LM = list(range(25, 29))
NODE = {}
for q, z in POOL.items():
    NODE[q] = []
    for par, wrd in zip(z['parent'].tolist(), z['word'].tolist()):
        path, where = [], {}
        for i, (a, w) in enumerate(zip(par, wrd)):
            path.append((path[a] if a >= 0 else ()) + (w,))
            where[path[i]] = i
        NODE[q].append(where)
SCORE = {}


def load(name):
    f = np.load(RUN/f'{name}.npz')
    SCORE.clear()
    SCORE.update({k: f[k].astype(np.float32) for k in f.files})


def lm_evidence(lp):
    """Log P of the 16 candidates, the lead over the best of them, the chance it is none of them, and the favourite."""
    out = np.zeros((M + 1, 4), np.float32)
    rest = np.log(max(1 - float(np.exp(lp).sum()), 1e-4))
    out[:M, 0], out[M, 0] = lp, rest
    out[:M, 1], out[:M, 3] = lp - lp.max(), lp == lp.max()
    out[:, 2] = rest
    return out


def features(rec, o, k, path, spine, plp, pr, lp):
    T = rec['tokens']
    b = path[-1] if path else T[o]
    a = path[-2] if len(path) > 1 else (T[o] if path else (T[o - 1] if o else None))
    return np.concatenate([C.features(rec, o, k, a, b, spine, plp, pr), lm_evidence(lp)], 1)


def examples():
    X, Y, Q = [], [], []
    for rec in recs:
        T, true = rec['tokens'], SCORE[f'true_{rec["question_id"]}']
        for o in range(len(T) - 1):
            ids, _, lp = J.slot(rec, o)
            path, spine, plp, pr = (), 1.0, 0.0, 0
            for k in range(min(S, len(T) - o - 1)):
                w = np.nonzero(ids[k] == T[o + 1 + k])[0]
                X.append(features(rec, o, k, path, spine, plp, pr, true[o, k]))
                Y.append(int(w[0]) if len(w) else M)
                Q.append(rec['question_id'])
                if not len(w):
                    break
                path, plp, pr = path + (T[o + 1 + k],), float(lp[k, w[0]]), int(w[0])
                spine = float(spine and pr == 0)
    return np.stack(X), np.array(Y), np.array(Q)


def tree(net, rec, o, budget):
    q = rec['question_id']
    ids, _, lp = J.slot(rec, o)
    after, where, root = SCORE[f'after_{q}'][o], NODE[q][o], SCORE[f'true_{q}'][o, 0]

    def kids(k, path, spine, plp, pr):
        s = J.judge(net, features(rec, o, k, path, spine, plp, pr, after[where[path]] if path else root))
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
        if k + 1 < S and toks in where:                          # the model only read the 63 guesses
            sp = float(spine and j == 0)
            ch = kids(k + 1, toks, sp, float(lp[k, j]), j)
            heapq.heappush(heap, (cost - ch[0][0], n, toks, sp, 0, ch))
            n += 1
    return chosen


def run(nets, rec, rows):
    T, o, rounds, net = rec['tokens'], 0, 0, nets[r.fold(rec['question_id'])]
    while o < len(T):
        o += r.accepted(tree(net, rec, o, rows - 1), T[o + 1:o + 1 + S]) if o < len(T) - 1 else 1
        rounds += 1
    return len(T), rounds


THREE = J.DRAFT + J.PAIR + C.CTX
base = {n: [r.replay(J.P, rec, n, ('ddtree',)) for rec in recs] for n in r.ROWS}


def main():
    t0, got, first = time.time(), {}, {}
    for name in MODELS:
        load(name)
        X, Y, Q = examples()
        F = np.array([r.fold(q) for q in Q])
        arms = {name: THREE + LM, f'{name}_no_table': J.DRAFT + C.CTX + LM, f'{name}_alone': J.DRAFT + LM}
        if name == MODELS[0]:
            arms = {'three': THREE, **arms}
        for arm, cols in arms.items():
            for seed in (J.SEEDS if arm in ('three', name) else J.SEEDS[:1]):
                nets = {f: J.train(X[F != f], Y[F != f], cols, seed) for f in range(5)}
                if seed == 0:
                    hit = [np.argmax(J.judge(nets[F[i]], X[i])) == Y[i] for i in range(0, len(Y), 5) if Y[i] < M]
                    first[arm] = round(100*float(np.mean(hit)), 2)
                for n in (r.ROWS if seed == 0 else (24,)):
                    got[arm, n, seed] = [run(nets, rec, n) for rec in recs]
                    print(arm, n, seed, round(J.tpr(got[arm, n, seed]), 4), round(time.time() - t0), 's', flush=True)
        first[name + '_model_alone_picks_right'] = round(100*float(np.mean(X[Y < M][:, :M, 25].argmax(1) == Y[Y < M])), 2)
    R = price.REFERENCE
    b24 = J.tpr(base[24])/(price.verify_ms(R, 24)[0] + price.dflash_draft_ms(R, 13)[0])
    out = {'prompts': len(recs), 'models': {m: {'numbers': INFO[m]['numbers'], 'ms_a_round': round(INFO[m]['numbers']*.5/price.REFERENCE.gbps/1e6, 2) if hasattr(price.REFERENCE, 'gbps') else round(INFO[m]['numbers']*.5/32e6, 2)} for m in MODELS},
           'held_out_first_choice_right_pct': first, 'arms': {}}
    for (arm, n, seed), d in got.items():
        if seed:
            continue
        m = next((m for m in MODELS if arm.startswith(m)), None)
        ms = price.verify_ms(R, n)[0] + price.dflash_draft_ms(R, 13)[0] + .5
        lo, hi = r.bootstrap(list(zip(d, base[n])))
        row = {'tokens_per_round': round(J.tpr(d), 4), 'gain_vs_ddtree_pct': round(100*(J.tpr(d)/J.tpr(base[n]) - 1), 2), 'lo95': round(lo, 2), 'hi95': round(hi, 2),
               'free_tokens_per_s_gain_pct': round(100*(J.tpr(d)/ms/b24 - 1), 2)}
        if m:
            row['charged_tokens_per_s_gain_pct'] = round(100*(J.tpr(d)/(ms + out['models'][m]['ms_a_round'])/b24 - 1), 2)
            ref = got['three', n, 0]
            lo, hi = r.bootstrap(list(zip(d, ref)))
            row.update(over_three_pct=round(100*(J.tpr(d)/J.tpr(ref) - 1), 2), over_three_lo95=round(lo, 2), over_three_hi95=round(hi, 2),
                       points_over_three=round(100*(J.tpr(d) - J.tpr(ref))/J.tpr(base[n]), 2))
        out['arms'][f'{arm}_{n}'] = row
    out['seeds_points_over_three'] = {m: [round(100*(J.tpr(got[m, 24, s]) - J.tpr(got['three', 24, s]))/J.tpr(base[24]), 2) for s in J.SEEDS] for m in MODELS}
    p = out['arms'][f'{MODELS[0]}_24']['points_over_three']
    out['verdict'] = 'worth building' if p >= 4 else 'drop small models' if p < 2 else 'owner decides'
    out['seconds'] = round(time.time() - t0)
    (C.HERE/'small_lm_judge.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: v for k, v in out.items() if k != 'arms'}, indent=1))
    for a, v in out['arms'].items():
        print(a, v)


if __name__ == '__main__':
    main()
