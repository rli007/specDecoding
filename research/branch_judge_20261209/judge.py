#!/usr/bin/env python3
"""Card H34, rung 1: train a tiny judge of tree branches and replay it.  Saved data, one CPU thread, minutes.

The judge scores every candidate of a slot given the branch it sits on, as P(this is the target's next word | the branch
so far is right), over the drafter's top 16 words plus "none of them".  Two hidden layers of 32.  Trained by cross-entropy
on every position of the 80 saved NF4 answers where the true branch is still among the candidates; five folds by prompt
(fold = (id % 10) // 2), so no prompt is judged by a network that saw it.  The tree is the best rows-1 branches by the
product of the judge's scores.  Nothing is tuned: width, epochs and learning rate were fixed before the first run.

  ddtree     today's tree                          table   word-pattern table, paper constants (card H06)
  judge      both kinds of evidence                no_pairs   drafter evidence only (about C2T)      pairs_only   the reverse

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/judge.py
"""
import heapq, json, math, random, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'path_prior_20261208'))
import replay as r  # noqa: E402
torch.set_num_threads(1)
P, recs, price = r.Prior(r.ROOT/'run_logs/path_prior_20261208/answers_10000.npz'), r.load(), r.price
M, S, V, EPOCHS, SEEDS = 16, r.SLOTS, r.V, 12, (0, 1, 2)
DRAFT, PAIR = list(range(0, 9)), list(range(9, 17))            # feature columns
_pair = {}


def pair(a, b, c):
    """Word-pair evidence for candidates c after words a, b.  a may be None."""
    key = (a, b, c.tobytes())
    if key not in _pair:
        p1 = P.p1[c]
        n2 = P._get(P.bk, P.bn, b*V + c)
        p2 = (n2 + r.B2*p1)/(P.b_ctx[b] + r.B2)
        n3, ctx = np.zeros(len(c)), 0.0
        if a is not None:
            ab = a*V + b
            j = np.searchsorted(P.t_ctx_k, ab)
            ctx = P.t_ctx_n[j] if j < len(P.t_ctx_k) and P.t_ctx_k[j] == ab else 0.0
            n3 = P._get(P.tk, P.tn, ab*V + c)
        p3 = (n3 + r.B3*p2)/(ctx + r.B3)
        rest = max(1 - p3.sum(), 1e-4)
        out = np.zeros((len(c) + 1, 8), np.float32)
        out[:-1, 0], out[-1, 0] = np.log(p3), math.log(rest)                            # how often this word, after these two
        out[:-1, 1], out[:-1, 2] = np.clip(np.log(p3/p1), -10, 10), np.clip(np.log(p2/p1), -10, 10)
        out[:-1, 3], out[:-1, 4] = n2 == 0, n3 == 0
        out[:, 5], out[:, 6] = math.log1p(P.b_ctx[b]), math.log1p(ctx)
        out[:-1, 7] = np.log(p1)
        _pair[key] = out
    return _pair[key]


def slot(rec, o):
    """Per slot of the block at offset o: candidate ids, and the drafter features that do not depend on the branch."""
    key = (rec['question_id'], o)
    if key not in _slot:
        ids, lp = np.array(rec['ids'][o])[:, :M].astype(np.int64), np.array(rec['lp'][o], np.float64)
        rest = np.maximum(1 - np.exp(lp).sum(1), 1e-4)
        ent = -(np.exp(lp)*lp).sum(1) - rest*np.log(rest)
        rest16 = np.maximum(1 - np.exp(lp[:, :M]).sum(1), 1e-4)
        f = np.zeros((S, M + 1, 9), np.float32)
        f[:, :M, 0], f[:, M, 0] = lp[:, :M], np.log(rest16)
        f[:, :M, 1] = np.arange(M)/M
        f[:, :M, 2] = lp[:, :M] - lp[:, :1]
        f[:, :, 3], f[:, :, 4] = ent[:, None], np.arange(S)[:, None]/S
        f[:, M, 5] = 1
        _slot[key] = ids, f, lp
    return _slot[key]


_slot = {}


def features(rec, o, k, a, b, spine, plp, prank):
    """All evidence for slot k on a branch whose last two words are a, b.  plp, prank: the drafter's score and rank of b."""
    ids, f, _ = slot(rec, o)
    x = np.concatenate([f[k], pair(a, b, ids[k])], 1)
    x[:, 6], x[:, 7], x[:, 8] = spine, plp, prank/M
    return x


def examples():
    X, Y, Q = [], [], []
    for rec in recs:
        T = rec['tokens']
        for o in range(len(T) - 1):
            ids, _, lp = slot(rec, o)
            a, b, spine, plp, pr = (T[o - 1] if o else None), T[o], 1.0, 0.0, 0
            for k in range(min(S, len(T) - o - 1)):
                w = np.nonzero(ids[k] == T[o + 1 + k])[0]
                X.append(features(rec, o, k, a, b, spine, plp, pr))
                Y.append(int(w[0]) if len(w) else M)
                Q.append(rec['question_id'])
                if not len(w):
                    break
                a, b, plp, pr = b, T[o + 1 + k], float(lp[k, w[0]]), int(w[0])
                spine = float(spine and pr == 0)
    return np.stack(X), np.array(Y), np.array(Q)


def train(X, Y, cols, seed):
    torch.manual_seed(seed)
    x, y = torch.tensor(X[:, :, cols]), torch.tensor(Y)
    mu, sd = x.reshape(-1, len(cols)).mean(0), x.reshape(-1, len(cols)).std(0) + 1e-6
    x = (x - mu)/sd
    net = torch.nn.Sequential(torch.nn.Linear(len(cols), 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, 1))
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    steps = EPOCHS*math.ceil(len(y)/512)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    for _ in range(EPOCHS):
        for i in torch.randperm(len(y)).split(512):
            loss = torch.nn.functional.cross_entropy(net(x[i])[..., 0], y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
    W = [(m.weight.detach().numpy().T, m.bias.detach().numpy()) for m in net if isinstance(m, torch.nn.Linear)]
    return (mu.numpy(), sd.numpy(), W, np.array(cols))


def judge(net, x):
    """log P of each candidate (the "none" row is dropped)."""
    mu, sd, W, cols = net
    h = (x[:, cols] - mu)/sd
    for i, (w, b) in enumerate(W):
        h = h @ w + b
        if i < 2:
            h = np.maximum(h, 0)
    h = h[:, 0] - h.max()
    return (h - math.log(np.exp(h).sum()))[:-1]


def tree(net, rec, o, budget):
    ids, _, lp = slot(rec, o)
    T = rec['tokens']

    def kids(k, a, b, spine, plp, pr):
        s = judge(net, features(rec, o, k, a, b, spine, plp, pr))
        return [(float(s[j]), int(j)) for j in np.argsort(-s, kind='stable')]
    chosen, first = set(), kids(0, T[o - 1] if o else None, T[o], 1.0, 0.0, 0)
    heap, n = [(-first[0][0], 0, (), 1.0, 0, first)], 1           # (cost, tie, parent words, parent on spine, sibling index, siblings)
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
            ch = kids(k + 1, toks[-2] if k else T[o], toks[-1], sp, float(lp[k, j]), j)
            heapq.heappush(heap, (cost - ch[0][0], n, toks, sp, 0, ch))
            n += 1
    return chosen


def run(nets, rec, rows):
    T, o, rounds, net = rec['tokens'], 0, 0, nets[r.fold(rec['question_id'])]
    while o < len(T):
        o += r.accepted(tree(net, rec, o, rows - 1), T[o + 1:o + 1 + S])
        rounds += 1
    return len(T), rounds


tpr = lambda d: sum(t for t, _ in d)/sum(n for _, n in d)


def main():
    t0 = time.time()
    X, Y, Q = examples()
    F = np.array([r.fold(q) for q in Q])
    print('examples', len(Y), 'true word among the 16 candidates %.3f' % (Y < M).mean(), 'seconds', round(time.time() - t0), flush=True)
    R = price.REFERENCE
    base = {rows: [r.replay(P, rec, rows, ('ddtree',)) for rec in recs] for rows in r.ROWS}
    table = {rows: [r.replay(P, rec, rows, ('t', 16, .3, .6, False)) for rec in recs] for rows in r.ROWS}
    arms = {'judge': DRAFT + PAIR, 'no_pairs': DRAFT, 'pairs_only': PAIR + [4, 5]}
    out = {'prompts': len(recs), 'examples': len(Y), 'weights': (len(DRAFT + PAIR) + 1)*32 + 33*32 + 33, 'folds': 5, 'arms': {}, 'seeds': {}, 'held_out_first_choice_right_pct': {}}
    got = {}
    for name, cols in arms.items():
        for seed in (SEEDS if name == 'judge' else SEEDS[:1]):
            nets = {f: train(X[F != f], Y[F != f], cols, seed) for f in range(5)}
            for rows in (r.ROWS if seed == 0 else (24,)):
                got[name, rows, seed] = [run(nets, rec, rows) for rec in recs]
                print(name, rows, seed, round(tpr(got[name, rows, seed]), 4), 'ddtree', round(tpr(base[rows]), 4), 'table', round(tpr(table[rows]), 4), round(time.time() - t0), 's', flush=True)
            if seed == 0:
                hit = [np.argmax(judge(nets[F[i]], X[i])) == Y[i] for i in range(0, len(Y), 5) if Y[i] < M]
                out['held_out_first_choice_right_pct'][name] = round(100*float(np.mean(hit)), 2)
    out['held_out_first_choice_right_pct']['drafter'] = round(100*float(np.mean([Y[i] == 0 for i in range(0, len(Y), 5) if Y[i] < M])), 2)
    b24 = price.verify_ms(R, 24)[0] + price.dflash_draft_ms(R, 13)[0]
    for rows in r.ROWS:
        ms = price.verify_ms(R, rows)[0] + price.dflash_draft_ms(R, 13)[0]
        for name, d, extra in [('ddtree', base[rows], 0.0), ('table', table[rows], .5)] + [(n, got[n, rows, 0], .5) for n in arms]:
            lo, hi = r.bootstrap(list(zip(d, base[rows])))
            row = {'tokens_per_round': round(tpr(d), 4), 'gain_vs_ddtree_pct': round(100*(tpr(d)/tpr(base[rows]) - 1), 2), 'lo95': round(lo, 2), 'hi95': round(hi, 2),
                   'tokens_per_s': round(1000*tpr(d)/(ms + extra), 3), 'tokens_per_s_gain_vs_ddtree24_pct': round(100*(tpr(d)/(ms + extra)/(tpr(base[24])/b24) - 1), 2)}
            if name in arms:
                lo, hi = r.bootstrap(list(zip(d, table[rows])))
                row['over_table_pct'], row['over_table_lo95'], row['over_table_hi95'] = round(100*(tpr(d)/tpr(table[rows]) - 1), 2), round(lo, 2), round(hi, 2)
                row['points_over_table'] = round(row['gain_vs_ddtree_pct'] - out['arms'][f'table_{rows}']['gain_vs_ddtree_pct'], 2)
            out['arms'][f'{name}_{rows}'] = row
    out['seeds'] = {str(s): round(100*(tpr(got['judge', 24, s])/tpr(base[24]) - 1), 2) for s in SEEDS}
    j = out['arms']['judge_24']
    out['kill_rule_met'] = bool(j['points_over_table'] < 1 or j['over_table_lo95'] <= 0)
    out['seconds'] = round(time.time() - t0)
    (HERE/'judge.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
