#!/usr/bin/env python3
"""Card H34: checks on judge.py.  Saved data, one CPU thread, minutes.

  same_total     are the drafter-evidence-only judge and today's tree the same decoder, or equal by chance?
  structure      every tree is closed under parents, has rows-1 nodes, and holds only candidates of its slots
  second_replay  words per round recounted by other code: rebuild each network's scores with torch, grow the tree by
                 repeatedly taking the best open node from a plain list, walk the answer
  shuffled       trained on shuffled answers within each example (the judge should learn nothing useful)
  by_category    a judge never trained on the kind of question it is scored on (8 kinds), exploratory
  linear         the same evidence with no hidden layers (18 weights), exploratory
  no_first       the judge leaves the first guessed word to the drafter, as the table does, exploratory

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/checks.py
"""
import json, math
from pathlib import Path
import numpy as np, torch
import judge as J
r, recs = J.r, J.recs
X, Y, Q = J.examples()
cols = J.DRAFT + J.PAIR
fold = lambda q: r.fold(q)
out, rows = {}, 24
base = [r.replay(J.P, rec, rows, ('ddtree',)) for rec in recs]
table = [r.replay(J.P, rec, rows, ('t', 16, .3, .6, False)) for rec in recs]
F = np.array([fold(q) for q in Q])
pct = lambda d, b=base: round(100*(J.tpr(d)/J.tpr(b) - 1), 2)

nets = {f: J.train(X[F != f], Y[F != f], cols, 0) for f in range(5)}
main = [J.run(nets, rec, rows) for rec in recs]
out['judge_again_gain_pct'] = pct(main)
nd = {f: J.train(X[F != f], Y[F != f], J.DRAFT, 0) for f in range(5)}
dr = [J.run(nd, rec, rows) for rec in recs]
out['same_total'] = {'rounds': [sum(n for _, n in dr), sum(n for _, n in base)], 'prompts_with_different_rounds': sum(a != b for a, b in zip(dr, base))}

bad = trees = rounds = words = 0
def slow_tree(net, rec, o, budget):
    """Second implementation: scores with torch, plain list instead of a heap."""
    mu, sd, W, c = net
    ids, _, lp = J.slot(rec, o)
    T = rec['tokens']
    layers = [(torch.tensor(w.T, dtype=torch.float64), torch.tensor(b, dtype=torch.float64)) for w, b in W]

    def score(k, a, b, spine, plp, pr):
        h = torch.tensor(((J.features(rec, o, k, a, b, spine, plp, pr)[:, c] - mu)/sd).astype(np.float64))
        for i, (w, bb) in enumerate(layers):
            h = torch.nn.functional.linear(h, w, bb)
            h = torch.relu(h) if i < len(layers) - 1 else h
        return torch.log_softmax(h[:, 0], 0)[:-1].tolist()
    open_ = [(v, (int(ids[0][j]),), (j,)) for j, v in enumerate(score(0, T[o - 1] if o else None, T[o], 1.0, 0.0, 0))]
    got = []
    while open_ and len(got) < budget:
        i = max(range(len(open_)), key=lambda i: open_[i][0])
        v, toks, js = open_.pop(i)
        got.append(toks)
        k = len(toks)
        if k < J.S:
            a = toks[-2] if k > 1 else T[o]
            for j, s in enumerate(score(k, a, toks[-1], float(all(x == 0 for x in js)), float(lp[k - 1, js[-1]]), js[-1])):
                open_.append((v + s, toks + (int(ids[k][j]),), js + (j,)))
    return set(got)


for rec in recs[::4]:
    T, o, net = rec['tokens'], 0, nets[fold(rec['question_id'])]
    while o < len(T):
        t = slow_tree(net, rec, o, rows - 1)
        fast = J.tree(net, rec, o, rows - 1)
        ids = J.slot(rec, o)[0]
        bad += any(p[:-1] and p[:-1] not in fast for p in fast) or len(fast) != rows - 1 or any(p[i] not in ids[i] for p in fast for i in range(len(p)))
        trees += 1
        k = 0
        while k < min(J.S, len(T) - o - 1) and tuple(T[o + 1:o + 2 + k]) in t:
            k += 1
        o, rounds = o + k + 1, rounds + 1
    words += len(T)
sub = [main[i] for i in range(0, len(recs), 4)]
out['structure'] = {'trees': trees, 'broken': int(bad)}
out['second_replay'] = {'prompts': len(sub), 'tokens_per_round': round(words/rounds, 4), 'judge_py': round(J.tpr(sub), 4)}

rng = np.random.default_rng(0)
Ys = np.array([rng.integers(0, 17) for _ in Y])
ns = {f: J.train(X[F != f], Ys[F != f], cols, 0) for f in range(5)}
out['shuffled_gain_pct'] = pct([J.run(ns, rec, rows) for rec in recs])

C = (Q - 81)//10
nc = {c: J.train(X[C != c], Y[C != c], cols, 0) for c in range(8)}
d = [J.run({fold(rec['question_id']): nc[(rec['question_id'] - 81)//10]}, rec, rows) for rec in recs]
out['by_category_gain_pct'], out['by_category_points_over_table'] = pct(d), round(pct(d) - pct(table), 2)
kinds = ['writing', 'roleplay', 'reasoning', 'math', 'coding', 'extraction', 'stem', 'humanities']
out['gain_by_kind_pct'] = {k: [round(100*(J.tpr(main[10*i:10*i + 10])/J.tpr(base[10*i:10*i + 10]) - 1), 2), round(100*(J.tpr(table[10*i:10*i + 10])/J.tpr(base[10*i:10*i + 10]) - 1), 2)] for i, k in enumerate(kinds)}


def linear(x, y):
    torch.manual_seed(0)
    x, y = torch.tensor(x), torch.tensor(y)
    mu, sd = x.reshape(-1, x.shape[-1]).mean(0), x.reshape(-1, x.shape[-1]).std(0) + 1e-6
    x = (x - mu)/sd
    net = torch.nn.Linear(x.shape[-1], 1)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-2)
    for _ in range(J.EPOCHS):
        for i in torch.randperm(len(y)).split(512):
            opt.zero_grad()
            torch.nn.functional.cross_entropy(net(x[i])[..., 0], y[i]).backward()
            opt.step()
    w, b = net.weight.detach().numpy().T, net.bias.detach().numpy()
    return mu.numpy(), sd.numpy(), w, b


lin = {f: linear(X[F != f], Y[F != f]) for f in range(5)}
keep = J.judge
def lin_judge(net, x):
    mu, sd, w, b = net
    h = (((x - mu)/sd) @ w + b)[:, 0]
    h = h - h.max()
    return (h - math.log(np.exp(h).sum()))[:-1]
J.judge = lin_judge
out['linear_gain_pct'] = pct([J.run(lin, rec, rows) for rec in recs])
J.judge = keep
orig = J.features
def first_plain(rec, o, k, *a):
    x = orig(rec, o, k, *a)
    J._first = (k == 0, x[:-1, 0].astype(np.float64))
    return x
J.features = first_plain
J.judge = lambda net, x: J._first[1] if J._first[0] else keep(net, x)
out['no_first_gain_pct'] = pct([J.run(nets, rec, rows) for rec in recs])
(Path(__file__).resolve().parent/'checks.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
