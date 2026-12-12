#!/usr/bin/env python3
"""Card H32, rung 1: the 4-bit model writes, the unquantized model checks when the risk is high.  Saved data, a minute.

Exploratory until a decoder is run: designed after seeing extra.py.  48 MT-Bench first turns, 32 GB/s, db08440.
Output would be the unquantized model's own greedy text, so the rival is the unquantized DFlash + DDTree decoder on the
same prompts at its best tree size, given the same cheap 4-bit drafter and charged nothing for any words that costs it
(`rival`).  `rival_bf16_drafter` is the weaker rival with an unquantized drafter, kept for the record.
  write   the 4-bit DFlash decoder adds words (T0 today's 16-level inputs, T1 6-bit inputs, charged 0.42 ms a pass more)
  check   one unquantized pass once the summed flip risk of the unchecked words passes a limit; keeps words up to and
          including the first flip.  `+tree`: the same pass also verifies a 24-row DFlash tree after the last word
          (a 4-bit drafter pass charged); if no word flipped, its accepted words are kept too, drawn from the 4-bit
          decoder's own accepted-words histogram (5 seeds).
Flip risk: logistic in the 4-bit margin.  Risk model and limit are both fitted on four folds and scored on the fifth.
NOT charged: holding both models in memory, the unquantized pass rebuilding its own cache of checked words.

    OMP_NUM_THREADS=1 python research/acceptance_failures_20261209/checker.py
"""
import csv, importlib.util, json, math, random, sys
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('cl', HERE/'classify.py')
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402
q4, q16 = price.Basis('nf4', 32.0), price.Basis('bf16', 32.0)
VB = {n: price.verify_ms(q16, n)[0] for n in range(2, 90)}
D4, V4, D16 = price.dflash_draft_ms(q4, 13)[0], price.verify_ms(q4, 24)[0], price.dflash_draft_ms(q16, 13)[0]
runs = {int(p.stem[1:]): json.loads(p.read_text())['arms'] for p in sorted((ROOT/'research/target_input_bits_20261201/runs_gpu').glob('q*.json'))}
QS, fold = sorted(runs), lambda q: (q % 10)//2
HIST = [int(r['accepted']) for r in csv.DictReader((HERE/'rounds.csv').open()) if r['precision'] == 'nf4']
PAR = (.2, .3, .4, .5, .6, .8, 1, 1.3)
bf = cl.load('bf16')
base = {}
for rows in (24, 40, 56, 64):
    cl.ROWS = rows
    for q in QS:
        n = len(cl.rounds(q, bf[q], ['x']*len(bf[q]['tokens'])))
        base[q, rows] = (len(bf[q]['tokens']), n)


def rival(draft):
    """Best tree size and {prompt: (words, ms)} for the unquantized DFlash decoder with a drafter pass of `draft` ms."""
    d = {rows: {q: (base[q, rows][0], base[q, rows][1]*(VB[rows] + draft)) for q in QS} for rows in (24, 40, 56, 64)}
    n = max(d, key=lambda r: sum(x[0] for x in d[r].values())/sum(x[1] for x in d[r].values()))
    return n, d[n]


bestrow, BASE = rival(D4)


def risks(arm):
    W = [(q, j, runs[q][arm]['bf16']['same_choice'][j] == '0', runs[q][arm]['margins'][j]) for q in QS for j in range(1, len(runs[q][arm]['tokens']))]
    X, y, F = np.array([[m, math.log(m + .05)] for *_, m in W]), np.array([w[2] for w in W]), np.array([fold(w[0]) for w in W])
    p = np.zeros(len(W))
    for f in range(5):
        p[F == f] = LogisticRegression(max_iter=1000).fit(X[F != f], y[F != f]).predict_proba(X[F == f])[:, 1]
    return {(w[0], w[1]): v for w, v in zip(W, p)}


def decode(q, arm, risk, limit, tree, seed):
    rng = random.Random(1000*q + seed)
    flip, n, s, kept, ms = [c == '0' for c in runs[q][arm]['bf16']['same_choice']], len(runs[q][arm]['tokens']), 0, 0, 0.0
    tpr = TPR[arm]
    word = (V4 + (0.4224 if arm == 'T1' else 0) + D4)/tpr
    while s < n:
        e, acc = s, 0.0
        while e < n and e - s < 39:
            acc += risk.get((q, e), .1)
            e += 1
            if acc >= limit:
                break
        first = next((i for i in range(s, e) if flip[i]), None)
        ms += (e - s)*word + VB[max(2, e - s + (24 if tree else 1))] + (D4 if tree else 0)
        got = e - s if first is None else first - s + 1
        if first is None:
            got += 1 + (rng.choice(HIST) if tree else 0)
        got = min(got, n - s)
        kept += got
        s += got
    return kept, ms


TPR = {a: sum(len(runs[q][a]['tokens']) for q in QS)/sum(runs[q][a]['rounds']['D0']['24'] for q in QS) for a in ('T0', 'T1')}
rate = lambda d, qs: 1000*sum(d[q][0] for q in qs)/sum(d[q][1] for q in qs)
out = {'prompts': len(QS), 'rival_rows': bestrow, 'rival_tokens_per_s': round(rate(BASE, QS), 3), 'rival_bf16_drafter_tokens_per_s': round(rate(rival(D16)[1], QS), 3),
       'flip_pct': {a: round(100*sum(runs[q][a]['bf16']['same_choice'].count('0') for q in QS)/sum(len(runs[q][a]['tokens']) for q in QS), 2) for a in ('T0', 'T1')},
       'four_bit_alone_tokens_per_s': {a: round(1000*TPR[a]/(V4 + (0.4224 if a == 'T1' else 0) + D4), 3) for a in ('T0', 'T1')}, 'arms': {}}
for arm in ('T0', 'T1'):
    risk = risks(arm)
    for tree in (False, True):
        res = {}
        for lim in PAR:
            runs_ = [{q: decode(q, arm, risk, lim, tree, s) for q in QS} for s in range(5 if tree else 1)]
            res[lim] = {q: (sum(r[q][0] for r in runs_)/len(runs_), sum(r[q][1] for r in runs_)/len(runs_)) for q in QS}
        got, picks = {}, []
        for f in range(5):
            tr = [q for q in QS if fold(q) != f]
            b = max(PAR, key=lambda L: rate(res[L], tr))
            picks.append(b)
            got.update({q: res[b][q] for q in QS if fold(q) == f})
        rng = random.Random(7)
        bs = sorted(100*(rate(got, s)/rate(BASE, s) - 1) for s in ([rng.choice(QS) for _ in QS] for _ in range(4000)))
        out['arms'][f'{arm}{"_tree" if tree else ""}'] = {'tokens_per_s': round(rate(got, QS), 3), 'gain_pct': round(100*(rate(got, QS)/rate(BASE, QS) - 1), 2), 'lo95': round(bs[100], 2), 'hi95': round(bs[3899], 2), 'risk_limits': picks}
# pilot floor: T1+tree if the 4-bit model flips more often on corrected text than it did on its own (share of agreeing words turned to flips)
for extra in (.02, .04):
    saved, rng = {}, random.Random(3)
    for q in QS:
        s = runs[q]['T1']['bf16']['same_choice']
        saved[q] = s
        runs[q]['T1']['bf16']['same_choice'] = ''.join('0' if c == '1' and rng.random() < extra else c for c in s)
    risk = risks('T1')
    g = {q: decode(q, 'T1', risk, .6, True, 0) for q in QS}
    out[f'T1_tree_if_{round(100*extra)}_points_more_flips_gain_pct'] = round(100*(rate(g, QS)/rate(BASE, QS) - 1), 2)
    for q in QS:
        runs[q]['T1']['bf16']['same_choice'] = saved[q]
(HERE/'checker.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
