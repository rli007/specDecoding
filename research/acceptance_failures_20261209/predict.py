#!/usr/bin/env python3
"""Card H30: can a 4-bit flip, or a drafting failure, be predicted, and does predicting it buy anything?  Saved data.

Flip: the 4-bit target's word differs from the unquantized target's on the same text (teacher-forced on the 4-bit
answer; run_logs/target_input_bits_20261201, target T0, 48 MT-Bench prompts).  Predictors are fitted on four folds of
prompts and scored on the fifth.

Checker (bound-style replay): the 4-bit DFlash decoder writes m words, then one unquantized pass checks them; words up to
and including the first flip are kept (the flip corrected), the rest are thrown away.  Assumes flips keep the rate they
have on the 4-bit answers after a correction.  Charges the 4-bit time of every word written, thrown-away ones included.

    OMP_NUM_THREADS=1 python research/acceptance_failures_20261209/predict.py
"""
import collections, heapq, importlib.util, json, math, random, sys
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('cl', HERE/'classify.py')
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402
fold = lambda q: (q % 10)//2
out = {}

# ---------------------------------------------------------------- flips
words, by_q, flip_stop = [], {}, collections.Counter()
for p in sorted((ROOT/'research/target_input_bits_20261201/runs_gpu').glob('q*.json')):
    js = json.loads(p.read_text())
    q, r = js['question_id'], js['arms']['T0']
    z = torch.load(ROOT/f'run_logs/target_input_bits_20261201/lists/q{q}.pt', weights_only=True)
    T, ids, lp = r['tokens'], z['T0/D0']['ids'].tolist(), z['T0/D0']['lp'].float().tolist()
    flip = [c == '0' for c in r['bf16']['same_choice']]
    rows = []
    for j in range(1, len(T)):
        L, P = ids[j - 1][0], lp[j - 1][0]
        ps = np.exp(P)
        drafter = [P[0], P[0] - P[1], float(-(ps*np.array(P)).sum())]
        rows.append({'q': q, 'j': j, 'flip': flip[j], 'margin': r['margins'][j], 'drafter': drafter,
                     'disagree': float(L[0] != T[j]), 'rank': L.index(T[j]) if T[j] in L else 32})
    words += rows
    by_q[q] = {'flip': flip, 'n': len(T)}
    rec = {'tokens': T, 'ids': ids, 'lp': lp, 'category': ''}
    for x in cl.rounds(q, rec, ['x']*len(T)):
        if x['position'] != '':
            flip_stop['stops'] += 1
            flip_stop['at_flip'] += flip[x['position']]
y = np.array([w['flip'] for w in words])
F = np.array([fold(w['q']) for w in words])
X = {'drafter only (before the 4-bit model runs)': [w['drafter'] for w in words],
     '4-bit margin only': [[w['margin'], math.log(w['margin'] + .05)] for w in words],
     'margin and drafter': [[w['margin'], math.log(w['margin'] + .05), w['disagree'], math.log(w['rank'] + 1)] + w['drafter'] for w in words]}
out['words'], out['flip_pct'] = len(words), round(100*y.mean(), 2)
out['failures_at_flips_pct'] = round(100*flip_stop['at_flip']/flip_stop['stops'], 2)
nxt = [words[i + 1]['flip'] for i in range(len(words) - 1) if words[i]['flip'] and words[i + 1]['q'] == words[i]['q']]
out['flip_right_after_a_flip_pct'] = round(100*sum(nxt)/len(nxt), 2)
bands = [(0, .25), (.25, .5), (.5, 1), (1, 2), (2, 4), (4, 1e9)]
m = np.array([w['margin'] for w in words])
out['flip_pct_by_margin'] = {f'{a:g} to {b:g}' if b < 1e9 else f'over {a:g}': {'words': int(((m >= a) & (m < b)).sum()), 'words_pct': round(100*float(((m >= a) & (m < b)).mean()), 2),
                             'flip_pct': round(100*float(y[(m >= a) & (m < b)].mean()), 2)} for a, b in bands}
pred = {}
for name, x in X.items():
    x, o = np.array(x), np.zeros(len(words))
    for f in range(5):
        c = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x[F != f], y[F != f])
        o[F == f] = c.predict_proba(x[F == f])[:, 1]
    pred[name] = o
    order = np.argsort(-o)
    out.setdefault('flip_prediction', {})[name] = {'auc': round(float(roc_auc_score(y, o)), 4),
        **{f'caught_pct_flagging_{k}': round(100*float(y[order[:int(len(y)*k/100)]].sum()/y.sum()), 2) for k in (5, 10, 20, 30)},
        'right_pct_flagging_10': round(100*float(y[order[:len(y)//10]].mean()), 2)}
risk = collections.defaultdict(dict)
for w, v in zip(words, pred['4-bit margin only']):
    risk[w['q']][w['j']] = v

# ---------------------------------------------------------------- does the drafter know when it will fail?
for prec in cl.SRC:
    conf, hit = [], []
    for q, r in cl.load(prec).items():
        for o in range(len(r['tokens']) - 1):
            for s in range(min(cl.H, len(r['tokens']) - o - 1)):
                conf.append(math.exp(r['lp'][o][s][0]))
                hit.append(r['ids'][o][s][0] == r['tokens'][o + 1 + s])
    conf, hit = np.array(conf), np.array(hit)
    b = np.clip((conf*10).astype(int), 0, 9)
    out.setdefault('drafter_confidence', {})[prec] = {'auc': round(float(roc_auc_score(hit, conf)), 4), 'mean_confidence_pct': round(100*float(conf.mean()), 2), 'hit_pct': round(100*float(hit.mean()), 2),
        'by_confidence': {f'{10*i} to {10*i + 10}': {'guesses': int((b == i).sum()), 'right_pct': round(100*float(hit[b == i].mean()), 2)} for i in range(10)}}

# ---------------------------------------------------------------- use 1: size each 4-bit tree by confidence
R = price.REFERENCE
DR = price.dflash_draft_ms(R, 13)[0]
V = {n: price.verify_ms(R, n)[0] for n in range(2, 65)}
data = cl.load('nf4')


def grown(ids, lp, cut, cap):
    """DDTree nodes in score order until a node's path probability falls below `cut` (or `cap` nodes)."""
    heap, nodes = [(-lp[0][0], (0,))], set()
    while heap and len(nodes) < cap and (-heap[0][0] >= cut or len(nodes) < 3):
        cost, path = heapq.heappop(heap)
        d = len(path)
        nodes.add(tuple(ids[i][j] for i, j in enumerate(path)))
        if d < len(ids):
            heapq.heappush(heap, (cost - lp[d][0], path + (0,)))
        j = path[-1]
        if j + 1 < len(ids[d - 1]):
            heapq.heappush(heap, (cost + lp[d - 1][j] - lp[d - 1][j + 1], path[:-1] + (j + 1,)))
    return nodes


def run(r, temp, cut, cap):
    T, o, ms, n = r['tokens'], 0, 0.0, 0
    while o < len(T):
        lp = r['lp'][o] if temp == 1 else [[a*temp for a in row] for row in r['lp'][o]]
        if temp != 1:
            lp = [[a - math.log(sum(map(math.exp, row)) + 1e-9) + math.log(sum(map(math.exp, r0))) for a in row] for row, r0 in zip(lp, r['lp'][o])]
        t = grown(r['ids'][o], lp, cut, cap)
        k, truth = 0, T[o + 1:o + 13]
        while k < len(truth) and tuple(truth[:k + 1]) in t:
            k += 1
        o += k + 1
        n += 1
        ms += V[len(t) + 1] + DR
    return len(T), n, ms


GRID = [(t, c, 63) for t in (.8, 1, 1.25) for c in (-4.5, -4, -3.5, -3)]
base = {q: run(r, 1, -1e9, 23) for q, r in data.items()}
grid = {g: {q: run(r, *g) for q, r in data.items()} for g in GRID}
fixed_t = {t: {q: run(r, t, -1e9, 23) for q, r in data.items()} for t in (.8, 1, 1.25)}
rate = lambda d, qs: 1000*sum(d[q][0] for q in qs)/sum(d[q][2] for q in qs)


def oof(options):
    got, picks = {}, []
    for f in range(5):
        tr = [q for q in data if fold(q) != f]
        b = max(options, key=lambda g: rate(options[g], tr))
        picks.append(b)
        got.update({q: options[b][q] for q in data if fold(q) == f})
    return got, picks


def gain(a, b, scale=1):
    qs, rng = sorted(a), random.Random(1)
    bs = sorted(100*(rate(a, s)/rate(b, s) - 1) for s in ([rng.choice(qs) for _ in qs] for _ in range(2000)))
    return {'gain_pct': round(100*(rate(a, qs)/rate(b, qs) - 1), 2), 'lo95': round(bs[50], 2), 'hi95': round(bs[1949], 2)}


for name, o in (('calibrated 24-row tree', fixed_t), ('tree sized by confidence', grid)):
    g, picks = oof(o)
    out.setdefault('tree_by_confidence', {})[name] = {**gain(g, base), 'picks': [str(x) for x in picks]}

# ---------------------------------------------------------------- use 2: unquantized checker
bf = {q: r for q, r in cl.load('bf16').items() if q in by_q}


def checker(gb, rule, par):
    q4, q16 = price.Basis('nf4', gb), price.Basis('bf16', gb)
    word = (price.verify_ms(q4, 24)[0] + price.dflash_draft_ms(q4, 13)[0])/4.3428
    kept = ms = passes = wrote = 0
    for q, d in by_q.items():
        fl, p = d['flip'], 0
        while p < d['n']:
            e, acc = p, 0.0
            while e < d['n'] and e - p < 62:
                acc += risk[q].get(e, 0.1)
                e += 1
                if (rule == 'fixed' and e - p >= par) or (rule == 'risk' and acc >= par) or (rule == 'oracle' and fl[e - 1]):
                    break
            first = next((i for i in range(p, e) if fl[i]), None)
            got = e - p if first is None else first - p + 1
            ms += (e - p)*word + price.verify_ms(q16, max(2, e - p + 1))[0]
            wrote += e - p
            passes += 1
            extra = 1 if first is None and e < d['n'] else 0
            kept += got + extra
            p += got + extra
    return {'tokens_per_s': round(1000*kept/ms, 3), 'words_per_check': round(kept/passes, 2), 'thrown_away_pct': round(100*(1 - min(1, kept/wrote)), 1)}


for gb in (32.0, 64.0):
    q16 = price.Basis('bf16', gb)
    best = {}
    for rows in (24, 40, 56, 64):
        n = t = 0
        for q, r in bf.items():
            cl.ROWS = rows
            got = cl.rounds(q, r, ['x']*len(r['tokens']))
            n, t = n + len(got), t + len(r['tokens'])
        best[rows] = 1000*t/n/(price.verify_ms(q16, rows)[0] + price.dflash_draft_ms(q16, 13)[0])
    cl.ROWS = 24
    ref = max(best.values())
    fixed = {k: checker(gb, 'fixed', k) for k in (2, 3, 4, 5, 6, 8, 10, 12, 16, 24)}
    rk = {k: checker(gb, 'risk', k) for k in (.2, .3, .4, .5, .6, .8, 1, 1.3, 1.6)}
    kf, kr = max(fixed, key=lambda k: fixed[k]['tokens_per_s']), max(rk, key=lambda k: rk[k]['tokens_per_s'])
    orc = checker(gb, 'oracle', 0)
    pc = lambda x: round(100*(x['tokens_per_s']/ref - 1), 2)
    out.setdefault('checker', {})[f'{gb:g}'] = {'unquantized_dflash_tokens_per_s': round(ref, 3), 'fixed_every': kf, 'fixed': fixed[kf], 'fixed_gain_pct': pc(fixed[kf]),
        'risk_at': kr, 'risk': rk[kr], 'risk_gain_pct': pc(rk[kr]), 'risk_over_fixed_pct': round(100*(rk[kr]['tokens_per_s']/fixed[kf]['tokens_per_s'] - 1), 2), 'perfect': orc, 'perfect_gain_pct': pc(orc)}
    out['checker'][f'{gb:g}']['four_bit_alone_tokens_per_s'] = round(1000*4.3428/(price.verify_ms(price.Basis('nf4', gb), 24)[0] + price.dflash_draft_ms(price.Basis('nf4', gb), 13)[0]), 3)
(HERE/'predict.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
