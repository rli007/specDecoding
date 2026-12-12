#!/usr/bin/env python3
"""Card H30, follow-ups.  Exploratory: no prediction was written for these.  Saved data, seconds.

1. Flips sorted by how far apart the two targets' word probabilities are (KL divergence saved per word, nats).
2. The checker again, (a) ignoring flips below a KL cut (an output that is no longer the unquantized model's), and
   (b) with the two other 4-bit targets of research/target_input_bits_20261201: T1 = 6-bit inputs, T2 = no input rounding.
3. What happens the round after each kind of failure.

    OMP_NUM_THREADS=1 python research/acceptance_failures_20261209/extra.py
"""
import collections, csv, json, math, statistics as st, sys
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402
q4, q16 = price.Basis('nf4', 32.0), price.Basis('bf16', 32.0)
REF = json.loads((HERE/'checker.json').read_text())['rival_tokens_per_s']          # run checker.py first
VB = {n: price.verify_ms(q16, n)[0] for n in range(2, 65)}
D = price.dflash_draft_ms(q4, 13)[0]
runs = {int(p.stem[1:]): json.loads(p.read_text())['arms'] for p in sorted((ROOT/'research/target_input_bits_20261201/runs_gpu').glob('q*.json'))}
out = {}


def words(arm, qs):
    return [(q, j, runs[q][arm]['bf16']['same_choice'][j] == '0', runs[q][arm]['bf16']['kl'][j], runs[q][arm]['margins'][j]) for q in qs for j in range(1, len(runs[q][arm]['tokens']))]


def checker(arm, qs, tol, rule_par):
    W = words(arm, qs)
    y = np.array([f and k >= tol for _, _, f, k, _ in W])
    X = np.array([[m, math.log(m + .05)] for *_, m in W])
    F = np.array([(q % 10)//2 for q, *_ in W])
    p = np.zeros(len(W))
    for f in set(F):
        tr = F != f if (F != f).any() and y[F != f].any() else F == f
        p[F == f] = LogisticRegression(max_iter=1000).fit(X[tr], y[tr]).predict_proba(X[F == f])[:, 1]
    risk = {(q, j): v for (q, j, *_), v in zip(W, p)}
    bad = {(q, j): b for (q, j, *_), b in zip(W, y)}
    word = (price.verify_ms(q4, 24)[0] + D)/TPR[arm]
    kept = ms = left = 0
    for q in qs:
        n, s = len(runs[q][arm]['tokens']), 0
        while s < n:
            e, acc = s, 0.0
            while e < n and e - s < 62:
                acc += risk.get((q, e), .05)
                e += 1
                if acc >= rule_par:
                    break
            first = next((i for i in range(s, e) if bad.get((q, i))), None)
            got = e - s if first is None else first - s + 1
            ms += (e - s)*word + VB[max(2, e - s + 1)]
            x = 1 if first is None and e < n else 0
            kept += got + x
            s += got + x
    return 1000*kept/ms, round(100*float(y.mean()), 2)


everyone = sorted(runs)
T2 = [q for q in everyone if 'T2' in runs[q]]
TPR = {a: sum(len(runs[q][a]['tokens']) for q in qs)/sum(runs[q][a]['rounds']['D0']['24'] for q in qs) for a, qs in (('T0', everyone), ('T1', everyone), ('T2', T2))}
W = words('T0', everyone)
fl = [w for w in W if w[2]]
for a, b, name in ((0, .1, 'near tie (under 0.1)'), (.1, .3, 'mild (0.1 to 0.3)'), (.3, 1, 'clear (0.3 to 1)'), (1, 1e9, 'strong (over 1)')):
    s = [w for w in fl if a <= w[3] < b]
    out.setdefault('flips_by_kl_pct', {})[name] = round(100*len(s)/len(fl), 2)
out['median_kl_at_flips'] = round(st.median(w[3] for w in fl), 3)
out['median_kl_elsewhere'] = round(st.median(w[3] for w in W if not w[2]), 4)
PAR = (.2, .3, .4, .5, .6, .8, 1, 1.3, 1.6)
best = lambda arm, qs, tol: max((checker(arm, qs, tol, p) for p in PAR), key=lambda x: x[0])
for tol in (0, .1, .3, 1):
    r, bad = best('T0', everyone, tol)
    out.setdefault('checker_ignoring_kl_under', {})[str(tol)] = {'flips_corrected_pct_of_words': bad, 'tokens_per_s': round(r, 3), 'gain_pct': round(100*(r/REF - 1), 2)}
for arm, qs in (('T0', everyone), ('T1', everyone), ('T0', T2), ('T2', T2)):
    r, bad = best(arm, qs, 0)
    out.setdefault('checker_by_target', {})[f'{arm}_{len(qs)}_prompts'] = {'flip_pct': bad, 'tokens_per_round_24': round(TPR[arm], 3), 'tokens_per_s': round(r, 3), 'gain_pct': round(100*(r/REF - 1), 2)}
# how rare would flips have to be?  Evenly random flips, perfectly timed checks being the best case: rate r, fixed interval m
word = (price.verify_ms(q4, 24)[0] + D)/4.3428
for target in (1.1, 1.2):
    for r in np.arange(.10, .004, -.0025):
        v = max(1000*((1 - (1 - r)**m)/r + (1 - r)**m)/(m*word + VB[min(64, m + 1)]) for m in range(2, 63))
        if v >= target*REF:
            out.setdefault('flip_rate_needed_fixed_checks_pct', {})[f'+{round(100*(target - 1))}%'] = round(100*float(r), 2)
            break
rows = list(csv.DictReader((HERE/'rounds.csv').open()))
for prec in ('bf16', 'nf4'):
    nxt = collections.defaultdict(list)
    R = [r for r in rows if r['precision'] == prec]
    for a, b in zip(R, R[1:]):
        if a['question_id'] == b['question_id'] and b['outcome'] != 'ended' and a['position'] != '':
            nxt[a['outcome']].append(int(b['accepted']))
            nxt['short (0 or 1 accepted)' if int(a['accepted']) <= 1 else 'long (6 or more)' if int(a['accepted']) >= 6 else 'middle'].append(int(b['accepted']))
    out.setdefault('words_kept_next_round', {})[prec] = {k: round(st.fmean(v) + 1, 2) for k, v in nxt.items()}
(HERE/'extra.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
