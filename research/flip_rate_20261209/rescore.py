#!/usr/bin/env python3
"""Card H32: the checker replayed with flips measured on the unquantized model's own answers.  Saved data, a minute.

The 4-bit target (NF4 weights, 6-bit inputs) with DFlash writes; one unquantized pass checks once the summed flip risk of
the unchecked words passes a limit, verifies a 24-row DFlash tree after them, and fixes the first flip.  Rival: the
unquantized DFlash + DDTree decoder with the same 4-bit drafter, best tree size.  Risk model (logistic in the 4-bit
margin) and limit fitted on four folds of prompts, scored on the fifth.  Against research/acceptance_failures_20261209/
checker.py this measures, instead of assuming: the flips, the 4-bit decoder's words per round, and the check's tree.
NOT charged: memory for both models.  The length of a window after a flip uses margins on the unquantized text.

    OMP_NUM_THREADS=1 python research/flip_rate_20261209/rescore.py
"""
import importlib.util, json, math, random, sys
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('cl', ROOT/'research/acceptance_failures_20261209/classify.py')
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402
PAR, fold = (.02, .05, .1, .15, .2, .3, .4, .5, .6, .8, 1, 1.3), lambda q: (q % 10)//2
D = {int(p.stem.split('q')[1]): json.loads(p.read_text()) for p in sorted((HERE/'runs_gpu').glob('T1_q*.json'))}
LI = {q: torch.load(ROOT/f'run_logs/flip_rate_20261209/lists/q{q}.pt', weights_only=True) for q in D}
LI = {q: (z['ids'].tolist(), z['lp'].float().tolist()) for q, z in LI.items()}
QS, bf = sorted(D), cl.load('bf16')
assert all(D[q]['tokens'] == bf[q]['tokens'] for q in QS)
flip = {q: [a != b for a, b in zip(D[q]['choice'], D[q]['tokens'])] for q in QS}
flip2 = {q: [a != b for a, b in zip(D[q]['choice'], D[q]['full_choice'])] for q in QS}     # against the unquantized model's own re-evaluation
cache = {}


def accepted(q, o):
    """Drafted words a 24-row tree at offset o would get accepted against the unquantized text."""
    if (q, o) not in cache:
        t, truth, k = cl.best_tree(LI[q][0][o], LI[q][1][o], 23), D[q]['tokens'][o + 1:o + 13], 0
        while k < len(truth) and tuple(truth[:k + 1]) in t:
            k += 1
        cache[q, o] = k
    return cache[q, o]


def tpr():
    n = w = 0
    for q in QS:
        o = 0
        while o < len(D[q]['tokens']):
            o += accepted(q, o) + 1
            n += 1
        w += len(D[q]['tokens'])
    return w/n


TPR = tpr()
W = [(q, j, D[q]['margin'][j]) for q in QS for j in range(len(D[q]['tokens']))]
X, F = np.array([[m, math.log(m + .05)] for *_, m in W]), np.array([fold(q) for q, *_ in W])


def risks(fl):
    y, p = np.array([fl[q][j] for q, j, _ in W]), np.zeros(len(W))
    for f in range(5):
        p[F == f] = LogisticRegression(max_iter=1000).fit(X[F != f], y[F != f]).predict_proba(X[F == f])[:, 1]
    return {(q, j): v for (q, j, _), v in zip(W, p)}, y, p


def decode(q, fl, risk, lim, tree, VB, V4, D4):
    n, s, kept, ms, checks = len(fl), 0, 0, 0.0, 0
    word = (V4 + D4)/TPR
    while s < n:
        e, acc = s, 0.0
        while e < n and e - s < 39:
            acc += risk[q, e]
            e += 1
            if acc >= lim:
                break
        first = next((i for i in range(s, e) if fl[i]), None)
        ms += (e - s)*word + VB[max(2, e - s + (24 if tree else 1))] + (D4 if tree else 0)
        got = e - s + 1 + (accepted(q, e - 1) if tree else 0) if first is None else first - s + 1
        got = min(got, n - s)
        kept, s, checks = kept + got, s + got, checks + 1
    return kept, ms, checks


def decode_rounds(q, fl, risk, lim, tree, VB, V4, D4):
    """As decode, but the 4-bit decoder runs whole rounds (each adds its accepted words plus one) and the check can only
    fall at the end of a round.  This is the faithful version; decode() lets a check fall mid-round at an average cost."""
    n, s, kept, ms, checks = len(fl), 0, 0, 0.0, 0
    while s < n:
        e, acc = s, 0.0
        while e < n and e - s < 30 and (e == s or acc < lim):
            step = 1 if e == 0 else min(n - e, accepted(q, e - 1) + 1)
            acc += sum(risk[q, j] for j in range(e, e + step))
            e += step
            ms += V4 + D4
        first = next((i for i in range(s, e) if fl[i]), None)
        ms += VB[max(2, e - s + (24 if tree else 1))] + (D4 if tree else 0)
        got = e - s + 1 + (accepted(q, e - 1) if tree else 0) if first is None else first - s + 1
        got = min(got, n - s)
        kept, s, checks = kept + got, s + got, checks + 1
    return kept, ms, checks


rate = lambda d, qs: 1000*sum(d[q][0] for q in qs)/sum(d[q][1] for q in qs)


def system(fl, gb, tree, how=decode_rounds, topics=False):
    q4, q16 = price.Basis('nf4', gb), price.Basis('bf16', gb)
    VB = {n: price.verify_ms(q16, n)[0] for n in range(2, 90)}
    V4, D4 = price.verify_ms(q4, 24)[0] + 0.4224, price.dflash_draft_ms(q4, 13)[0]
    best = None
    for rows in (24, 40, 56, 64):
        cl.ROWS = rows
        d = {q: (len(bf[q]['tokens']), len(cl.rounds(q, bf[q], ['x']*len(bf[q]['tokens'])))*(VB[rows] + D4)) for q in QS}
        best = d if best is None or rate(d, QS) > rate(best, QS) else best
    cl.ROWS = 24
    risk, y, p = risks(fl)
    res = {L: {q: how(q, fl[q], risk, L, tree, VB, V4, D4) for q in QS} for L in PAR}
    got, picks = {}, []
    for f in range(5):
        tr = [q for q in QS if fold(q) != f]
        b = max(PAR, key=lambda L: rate(res[L], tr))
        picks.append(b)
        got.update({q: res[b][q] for q in QS if fold(q) == f})
    rng = random.Random(7)
    bs = sorted(100*(rate(got, s)/rate(best, s) - 1) for s in ([rng.choice(QS) for _ in QS] for _ in range(4000)))
    extra = {}
    if topics:
        for c in sorted({bf[q]['category'] for q in QS}):
            g = [q for q in QS if bf[q]['category'] == c]
            extra[c] = {'prompts': len(g), 'gain_pct': round(100*(rate(got, g)/rate(best, g) - 1), 2), 'flip_pct': round(100*sum(sum(fl[q]) for q in g)/sum(len(fl[q]) for q in g), 2)}
        extra = {'by_topic': extra}
    return {**extra, 'tokens_per_s': round(rate(got, QS), 3), 'rival_tokens_per_s': round(rate(best, QS), 3), 'gain_pct': round(100*(rate(got, QS)/rate(best, QS) - 1), 2), 'lo95': round(bs[100], 2), 'hi95': round(bs[3899], 2),
            'words_per_check': round(sum(x[0] for x in got.values())/sum(x[2] for x in got.values()), 2), 'risk_limits': picks}


def main():
    _, y, p = risks(flip)
    gaps = [D[q]['full_gap_to_4bit_choice'][j] for q in QS for j in range(len(flip[q])) if flip[q][j]]
    n = len(W)
    out = {'prompts': len(QS), 'words': n, 'flip_pct': round(100*y.mean(), 2), 'flip_pct_against_reevaluation': round(100*sum(map(sum, flip2.values()))/n, 2),
           'full_model_disagrees_with_its_saved_answer_pct': round(100*sum(a != b for q in QS for a, b in zip(D[q]['full_choice'], D[q]['tokens']))/n, 2),
           'margin_auc': round(float(roc_auc_score(y, p)), 4), 'words_per_round_4bit': round(TPR, 4),
           'flips_where_original_nearly_tied_pct': round(100*sum(g < .5 for g in gaps)/len(gaps), 2), 'flips_where_original_clearly_prefers_its_word_pct': round(100*sum(g >= 1 for g in gaps)/len(gaps), 2),
           'main': system(flip, 32.0, True, topics=True), 'mid_round_checks': system(flip, 32.0, True, decode), 'no_tree': system(flip, 32.0, False), 'main_against_reevaluation': system(flip2, 32.0, True), 'main_64_gb_s': system(flip, 64.0, True)}
    rng = random.Random(5)
    bs = sorted(100*sum(sum(flip[q]) for q in s)/sum(len(flip[q]) for q in s) for s in ([rng.choice(QS) for _ in QS] for _ in range(4000)))
    out['flip_lo95'], out['flip_hi95'] = round(bs[100], 2), round(bs[3899], 2)
    out['kill_rule_met'] = out['main']['gain_pct'] < 8
    (HERE/'rescore.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
