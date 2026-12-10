#!/usr/bin/env python3
"""Card H32: our delayed check against TriSpec's rule with a 4-bit proxy.  Saved data, a few minutes, one thread.

ours     (gap)     the 4-bit copy writes whole rounds; once summed flip risk passes a limit, one unquantized pass checks
                   every waiting word, verifies a fresh 24-row tree, and goes back to the first word the unquantized
                   model rates `gap` logits or more below its own choice.  Limit and risk model cross-fitted by prompt.
trispec  (lam)     each round the 4-bit copy verifies a 24-row tree.  If every word it would add has a 4-bit top-two
                   margin (logits) of at least `lam`, the round ends and those words are never revisited.  Otherwise one
                   unquantized pass takes the tree plus all words since its last pass, and fixes words from the first
                   low-margin one on (`prune`, the paper's default) or in the whole round (`recheck`, its ablation).
                   `lam` is chosen after the fact, which favours the rival.  TriSpec uses a probability margin of 0.5;
                   only logit margins were saved, and the sweep replaces the choice.
alternate          a floor: the exact check on some words, plain 4-bit on the rest.

changed  share of words the 4-bit copy wrote, that stayed, and that differ from the unquantized model's
harm     logits the unquantized model gives up on those words, per 100 words
Same for all: prompts, prices (lab/price.py), 4-bit drafter, text after a word that stays assumed unchanged.  A 4-bit
round's length ignores flips inside it (main) or ends at the first one (`flip_ends_round`).

    OMP_NUM_THREADS=1 python research/flip_rate_20261209/trispec_rule.py
"""
import bisect, importlib.util, json, random
from pathlib import Path
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('rs', HERE/'rescore.py')
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)
price, D, QS, flip, accepted = rs.price, rs.D, rs.QS, rs.flip, rs.accepted
G = {q: D[q]['full_gap_to_4bit_choice'] for q in QS}
LAMS = (.03, .06, .1, .15, .2, .25, .3, .4, .5, .6, .8, 1, 1.25, 1.5, 2, 2.5, 3, 4, 6, 100)
GAPS = (0, .25, .5, 1)
NB = 2000


def prices(gb):
    q4, q16 = price.Basis('nf4', gb), price.Basis('bf16', gb)
    VB = {n: price.verify_ms(q16, n)[0] for n in range(2, 130)}
    top = max(n for n in VB if VB[n] is not None)
    return (lambda n: VB[min(top, max(2, n))]), price.verify_ms(q4, 24)[0] + 0.4224, price.dflash_draft_ms(q4, 13)[0], top


def stay(q, idx):
    """(words that differ, logits given up) over positions written by the 4-bit copy and kept."""
    bad = [j for j in idx if flip[q][j]]
    return len(bad), sum(G[q][j] for j in bad), sum(G[q][j] >= 1 for j in bad)


def step4(q, e, n, ends):
    k = 1 if e == 0 else min(n - e, accepted(q, e - 1) + 1)
    if ends:
        k = next((j - e + 1 for j in range(e, e + k) if flip[q][j]), k)
    return k


def ours(q, fl, risk, lim, P, ends):
    VB, V4, D4, _ = P
    n, s, ms, calls, c, h, b = len(fl), 0, 0.0, 0, 0, 0.0, 0
    while s < n:
        e, acc = s, 0.0
        while e < n and e - s < 30 and (e == s or acc < lim):
            k = step4(q, e, n, ends)
            acc += sum(risk[q, j] for j in range(e, e + k))
            e += k
            ms += V4 + D4
        first = next((i for i in range(s, e) if fl[i]), None)
        ms += VB(e - s + 24) + D4
        got = min(n - s, e - s + 1 + accepted(q, e - 1) if first is None else first - s + 1)
        x = stay(q, range(s, e if first is None else first))
        c, h, b, s, calls = c + x[0], h + x[1], b + x[2], s + got, calls + 1
    return n, ms, c, h, b, calls


def trispec(q, lam, recheck, P, ends):
    VB, V4, D4, _ = P
    m, n, e, ms, calls, c, h, b, waiting = D[q]['margin'], len(flip[q]), 0, 0.0, 0, 0, 0.0, 0, 0
    while e < n:
        k = 1 if e == 0 else min(n - e, accepted(q, e - 1) + 1)
        low = next((j for j in range(e, e + k) if m[j] < lam), None)
        f = next((j for j in range(e, e + k) if flip[q][j]), None) if ends else None
        if f is not None and (low is None or f < low):
            k, low = f - e + 1, None
        ms += V4 + D4
        if low is None:
            x, waiting = stay(q, range(e, e + k)), waiting + k
        else:
            ms += VB(24 + waiting)
            x, waiting, calls = stay(q, () if recheck else range(e, low)), 0, calls + 1
        c, h, b, e = c + x[0], h + x[1], b + x[2], e + k
    return n, ms, c, h, b, calls


def pool(d, qs):
    w = sum(d[q][0] for q in qs)
    return {'ms': sum(d[q][1] for q in qs)/w, 'changed': 100*sum(d[q][2] for q in qs)/w, 'harm': 100*sum(d[q][3] for q in qs)/w,
            'clear': 100*sum(d[q][4] for q in qs)/w, 'calls': 100*sum(d[q][5] for q in qs)/w}


def at(points, key, x):
    """ms per word at key = x on the straight line between neighbouring points; None outside them."""
    pts = sorted((p[key], p['ms']) for p in points)
    if not pts[0][0] <= x <= pts[-1][0]:
        return None
    i = min(len(pts) - 1, max(1, bisect.bisect_left([p[0] for p in pts], x)))
    (x0, y0), (x1, y1) = pts[i - 1], pts[i]
    return y0 if x1 == x0 else y0 + (y1 - y0)*(x - x0)/(x1 - x0)


def show(p):
    return {'tokens_per_s': round(1000/p['ms'], 3), 'changed_pct': round(p['changed'], 2), 'harm': round(p['harm'], 3), 'clear_changes_pct': round(p['clear'], 2),
            'unquantized_passes_per_100_words': round(p['calls'], 2)}


def study(gb, ends):
    P = prices(gb)
    O = {}
    for gap in GAPS:
        fl = {q: [f and g >= gap for f, g in zip(flip[q], G[q])] for q in QS}
        risk, *_ = rs.risks(fl)
        res = {L: {q: ours(q, fl[q], risk, L, P, ends) for q in QS} for L in rs.PAR}
        O[gap] = {}
        for k in range(5):
            tr = [q for q in QS if rs.fold(q) != k]
            L = min(rs.PAR, key=lambda L: pool(res[L], tr)['ms'])
            O[gap].update({q: res[L][q] for q in QS if rs.fold(q) == k})
    T = {v: {lam: {q: trispec(q, lam, v == 'recheck', P, ends) for q in QS} for lam in LAMS} for v in ('prune', 'recheck')}
    alone = {q: trispec(q, 0, False, P, ends) for q in QS}          # no word is ever low-margin: plain 4-bit

    def compare(gap, qs):
        o, out = pool(O[gap], qs), {}
        for key in ('changed', 'harm'):
            rival = [at([pool(T[v][lam], qs) for lam in LAMS] + [pool(alone, qs)], key, o[key]) for v in T]
            rival = [r for r in rival if r is not None]
            out[f'trispec_at_equal_{key}'] = 100*(min(rival)/o['ms'] - 1) if rival else None
            r = at([pool(O[0], qs), pool(alone, qs)], key, o[key])
            out[f'alternate_at_equal_{key}'] = 100*(r/o['ms'] - 1) if r is not None else None
        return out

    out = {'bf16_price_stops_at_rows': P[3], 'plain_4bit': show(pool(alone, QS)), 'ours': {str(g): show(pool(O[g], QS)) for g in GAPS},
           'trispec': {v: {str(lam): show(pool(T[v][lam], QS)) for lam in LAMS} for v in T}, 'our_gain_pct': {}}
    # no checker anywhere: the unquantized DFlash decoder on some words, plain 4-bit on the rest, at our share of changed words
    riv, al = 1000/rs.system(flip, gb, True)['rival_tokens_per_s'], pool(alone, QS)
    share = {g: pool(O[g], QS)['changed']/al['changed'] for g in GAPS}
    out['no_checker_mix_tokens_per_s_at_equal_changed'] = {str(g): round(1000/((1 - x)*riv + x*al['ms']), 3) for g, x in share.items()}
    for gap in GAPS[1:]:
        rng, pt, bs = random.Random(7), compare(gap, QS), []
        for _ in range(NB):
            bs.append(compare(gap, [rng.choice(QS) for _ in QS]))
        out['our_gain_pct'][str(gap)] = {}
        for k in pt:
            v = sorted(x[k] for x in bs if x[k] is not None)
            out['our_gain_pct'][str(gap)][k] = {'gain': pt[k] and round(pt[k], 2), 'lo95': v and round(v[int(.025*len(v))], 2), 'hi95': v and round(v[int(.975*len(v)) - 1], 2), 'resamples': len(v)}
    return out


# our replay must reproduce rescore.py's decode_rounds exactly
_P = prices(32.0)
_r, *_ = rs.risks(flip)
for _q in QS[:5]:
    _V = {n: _P[0](n) for n in range(2, 90)}
    a, b = ours(_q, flip[_q], _r, .15, _P, False), rs.decode_rounds(_q, flip[_q], _r, .15, True, _V, _P[1], _P[2])
    assert a[0] == b[0] and abs(a[1] - b[1]) < 1e-6 and a[5] == b[2], (a, b)
if __name__ == '__main__':
    out = {'prompts': len(QS), 'main': study(32.0, False), 'flip_ends_round': study(32.0, True), 'at_64_gb_s': study(64.0, False)}
    (HERE/'trispec_rule.json').write_text(json.dumps(out, indent=1) + '\n')
    for k in ('main', 'flip_ends_round', 'at_64_gb_s'):
        z = out[k]
        print('=====', k, 'plain4', z['plain_4bit'])
        for g, v in z['ours'].items():
            print('ours', g, v)
        for v in z['trispec']:
            for lam in z['trispec'][v]:
                print(v, lam, z['trispec'][v][lam])
        print(json.dumps(z['our_gain_pct'], indent=0))
