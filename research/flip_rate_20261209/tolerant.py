#!/usr/bin/env python3
"""Card H32, exploratory: the check lets a 4-bit word stand when the unquantized model rates it within `gap` logits of its
own top word.  The output is then no longer the unquantized model's.  Assumes flips keep their rate after such a word.
`against_lenient_rival`: the rival decoder is lenient too, generously.  At a stop it passes its best-scored wrong guess
whenever the unquantized model's top two words are within `gap`, as if that guess were always the runner-up (the runner-up's
identity was not saved), and the text after it is assumed unchanged, as for ours.

    OMP_NUM_THREADS=1 python research/flip_rate_20261209/tolerant.py
"""
import importlib.util, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('rs', HERE/'rescore.py')
rs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rs)
price, cl = rs.price, rs.cl


def lenient_rival(gap, gb):
    q4, q16 = price.Basis('nf4', gb), price.Basis('bf16', gb)
    D4, best = price.dflash_draft_ms(q4, 13)[0], None
    for rows in (24, 40, 56, 64):
        d = {}
        for q in rs.QS:
            T, r, o, n, lent = rs.D[q]['tokens'], rs.bf[q], 0, 0, 0
            while o < len(T):
                nodes, truth, path, k = tree(q, o, rows), T[o + 1:o + 13], (), 0
                while k < len(truth):
                    if path + (truth[k],) in nodes:
                        path += (truth[k],)
                    else:
                        kids = [t for t in nodes if len(t) == k + 1 and t[:k] == path]
                        if not kids or rs.D[q]['full_margin'][o + 1 + k] >= gap:
                            break
                        path = max(kids, key=lambda t: score(q, o, t))
                        lent += 1
                    k += 1
                o += k + 1
                n += 1
            d[q] = (len(T), n*(price.verify_ms(q16, rows)[0] + D4), lent)
        best = d if best is None or rs.rate(d, rs.QS) > rs.rate(best, rs.QS) else best
    return rs.rate(best, rs.QS), 100*sum(x[2] for x in best.values())/len(rs.W)


_t = {}


def tree(q, o, rows):
    if (q, o, rows) not in _t:
        _t[q, o, rows] = cl.best_tree(rs.bf[q]['ids'][o], rs.bf[q]['lp'][o], rows - 1)
    return _t[q, o, rows]


def score(q, o, t):
    return sum(rs.bf[q]['lp'][o][i][rs.bf[q]['ids'][o][i].index(x)] for i, x in enumerate(t))


out = {}
for gap in (0, .25, .5, 1):
    fl = {q: [f and g >= gap for f, g in zip(rs.flip[q], rs.D[q]['full_gap_to_4bit_choice'])] for q in rs.QS}
    passed = 100*sum(sum(a) - sum(b) for a, b in ((rs.flip[q], fl[q]) for q in rs.QS))/len(rs.W)
    out[str(gap)] = {'words_fixed_pct': round(100*sum(map(sum, fl.values()))/len(rs.W), 2), 'words_let_through_pct': round(passed, 2)}
    for gb in (32.0, 64.0):
        r = rs.system(fl, gb, True)
        out[str(gap)][f'{gb:g}'] = {k: r[k] for k in ('tokens_per_s', 'gain_pct', 'lo95', 'hi95', 'words_per_check')}
        riv, lent = lenient_rival(gap, gb)
        out[str(gap)][f'{gb:g}']['against_lenient_rival'] = {'rival_tokens_per_s': round(riv, 3), 'rival_words_let_through_pct': round(lent, 2), 'gain_pct': round(100*(r['tokens_per_s']/riv - 1), 2)}
(HERE/'tolerant.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
