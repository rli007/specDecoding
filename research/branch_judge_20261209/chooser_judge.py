#!/usr/bin/env python3
"""Card H37: what each squeezed 1B (chooser_modal.py) is worth as a chooser.  Saved scores, one thread, minutes.

For every version: the judge learns from its scores (five folds, seed 0), the tree is rebuilt, and its time is estimated.
The chooser reads the best 16 to 63 guesses of the three-evidence judge; the target checks 24 or 32 rows.

Time, from saved compiles at 4 bits and 32 GB/s (2,048 past words):
  one row     the 1B's own one-row compile, kernel by kernel: 1.073 ms a layer that scales with the bits, 0.474 ms a layer
              that scales with the past words it may look at, 4.353 ms for the output head
  more rows   the 8B target's price per extra row (research/row_price_20261130): the attention part, 16,186 cycles a layer,
              scales with the past words; the rest, 10,045 cycles, is halved because the 1B is half as wide
An estimate: no many-row compile of the 1B exists, and 3- and 2-bit numbers are assumed to stream in proportion.

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/chooser_judge.py
"""
import json, time
import numpy as np
import judge as J, context as C, small_lm_judge as L
r, recs, price, RUN = J.r, J.recs, J.price, L.RUN
DONE = json.loads((C.HERE/'chooser_run.json').read_text())
R = price.REFERENCE
V = {n: price.verify_ms(R, n)[0] for n in (24, 32)}
D = price.dflash_draft_ms(R, 13)[0]


def ms(bits, layers, memory, rows):
    w = (memory or 2048)/2048
    return layers*(1.073*min(bits, 4)/4 + .474*w) + 4.353 + (rows - 1)*layers*(16186*w + 5022)/1e6


class Ordered(list):
    add = list.append


def ranks():
    """The order in which the three-evidence judge picked its 63 guesses."""
    J.features = C.features
    X, Y, Q = J.examples()
    F = np.array([r.fold(q) for q in Q])
    nets = {f: J.train(X[F != f], Y[F != f], L.THREE, 0) for f in range(5)}
    J.set, out = Ordered, {}
    for rec in recs:
        for o in range(len(rec['tokens']) - 1):
            got = J.tree(nets[r.fold(rec['question_id'])], rec, o, 63)
            assert set(got) == set(L.NODE[rec['question_id']][o])
            out[rec['question_id'], o] = {p: i for i, p in enumerate(got)}
    del J.set
    return out


def main():
    t0, full = time.time(), L.NODE
    RANK = ranks()
    cut = {n: {q: [{p: i for p, i in w.items() if RANK[q, o][p] < n} for o, w in enumerate(ws)] for q, ws in full.items()} for n in (16, 24, 32, 48, 63)}
    L.load('llama32_1b')                                         # any file: only its table-free columns are used for `three`
    X, Y, Q = L.examples()
    F = np.array([r.fold(q) for q in Q])
    t24 = J.tpr(L.base[24])
    base = 1000*t24/(V[24] + D)
    L.NODE = full
    nets = {f: J.train(X[F != f], Y[F != f], L.THREE, 0) for f in range(5)}
    three = [L.run(nets, rec, 24) for rec in recs]
    t3 = J.tpr(three)
    out = {'today_tokens_per_round': round(t24, 4), 'tiny_judge_tokens_per_round': round(t3, 4), 'versions': {}}
    for name, info in DONE.items():
        L.load('chooser_' + name)
        X, Y, Q = L.examples()
        nets = {f: J.train(X[F != f], Y[F != f], L.THREE + L.LM, 0) for f in range(5)}
        row = {k: info[k] for k in ('bits', 'layers', 'memory')}
        row['alone_picks_right_pct'] = round(100*float(np.mean(X[Y < J.M][:, :J.M, 25].argmax(1) == Y[Y < J.M])), 2)
        row['best'] = None
        for read in (63, 48, 32, 24, 16):
            L.NODE = cut[read]
            for rows in (24, 32):
                d = [L.run(nets, rec, rows) for rec in recs]
                t = J.tpr(d)
                extra = ms(info['bits'], info['layers'], info['memory'], read + 1)
                cell = {'read': read, 'rows': rows, 'tokens_per_round': round(t, 4), 'chooser_ms': round(extra, 2), 'tokens_per_s_gain_pct': round(100*(1000*t/(V[rows] + D + .5 + extra)/base - 1), 2)}
                if read == 63 and rows == 24:
                    row['tokens_per_round'], row['words_gain_pct'] = round(t, 4), round(100*(t/t24 - 1), 2)
                    row['share_of_help_kept_pct'] = t
                if row['best'] is None or cell['tokens_per_s_gain_pct'] > row['best']['tokens_per_s_gain_pct']:
                    row['best'], keep = cell, d
        lo, hi = r.bootstrap(list(zip(keep, L.base[24])), scale=(V[24] + D)/(V[row['best']['rows']] + D + .5 + row['best']['chooser_ms']))
        row['best'].update(lo95=round(lo, 2), hi95=round(hi, 2))
        out['versions'][name] = row
        print(name, row, round(time.time() - t0), 's', flush=True)
    whole = out['versions']['b16']['share_of_help_kept_pct']
    for row in out['versions'].values():
        row['share_of_help_kept_pct'] = round(100*(row['share_of_help_kept_pct'] - t3)/(whole - t3), 1)
    top = max(out['versions'].items(), key=lambda kv: kv[1]['best']['tokens_per_s_gain_pct'])
    out['winner'], out['kill_rule_met'] = {'version': top[0], **top[1]['best']}, bool(top[1]['best']['tokens_per_s_gain_pct'] <= 9.49)
    out['seconds'] = round(time.time() - t0)
    (C.HERE/'chooser_judge.json').write_text(json.dumps(out, indent=1) + '\n')
    for k, v in out['versions'].items():
        print(k, v['share_of_help_kept_pct'], v['words_gain_pct'], v['alone_picks_right_pct'], v['best'])
    print('winner', out['winner'], 'kill', out['kill_rule_met'])


if __name__ == '__main__':
    main()
