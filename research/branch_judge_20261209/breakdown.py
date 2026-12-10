#!/usr/bin/env python3
"""Cards H34 and H37: where right words are lost, and how far 80 prompts can be trusted.  Saved data, one thread, ten minutes.

  funnel     at every word a round tries: was the right one chosen, listed but left out, or not listed?  By system.
  position   how often the right word is the drafter's first, in its top 16 and in its top 32, by place in the block of 12
  overlap    do the answers the word-pair table was counted from contain the test answers?
  judge_data the tiny judge trained on fewer prompts (three random draws); table_data: the word-pair table counted from
             fewer answers (the judge retrained each time)
  test_size  95% interval of the gain if the test had n prompts, by resampling the 80
  selection  how much the best of forty settings is flattered by being chosen on the prompts it is scored on: choose on a
             random half, score on the other

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/breakdown.py
"""
import collections, json, random, tempfile, time
from pathlib import Path
import numpy as np
import judge as J, context as C, small_lm_judge as L, chooser_judge as H
r, recs, S, M, price = J.r, J.recs, J.S, J.M, J.price
t0, out = time.time(), {}
R = price.REFERENCE
D = price.dflash_draft_ms(R, 13)[0]
V = {n: price.verify_ms(R, n)[0] for n in (24, 32)}
say = lambda *a: print(*a, round(time.time() - t0), 's', flush=True)
save = lambda: (C.HERE/'breakdown.json').write_text(json.dumps(out, indent=1) + '\n')
base = L.base[24]
pct = lambda d: round(100*(J.tpr(d)/J.tpr(base) - 1), 2)

# ---- by place in the block
place = []
for k in range(S):
    hit = {1: 0, 16: 0, 32: 0}
    n = 0
    for rec in recs:
        T = rec['tokens']
        for o in range(len(T) - 1 - k):
            ids = rec['ids'][o][k]
            w = T[o + 1 + k]
            rank = ids.index(w) if w in ids else 99
            n += 1
            for x in hit:
                hit[x] += rank < x
    place.append({'place': k + 1, **{f'top{x}_pct': round(100*v/n, 1) for x, v in hit.items()}})
out['position'] = place

# ---- funnel by system
J.features = C.features
X, Y, Q = J.examples()
F = np.array([r.fold(q) for q in Q])
three = {f: J.train(X[F != f], Y[F != f], J.DRAFT + J.PAIR + C.CTX, 0) for f in range(5)}
L.load('chooser_b4_m128')
LX, LY, LQ = L.examples()
four = {f: J.train(LX[F != f], LY[F != f], L.THREE + L.LM, 0) for f in range(5)}
systems = {'first guesses only': lambda rec, o: {tuple(rec['ids'][o][i][0] for i in range(k + 1)) for k in range(S)},
           'today': lambda rec, o: r.tree(J.P, rec['ids'][o], rec['lp'][o], 23, 32, 0., 0., None, rec['tokens'][o]),
           'tiny judge': lambda rec, o: J.tree(three[r.fold(rec['question_id'])], rec, o, 23),
           'squeezed 1B': lambda rec, o: L.tree(four[r.fold(rec['question_id'])], rec, o, 23),
           'perfect, top 16': 16, 'perfect, top 32': 32}
out['funnel'] = {}
for name, make in systems.items():
    c, rounds = collections.Counter(), 0
    for rec in recs:
        T, o = rec['tokens'], 0
        while o < len(T):
            rounds += 1
            t = make(rec, o) if callable(make) and o < len(T) - 1 else set()
            k = 0
            while k < S and o + 1 + k < len(T):
                w = T[o + 1 + k]
                ok = tuple(T[o + 1:o + 2 + k]) in t if callable(make) else w in rec['ids'][o][k][:make]
                if ok:
                    c['chosen'] += 1
                    k += 1
                    continue
                ids = rec['ids'][o][k]
                c['in the top 16, left out' if w in ids[:16] else 'ranked 17 to 32' if w in ids else 'not in the top 32'] += 1
                break
            else:
                c['ended: answer over' if o + 1 + k >= len(T) else 'ended: all 12 right'] += 1
            o += k + 1
    tries = sum(v for k, v in c.items() if not k.startswith('ended'))
    out['funnel'][name] = {'words_a_round': round(sum(len(x['tokens']) for x in recs)/rounds, 3), 'rounds': rounds, 'tries': tries,
                           'of_tries_pct': {k: round(100*v/tries, 1) for k, v in c.items() if not k.startswith('ended')},
                           'rounds_end_pct': {k: round(100*v/rounds, 1) for k, v in c.items() if k != 'chosen'}}
out['if_every_word_were_this_likely'] = {str(p): {'capped_at_12': round(1 + sum((p/100)**i for i in range(1, 13)), 2), 'no_cap': round(1/(1 - p/100), 1) if p < 100 else 'no limit'} for p in (70, 77, 80, 85, 90, 95, 99, 100)}
save(), say('funnel')

# ---- overlap between the table's text and the test answers
z = np.load(r.ROOT/'run_logs/path_prior_20261208/answers_10000.npz')
ids, off = z['ids'].astype(np.int64), z['offsets']
N = 13
def grams(a):
    w = np.lib.stride_tricks.sliding_window_view(a, N) if len(a) >= N else np.zeros((0, N), np.int64)
    h = np.zeros(len(w), np.uint64)
    for i in range(N):
        h = h*np.uint64(1000003) + w[:, i].astype(np.uint64)
    return h
corpus = np.unique(np.concatenate([grams(ids[off[i]:off[i + 1]]) for i in range(len(off) - 1)]))
seen = tot = worst = 0
for rec in recs:
    h = grams(np.array(rec['tokens'], np.int64))
    m = np.isin(h, corpus)
    seen, tot, worst = seen + m.sum(), tot + len(h), max(worst, float(m.mean()) if len(m) else 0)
out['overlap'] = {'run_of_words': N, 'test_runs_also_in_the_text_pct': round(100*float(seen/tot), 2), 'worst_answer_pct': round(100*worst, 1)}
save(), say('overlap', out['overlap'])

# ---- fewer prompts for the judge
out['judge_data'] = {}
qs = sorted({rec['question_id'] for rec in recs})
for n in (2, 4, 8, 16, 32, 48):
    got = []
    for draw in range(3):
        rng = random.Random(100*n + draw)
        nets = {}
        for f in range(5):
            pick = rng.sample([q for q in qs if r.fold(q) != f], n)
            m = np.isin(Q, pick)
            nets[f] = J.train(X[m], Y[m], J.DRAFT + J.PAIR + C.CTX, draw)
        got.append(pct([J.run(nets, rec, 24) for rec in recs]))
    out['judge_data'][str(n)] = got
    say('judge', n, got)
out['judge_data']['64'] = [pct([J.run(three, rec, 24) for rec in recs])]
save()

# ---- fewer answers behind the word-pair table
out['table_data'] = {}
tmp = Path(tempfile.mkdtemp())
for n in (30, 100, 300, 1000, 3000, 10000):
    rng = np.random.default_rng(n)
    pick = np.sort(rng.choice(len(off) - 1, n, replace=False))
    parts = [ids[off[i]:off[i + 1]] for i in pick]
    np.savez(tmp/'a.npz', ids=np.concatenate(parts).astype(np.int32), offsets=np.cumsum([0] + [len(p) for p in parts]))
    J.P = r.Prior(tmp/'a.npz')
    J._pair.clear()
    X2, Y2, _ = J.examples()
    nets = {f: J.train(X2[F != f], Y2[F != f], J.DRAFT + J.PAIR + C.CTX, 0) for f in range(5)}
    out['table_data'][str(n)] = pct([J.run(nets, rec, 24) for rec in recs])
    say('table', n, out['table_data'][str(n)])
    save()
J.P = r.Prior(r.ROOT/'run_logs/path_prior_20261208/answers_10000.npz')
J._pair.clear()

# ---- test size and selection, with the squeezed 1B's forty settings
full, RANK = L.NODE, H.ranks()
J.features = C.features
cut = {n: {q: [{p: i for p, i in w.items() if RANK[q, o][p] < n} for o, w in enumerate(ws)] for q, ws in full.items()} for n in (16, 24, 32, 48, 63)}
L.NODE = full
cells = {}
for ver, mem in (('b4', 0), ('b4_m128', 128), ('b4_m64', 64), ('b4_m32', 32)):
    L.load('chooser_' + ver)
    L.NODE = full
    A, B, _ = L.examples()
    nets = {f: J.train(A[F != f], B[F != f], L.THREE + L.LM, 0) for f in range(5)}
    for read in cut:
        L.NODE = cut[read]
        for rows in (24, 32):
            ms = V[rows] + D + .5 + H.ms(4, 16, mem, read + 1)
            cells[ver, read, rows] = [(t, n*ms) for t, n in (L.run(nets, rec, rows) for rec in recs)]
    say('cells', ver)
L.NODE = full
today = [(t, n*(V[24] + D)) for t, n in base]
small = [(t, n*(V[24] + D + .5)) for t, n in (J.run(three, rec, 24) for rec in recs)]
rate = lambda d, ix: sum(d[i][0] for i in ix)/sum(d[i][1] for i in ix)
gain = lambda d, ix: 100*(rate(d, ix)/rate(today, ix) - 1)
rng = random.Random(11)
out['test_size'] = {}
best = cells['b4_m128', 63, 24]
for n in (10, 20, 40, 80, 160, 320, 640):
    row = {}
    for name, d, ref in (('tiny judge over today', small, today), ('squeezed 1B over today', best, today), ('squeezed 1B over tiny judge', best, small)):
        v = sorted(100*(rate(d, ix)/rate(ref, ix) - 1) for ix in ([rng.randrange(80) for _ in range(n)] for _ in range(2000)))
        row[name] = [round(v[49], 2), round(v[1949], 2)]
    out['test_size'][str(n)] = row
out['prompts_where_better_pct'] = {'tiny judge over today': round(100*np.mean([gain(small, [i]) > 0 for i in range(80)]), 1), 'squeezed 1B over today': round(100*np.mean([gain(best, [i]) > 0 for i in range(80)]), 1)}
each = [gain(best, [i]) for i in range(80)]
out['one_prompt_gain_spread'] = {'squeezed 1B over today': [round(x, 1) for x in np.percentile(each, (0, 10, 50, 90, 100))]}
inside, outside = [], []
for _ in range(1000):
    ix = list(range(80))
    rng.shuffle(ix)
    a, b = ix[:40], ix[40:]
    k = max(cells, key=lambda c: rate(cells[c], a))
    inside.append(gain(cells[k], a)), outside.append(gain(cells[k], b))
out['selection'] = {'settings': len(cells), 'on_the_half_it_was_chosen_on': round(float(np.mean(inside)), 2), 'on_the_other_half': round(float(np.mean(outside)), 2)}
out['seconds'] = round(time.time() - t0)
save()
print(json.dumps(out, indent=1))
