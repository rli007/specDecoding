#!/usr/bin/env python3
"""Cards H36 to H38: free numbers behind three offshoots of the branch judge.  Saved data, one thread, half a minute.

  listed     given the branch is right so far (and within the drafter's top 32), how often the right word is in its top k
  split      tokens/s over today if DFlash is cut to n layers and keeps a share of the accepted words, by picker.  Layers are
             assumed to cost the same each; nothing was trained, so the share kept is a guess
  near_tie   how often a round ends at a word where the 4-bit target's own top two were within g logits (48 prompts)

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/offshoots.py
"""
import glob, json, os
import numpy as np
import judge as J, context as C
r, recs, S, M, price = J.r, J.recs, J.S, J.M, J.price
R = price.REFERENCE
V, D = price.verify_ms(R, 24)[0], price.dflash_draft_ms(R, 13)[0]
base = 1000*4.3428/(V + D)
layer = json.loads((r.ROOT/'research/onchip_drafter_20261209/hybrid.json').read_text())['per_layer_ms']
out = {'listed_pct': {}, 'split': {}, 'near_tie': {}}
hit = {k: 0 for k in (1, 2, 4, 8, 16, 32)}
n = 0
for x in recs:
    T = x['tokens']
    for o in range(len(T) - 1):
        for s in range(min(S, len(T) - o - 1)):
            ids = x['ids'][o][s]
            rank = ids.index(T[o + 1 + s]) if T[o + 1 + s] in ids else 99
            n += 1
            for k in hit:
                hit[k] += rank < k
            if rank >= 32:
                break
out['listed_pct'] = {str(k): round(100*v/n, 1) for k, v in hit.items()}
t3, t1 = 4.7671, 5.7083                                      # tokens per round: the tiny judge, and the 1B (context.json, small_lm_judge.json)
for layers in (5, 3, 2, 1):
    d = D - (5 - layers)*layer
    out['split'][str(layers)] = {'draft_ms': round(d, 1)}
    for name, tok, ms in (('tiny_judge', t3, .5), ('checker_third', t3 + (t1 - t3)/3, 2.94), ('checker_half', (t3 + t1)/2, 2.94)):
        out['split'][str(layers)][name] = {f'{k}': round(100*(1000*tok*k/100/(V + d + ms)/base - 1), 1) for k in (100, 97, 94, 90)}
margins = {}
for f in glob.glob(str(r.ROOT/'research/target_input_bits_20261201/runs_gpu/q*.json')):
    arm = json.loads(open(f).read()).get('arms', {}).get('T0')
    if arm:
        margins[int(os.path.basename(f)[1:-5])] = arm
J.features = C.features
X, Y, Q = J.examples()
F = np.array([r.fold(q) for q in Q])
nets = {f: J.train(X[F != f], Y[F != f], J.DRAFT + J.PAIR + C.CTX, 0) for f in range(5)}
tie, allw, stops, words = {.25: 0, .5: 0, 1: 0}, {.25: 0, .5: 0, 1: 0}, 0, 0
for x in recs:
    q, T, o = x['question_id'], x['tokens'], 0
    if q not in margins:
        continue
    assert margins[q]['tokens'] == T
    mg = margins[q]['margins']
    for g in mg[1:]:
        words += 1
        for k in allw:
            allw[k] += g < k
    while o < len(T) - 1:
        t, k = J.tree(nets[r.fold(q)], x, o, 23), 0
        while k < S and o + 1 + k < len(T) and tuple(T[o + 1:o + 2 + k]) in t:
            k += 1
        o += k + 1
        if k < S and o < len(T):
            stops += 1
            for g in tie:
                tie[g] += mg[o] < g
out['near_tie'] = {'prompts': len(margins), 'round_ends_pct': {str(g): round(100*a/stops, 1) for g, a in tie.items()}, 'all_words_pct': {str(g): round(100*a/words, 1) for g, a in allw.items()}}
(C.HERE/'offshoots.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out))
