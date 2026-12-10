#!/usr/bin/env python3
"""Card H39: when the right token is outside the drafter's top 16, how often is it among the squeezed 1B's own best?

    OMP_NUM_THREADS=1 python lists_1b.py          seconds; saved data; writes h39_lists.json

Counted after the true words, at every position and slot of the 80 answers (not only the ones a round reaches).
"""
import json
import numpy as np
import harness as h

f = np.load(h.HERE/'inputs/suggest_1b.npz')
groups = {'slots 1 to 4': range(0, 4), 'slots 5 to 8': range(4, 8), 'slots 9 to 12': range(8, 12), 'all slots': range(12)}
n = np.zeros((12, 6), np.int64)                                   # tries, outside the drafter's 16, then in the 1B's top 1, 4, 8, 16
for p in h.PROMPTS:
    own = f[f'ownt_ids_{p.q}']
    for o in range(p.last):
        for k in range(min(h.S, p.last - o)):
            t = p.T[o + 1 + k]
            n[k, 0] += 1
            if t not in p.ids[o, k, :16]:
                at = np.nonzero(own[o + k] == t)[0]
                r = int(at[0]) if len(at) else 99
                n[k, 1:] += [1, r < 1, r < 4, r < 8, r < 16]
out = {'basis': 'Llama 3.2 1B at 4 bits looking back 128 tokens; DFlash lists for the NF4 Llama-3.1-8B-Instruct target; 80 MT-Bench first turns; after the true words', 'groups': {}}
for name, ks in groups.items():
    s = n[list(ks)].sum(0)
    out['groups'][name] = {'tries': int(s[0]), 'outside_drafter_top_16_pct': round(100*s[1]/s[0], 1), **{f'of_those_in_1b_top_{m}_pct': round(100*s[i]/s[1], 1) for i, m in ((2, 1), (3, 4), (4, 8), (5, 16))}}
(h.HERE/'h39_lists.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out['groups'], indent=1))
