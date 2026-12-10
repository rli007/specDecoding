#!/usr/bin/env python3
"""Card H34: how fast would perfect picking be, and what would it take to pass it?  Saved lists, seconds.

A perfect picker keeps exactly the right branch, so it is limited only by the drafter: a round ends when the right word is
not among the drafter's top k, or after 12 words.  `always` pretends the right word is always listed.  Times from
lab/price.py: at 24 rows like today, and at 14 rows, since a perfect picker needs one branch of 12 and the first word.

    python3 research/branch_judge_20261209/ceiling.py
"""
import json
import judge as J
r, recs, S, price = J.r, J.recs, J.S, J.price
out = {'systems': {}, 'tokens_per_round': {}}
for k in (1, 4, 10, 16, 32, 'always'):
    n = 0
    for rec in recs:
        T, o = rec['tokens'], 0
        while o < len(T):
            i = 0
            while i < S and o + 1 + i < len(T) and (k == 'always' or T[o + 1 + i] in rec['ids'][o][i][:k]):
                i += 1
            o, n = o + i + 1, n + 1
    out['tokens_per_round'][str(k)] = round(sum(len(x['tokens']) for x in recs)/n, 3)
for gb in (32.0, 64.0):
    B = price.Basis('nf4', gb)
    d, plain = price.dflash_draft_ms(B, 13)[0], price.plain_ms(B)
    plain = plain[0] if isinstance(plain, tuple) else plain
    v24, v14 = price.verify_ms(B, 24)[0], price.verify_ms(B, 14)[0]
    out['systems'][f'{gb:g}'] = {'plain_ms': round(plain, 2), 'round_ms_24_rows': round(v24 + d, 2), 'round_ms_14_rows': round(v14 + d, 2), 'draft_ms': round(d, 2), 'no_guessing_tokens_per_s': round(1000/plain, 2),
                                 'today_tokens_per_s': round(4342.8/(v24 + d), 2), 'perfect_tokens_per_s': {k: [round(1000*t/(v24 + d), 2), round(1000*t/(v14 + d), 2)] for k, t in out['tokens_per_round'].items()},
                                 'tokens_per_round_for_50': round(50*(v24 + d)/1000, 2)}
(J.HERE/'ceiling.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
