#!/usr/bin/env python3
"""Card H34: how many guesses in today's draft tree make sense?  Saved data, seconds, one thread.

On the 80 saved NF4 answers, rebuild the DDTree tree of every round and ask, for each guessed word, whether the target ever
wrote that word right after the one before it in 3.5 million words of its own answers (run_logs/path_prior_20261208, none
from MT-Bench).  used = accepted by the target; wasted = every other guess.  A pair counts as never written only when the
first word of the pair appears at least 20 times in that text.

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/look.py
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'path_prior_20261208'))
import replay as r  # noqa: E402
P, recs = r.Prior(r.ROOT/'run_logs/path_prior_20261208/answers_10000.npz'), r.load()
seen = set(P.bk.tolist())
never = lambda a, b: a*r.V + b not in seen and P.b_ctx[a] >= 20
out = {'prompts': len(recs), 'words_counted': P.tokens}
for rows in (24, 64):
    n = {k: [0, 0, 0] for k in ('used', 'wasted')}             # guesses, last pair never written, any pair on the path never written
    rounds = 0
    for rec in recs:
        T, o = rec['tokens'], 0
        while o < len(T):
            t = r.tree(P, rec['ids'][o], rec['lp'][o], rows - 1, 32, 0.0, 0.0, None, T[o])
            truth, k = T[o + 1:o + 13], 0
            while k < len(truth) and tuple(truth[:k + 1]) in t:
                k += 1
            for p in t:
                full = (T[o],) + p
                pairs = [never(a, b) for a, b in zip(full, full[1:])]
                c = n['used' if len(p) <= k and p == tuple(truth[:len(p)]) else 'wasted']
                c[0], c[1], c[2] = c[0] + 1, c[1] + pairs[-1], c[2] + any(pairs)
            o, rounds = o + k + 1, rounds + 1
    out[f'rows_{rows}'] = {'tokens_per_round': round(sum(len(x['tokens']) for x in recs)/rounds, 4), 'wasted_pct': round(100*n['wasted'][0]/(n['wasted'][0] + n['used'][0]), 1),
                           **{f'{k}_last_pair_never_written_pct': round(100*v[1]/v[0], 1) for k, v in n.items()}, **{f'{k}_any_pair_never_written_pct': round(100*v[2]/v[0], 1) for k, v in n.items()}}
(HERE/'look.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
