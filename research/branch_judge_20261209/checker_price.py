#!/usr/bin/env python3
"""Card H35: what a one-read checker would cost on the reference system, by size.  Arithmetic, seconds; a bound.

The checker: one transformer layer of width d.  64 rows: the round's first word and 63 guesses.  Each row sees the target's
last state, the drafter's 12 states and its own branch, so it never reads the conversation's cache.  Weights: two
4096-to-d projections (words, states), attention 4 d^2, a gated MLP of width 2d (6 d^2), d to 256, and a 256-number
table for every word, streamed whole.  Time: bytes at 4 bits and the DRAM rate, plus multiply-adds at half the array's
peak, one after the other.  NOT priced: the vector unit, launches, choosing the guesses.

`steps`: the same model run eight times a round, eight guesses at a time (Weaver's way), streaming its layer each time and the word table once.

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/checker_price.py
"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402
V, ROWS = 128256, 64
J = json.loads((HERE/'judge.json').read_text())['arms']
LM = json.loads((HERE/'small_lm_judge.json').read_text())['arms']
t0, t3, t1 = J['ddtree_24']['tokens_per_round'], LM['three_24']['tokens_per_round'], LM['llama32_1b_24']['tokens_per_round']
out = {'tokens_per_round': {'today': t0, 'tiny_judge': t3, 'one_billion': t1}, 'systems': {}}
for gb in (32.0, 64.0):
    B = price.Basis('nf4', gb)
    v = price.verify_ms(B, 24)[0] + price.dflash_draft_ms(B, 13)[0]
    base = 1000*t0/v
    s = out['systems'][f'{gb:g}'] = {'round_ms': round(v, 2), 'sizes': {}}
    for d in (256, 512, 1024, 2048):
        layer = 2*4096*d + 10*d*d + 256*d
        table = 256*V
        read = (layer + table)*.5/1e6/gb
        compute = ROWS*(layer + table)/4096/.5/1e6
        one = read + compute
        steps = (8*layer + table)*.5/1e6/gb + compute
        s['sizes'][str(d)] = {'million_numbers': round((layer + table)/1e6, 1), 'read_ms': round(read, 2), 'compute_ms': round(compute, 2), 'one_read_ms': round(one, 2), 'eight_reads_ms': round(steps, 2),
                              'tokens_per_round_for_20_pct': round(1.2*base*(v + one)/1000, 3), 'for_20_pct_over_today_pct': round(100*(1.2*(v + one)/v - 1), 1),
                              'gain_pct_if': {k: round(100*(1000*t/(v + one)/base - 1), 2) for k, t in {'tiny_judge': t3, 'a_third': t3 + (t1 - t3)/3, 'half': (t1 + t3)/2, 'three_quarters': t3 + .75*(t1 - t3), 'all': t1}.items()}}
(HERE/'checker_price.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
