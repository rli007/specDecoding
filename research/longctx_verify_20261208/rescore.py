#!/usr/bin/env python3
"""Card H25, rung 2: the long-context ceiling recomputed on compiled passes only.  Arithmetic, seconds.

Inputs: the one-layer NF4 compiles at 4K, 8K and 16K prefixes written by compile.py (compiled.csv; cache = prefix
+ 256 slots) and, for the 1K prefix, the tight-cache compiles of research/attention_slots_20261201 (1,280 slots).
For each context and width, a pass is the compiled 2,048-slot price at that width (lab/price.py) plus the change
the compiles show at 1, 24 and 64 rows, interpolated linearly in rows between those three widths.  The on-chip
schedule replaces each compiled softmax by the vector unit's rate with scores on chip, 32 heads / 128 lanes cycles
per (row, slot), over 32 layers.  The shared schedule (an upper bound added after the compiles, not part of the
card's prediction) also holds the attention matmul at its one-row cost, or at the array's MAC floor of
2 x 32 heads x 128 dims / 4,096 MACs per cycle = 2 cycles per (row, slot) if that is higher.  The DFlash pass grows along the line through its 1,280- and 2,048-slot compiles
(no drafter was compiled at long context).  Tokens per round: short-context NF4 DDTree yields on 80 MT-Bench first
turns (research/sd_sensitivity_20261128/curves.csv), held fixed.

    OMP_NUM_THREADS=1 python research/longctx_verify_20261208/rescore.py
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402

R = price.REFERENCE
LAYERS, FLOOR, MM_FLOOR = 32, 32/128, 2*32*128/4096
PRED = {4096: 1.3458, 8192: 2.3058, 16384: 4.2259}          # extrapolated row prices written in the card's prediction

old = [r for r in csv.DictReader(open(ROOT/'research/attention_slots_20261201/slots.csv')) if r['kind'] == 'target']
new = list(csv.DictReader(open(HERE/'compiled.csv')))
pts = {}
for r in old:
    if r['cache_slots'] in ('2048', '1280') and r['residual_length'] == '256':
        c = 2048 if r['cache_slots'] == '2048' else 1024
        pts[('ref' if c == 2048 else 1024), int(r['rows'])] = (float(r['pass_ms']), float(r['softmax_cycles']), int(r['cache_slots']),
                                                              float(r['attention_matmul_cycles']))
for r in new:
    pts[int(r['context']), int(r['rows'])] = (float(r['pass_ms']), float(r['softmax_cycles']), int(r['cache_slots']),
                                              float(r['attention_matmul_cycles']))
contexts = sorted({k[0] for k in pts if k[0] != 'ref' and all((k[0], n) in pts for n in (1, 24, 64))})

draft_pts = {int(r['cache_slots']): float(r['pass_ms']) for r in csv.DictReader(open(ROOT/'research/attention_slots_20261201/slots.csv'))
             if r['kind'] == 'draft'}
draft_slope = (draft_pts[2048] - draft_pts[1280])/(2048 - 1280)
yields = {int(r['N']): float(r['tokens_per_round']) for r in csv.DictReader(open(ROOT/'research/sd_sensitivity_20261128/curves.csv'))
          if r['method'] == 'DFlash + DDTree' and r['knob'] == 'N' and r['precision'] == 'nf4' and r['gb_s'] == '32' and int(r['N']) <= 64}


def delta(c, n, sched):
    """Change of a pass at width n from the 2,048-slot reference, interpolated between compiled widths 1, 24, 64."""
    def at(m):
        ms, soft, slots, mm = pts[c, m]
        if sched in ('onchip', 'shared'):
            ms -= LAYERS*(soft - FLOOR*m*slots)/1e6
        if sched == 'shared':
            ms -= LAYERS*(mm - max(pts[c, 1][3], MM_FLOOR*m*slots))/1e6
        return ms - pts['ref', m][0]
    lo, hi = (1, 24) if n <= 24 else (24, 64)
    return at(lo) + (at(hi) - at(lo))*(n - lo)/(hi - lo)


def pass_ms(c, n, sched):
    base = price.plain_ms(R) if n == 1 else price.verify_ms(R, n)[0]
    return base + delta(c, n, sched)


rows, best = [], {}
for c in contexts:
    slots = pts[c, 24][2]
    draft = draft_pts[2048] + draft_slope*(slots - 2048)
    for sched in ('today', 'onchip', 'shared'):
        plain = pass_ms(c, 1, sched)
        for n in sorted(yields):
            v = pass_ms(c, n, sched)
            row = {'context': c, 'cache_slots': slots, 'schedule': sched, 'rows': n, 'tokens_per_round': yields[n],
                   'plain_ms': round(plain, 3), 'verify_ms': round(v, 3), 'draft_ms': round(draft, 3),
                   'row_price_ms': round((pass_ms(c, 64, sched) - pass_ms(c, 24, sched))/40, 4),
                   'tokens_per_s': round(1000*yields[n]/(v + draft), 3), 'speedup_over_plain': round(yields[n]*plain/(v + draft), 4)}
            rows.append(row)
            if (c, sched) not in best or row['tokens_per_s'] > best[c, sched]['tokens_per_s']:
                best[c, sched] = row
ref_row = (pts['ref', 64][0] - pts['ref', 24][0])/40
kernel_row_rate = {f'{c}_{k}': round((pts[c, 64][i] - pts[c, 24][i])/(40*pts[c, 64][2]), 3)
                   for c in contexts for k, i in (('softmax', 1), ('matmul', 3))}
softmax_rate = {f'{c}_{n}': round(pts[c, n][1]/(n*pts[c, n][2]), 4) for c in contexts for n in (24, 64)}
summary = {
    'basis': 'Llama-3.1-8B-Instruct NF4 target, one-layer Voyager db08440 compiles scaled x32, 64x64 array, 1 GHz, 32 GB/s, '
             'cache = prefix + 256 slots; DFlash pass on a line through two short-cache compiles; short-context NF4 DDTree '
             'yields on 80 MT-Bench first turns held fixed (oracle replay); on-chip softmax is a hypothetical schedule',
    'contexts_compiled': contexts,
    'row_price_ms_2048_slots': round(ref_row, 4),
    'row_price_ms': {str(c): best[c, 'today']['row_price_ms'] for c in contexts},
    'row_price_vs_extrapolation_pct': {str(c): round(100*(best[c, 'today']['row_price_ms']/PRED[c] - 1), 2) for c in contexts if c in PRED},
    'softmax_cycles_per_row_slot': softmax_rate,
    'row_cycles_per_slot_24_to_64': kernel_row_rate,
    'best': {f'{c}_{s}': {k: best[c, s][k] for k in ('rows', 'tokens_per_s', 'speedup_over_plain', 'plain_ms', 'verify_ms', 'row_price_ms')}
             for c, s in best},
    'gain_of_onchip_over_today_pct': {str(c): round(100*(best[c, 'onchip']['tokens_per_s']/best[c, 'today']['tokens_per_s'] - 1), 2) for c in contexts},
    'gain_of_shared_over_today_pct': {str(c): round(100*(best[c, 'shared']['tokens_per_s']/best[c, 'today']['tokens_per_s'] - 1), 2) for c in contexts},
}
if 16384 in contexts:
    summary['kill_rule'] = {'row_price_16k_over_2048': round(best[16384, 'today']['row_price_ms']/ref_row, 3),
                            'onchip_gain_16k_pct': summary['gain_of_onchip_over_today_pct']['16384']}
(HERE/'compiled_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
with (HERE/'compiled_bound.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print(json.dumps(summary, indent=1))
