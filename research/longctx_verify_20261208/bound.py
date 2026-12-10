#!/usr/bin/env python3
"""Ceiling for lossless tree verification at long context on Sphinx (card H25).  Arithmetic on saved compiles, seconds.

Saved one-layer compiles of the NF4 target at 1, 8, 24, 32 and 64 rows over 1,152, 1,280 and 2,048 cache slots
(research/attention_slots_20261201/slots.csv; Voyager db08440, 64x64 array, 1 GHz, 32 GB/s) report the cycles of
the three kernels that walk the key axis.  Fitted on those points, per decoder layer:

  softmax            = a_s * rows * slots                 (each row normalises its own scores)
  attention matmuls  = a_m * slots + b_m * rows * slots   (the K and V stream, shared by the rows, plus a per-row part)
  value requantize   = a_r * slots                        (cached values re-quantized on every pass, shared)

A pass at `rows` and `slots` is priced as the compiled 2,048-slot pass at that width (lab/price.py) plus 32 layers
times the change in those kernels.  Context C uses C slots (the tight allocation of card H16).  The DFlash pass
grows with slots along the line through its 1,280- and 2,048-slot compiles.  Tokens per round at each width are
the NF4 DDTree yields on 80 MT-Bench first turns (research/sd_sensitivity_20261128/curves.csv), held fixed at
every context: long-context acceptance is not measured.

Schedules (all lossless: same arithmetic, different data movement), each with its own plain step:
  today        the fitted compile, extrapolated linearly in slots
  onchip       softmax at the vector unit's rate, scores never leaving the chip: 32 heads / 128 lanes cycles per
               (row, slot) instead of the fitted a_s
  onchip_once  as onchip, and cached values stored in their pass format once instead of re-quantized per pass

    OMP_NUM_THREADS=1 python research/longctx_verify_20261208/bound.py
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
LAYERS, HEADS, LANES, GHZ = 32, 32, 128, 1.0
CONTEXTS = (1024, 2048, 4096, 8192, 16384, 32768)
BASE_SLOTS = 2048


def lstsq(rows_x, ys):
    """Least squares without numpy: normal equations for a few unknowns."""
    k = len(rows_x[0])
    a = [[sum(x[i]*x[j] for x in rows_x) for j in range(k)] for i in range(k)]
    b = [sum(x[i]*y for x, y in zip(rows_x, ys)) for i in range(k)]
    for i in range(k):                                   # Gauss-Jordan
        p = a[i][i]
        a[i] = [v/p for v in a[i]]
        b[i] /= p
        for r in range(k):
            if r != i:
                f = a[r][i]
                a[r] = [vr - f*vi for vr, vi in zip(a[r], a[i])]
                b[r] -= f*b[i]
    return b


pts = [r for r in csv.DictReader(open(ROOT/'research/attention_slots_20261201/slots.csv')) if r['kind'] == 'target']
seen, uniq = set(), []
for r in pts:
    key = (int(r['rows']), int(r['cache_slots']))
    if key not in seen:
        seen.add(key)
        uniq.append(r)
N = [int(r['rows']) for r in uniq]
S = [int(r['cache_slots']) for r in uniq]
a_s, = lstsq([[n*s] for n, s in zip(N, S)], [float(r['softmax_cycles']) for r in uniq])
a_m, b_m = lstsq([[s, n*s] for n, s in zip(N, S)], [float(r['attention_matmul_cycles']) for r in uniq])
a_r, = lstsq([[s] for s in S], [float(r['value_requantize_cycles']) for r in uniq])
fit_err = max(abs(a_s*n*s + a_m*s + b_m*n*s + a_r*s
                  - (float(r['softmax_cycles']) + float(r['attention_matmul_cycles']) + float(r['value_requantize_cycles'])))
                  / (float(r['softmax_cycles']) + float(r['attention_matmul_cycles']) + float(r['value_requantize_cycles']))
              for n, s, r in zip(N, S, uniq))
floor_s = HEADS/LANES

draft_pts = {int(r['cache_slots']): float(r['pass_ms']) for r in csv.DictReader(open(ROOT/'research/attention_slots_20261201/slots.csv'))
             if r['kind'] == 'draft'}
draft_slope = (draft_pts[2048] - draft_pts[1280])/(2048 - 1280)

yields = {int(r['N']): float(r['tokens_per_round']) for r in csv.DictReader(open(ROOT/'research/sd_sensitivity_20261128/curves.csv'))
          if r['method'] == 'DFlash + DDTree' and r['knob'] == 'N' and r['precision'] == 'nf4' and r['gb_s'] == '32'
          and int(r['N']) <= 64}


def key_axis(rows, slots, schedule):
    soft = (a_s if schedule == 'today' else floor_s)*rows*slots
    mat = a_m*slots + b_m*rows*slots
    req = 0.0 if schedule == 'onchip_once' else a_r*slots
    return soft + mat + req


def pass_ms(rows, slots, schedule):
    base = price.plain_ms(R) if rows == 1 else price.verify_ms(R, rows)[0]
    return base + LAYERS*(key_axis(rows, slots, schedule) - key_axis(rows, BASE_SLOTS, 'today'))/(GHZ*1e6)


out, best = [], {}
for c in CONTEXTS:
    draft = draft_pts[2048] + draft_slope*(c - 2048)
    for sched in ('today', 'onchip', 'onchip_once'):
        plain = pass_ms(1, c, sched)
        for n in sorted(yields):
            if n < 2:
                continue
            v = pass_ms(n, c, sched)
            rnd = v + draft
            row = {'context': c, 'schedule': sched, 'rows': n, 'tokens_per_round': yields[n], 'plain_ms': round(plain, 3),
                   'verify_ms': round(v, 3), 'draft_ms': round(draft, 3), 'round_ms': round(rnd, 3),
                   'row_price_ms': round((pass_ms(64, c, sched) - pass_ms(24, c, sched))/40, 4),
                   'tokens_per_s': round(1000*yields[n]/rnd, 3), 'speedup_over_plain': round(yields[n]*plain/rnd, 4)}
            out.append(row)
            k = (c, sched)
            if k not in best or row['tokens_per_s'] > best[k]['tokens_per_s']:
                best[k] = row
summary = {'basis': 'Llama-3.1-8B-Instruct NF4 target, DFlash + DDTree, Voyager db08440 one-layer compiles scaled x32, 64x64 array, '
                    '1 GHz, 32 GB/s; NF4 DDTree yields on 80 MT-Bench first turns held fixed at every context (oracle replay); '
                    'linear extrapolation beyond 2,048 slots; hypothetical schedules',
           'fit_cycles_per_layer': {'softmax_per_row_slot': round(a_s, 4), 'matmul_shared_per_slot': round(a_m, 3),
                                    'matmul_per_row_slot': round(b_m, 4), 'value_requantize_per_slot': round(a_r, 3),
                                    'softmax_floor_per_row_slot': floor_s, 'max_relative_fit_error_pct': round(100*fit_err, 2)},
           'draft_ms_per_1k_slots': round(1024*draft_slope, 4),
           'best': {f'{c}_{s}': {k: best[c, s][k] for k in ('rows', 'tokens_per_s', 'speedup_over_plain', 'round_ms', 'plain_ms', 'row_price_ms')}
                    for c, s in best},
           'gain_of_onchip_over_today_pct': {str(c): round(100*(best[c, 'onchip']['tokens_per_s']/best[c, 'today']['tokens_per_s'] - 1), 2) for c in CONTEXTS},
           'gain_of_onchip_once_over_today_pct': {str(c): round(100*(best[c, 'onchip_once']['tokens_per_s']/best[c, 'today']['tokens_per_s'] - 1), 2) for c in CONTEXTS}}
(HERE/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
with (HERE/'bound.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
print(json.dumps(summary['fit_cycles_per_layer']), summary['draft_ms_per_1k_slots'])
for c in CONTEXTS:
    print(c, ' | '.join(f"{s}: N={best[c, s]['rows']} {best[c, s]['tokens_per_s']} tok/s, x{best[c, s]['speedup_over_plain']}, row {best[c, s]['row_price_ms']} ms"
                        for s in ('today', 'onchip', 'onchip_once')))
print('gain onchip', summary['gain_of_onchip_over_today_pct'])
print('gain onchip_once', summary['gain_of_onchip_once_over_today_pct'])
