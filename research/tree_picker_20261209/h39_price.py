#!/usr/bin/env python3
"""Card H39, after the audit of 2026-12-10: what the gains read at other prices for the 1B.  Arithmetic on saved files; seconds.

    python research/tree_picker_20261209/h39_price.py        writes h39_price.json

The 1B's time is not priced by lab/price.py.  helper_ms in pickers.py, which every result file was charged with, stretches
one one-row compile (2,048 cache slots) to 64 rows and to a 128-slot cache that has never been compiled.  Since 2026-12-10
the 64-row pass is compiled at 2,048 slots and at 256 slots (compile_1b.py, helper_compiled.json), and those prices are
used here.  The compiles hold no log-softmax over the vocabulary; its price per row is taken from the DFlash drafter's compile.  A pooled gain moves with extra time d a round as
(1 + gain) * ms / (ms + d) - 1, exactly, because every round pays d.  No interval: that needs per-prompt results.
"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent


def helper_ms(past, rows=64, layers=16):                             # the formula of pickers.py, copied so that this needs no data
    w = past/2048
    return layers*(1.073 + .474*w) + 4.353 + (rows - 1)*layers*(16186*w + 5022)/1e6


done = json.loads((HERE/'helper_compiled.json').read_text())['runs']
c256, c2048 = (done[f'rows 64, prefix {p}, cache {c}']['extrapolated_full_model_ms'] for p, c in ((128, 256), (1024, 2048)))
dflash = HERE.parent/'fig2_sphinx_calibrated_20261103/runs_bw32/dflash_block_nf4_b13_c5'
soft = next(k for k in json.loads((dflash/'operations.json').read_text())['kernels'] if k['kernel'] == 'log_softmax')['span']
soft_ms = 64*soft/json.loads((dflash/'summary.json').read_text())['head_rows']/1e6      # one cycle is one nanosecond
old, new = json.loads((HERE/'h39_stop.json').read_text())['out_of_fold'], json.loads((HERE/'fresh_look_H39.json').read_text())['groups']
rows = {'old 80, champion': old, 'fresh locked, champion': new['locked']['suggest_1b_grow'], 'fresh open, champion': new['open']['suggest_1b_grow']}
judge = {'old 80, champion': 11.18, 'fresh locked, champion': new['locked']['judge_look']['gain_pct'], 'fresh open, champion': new['open']['judge_look']['gain_pct']}
charged, full = helper_ms(128), helper_ms(2048)
LOW, HIGH = 1.31, 1.82                                               # ms a round the charge leaves out, by the audit's arithmetic on saved kernels
extra = {'compiled_256_slots': c256 - charged, 'compiled_256_slots_plus_log_softmax': c256 + soft_ms - charged, 'compiled_2048_slots': c2048 - charged,
         'as_charged': 0.0, 'with_unpriced_work_low': LOW, 'with_unpriced_work_high': HIGH, 'helper_at_2048_slots': full - charged}
out = {'helper_ms_compiled_64_rows_256_slots': round(c256, 3), 'helper_ms_compiled_64_rows_2048_slots': round(c2048, 3), 'log_softmax_64_rows_ms': round(soft_ms, 3),
       'helper_ms_compiled_256_slots_plus_log_softmax': round(c256 + soft_ms, 3), 'helper_ms_compiled_one_row_256_slots': round(done['rows 1, prefix 128, cache 256']['extrapolated_full_model_ms'], 3),
       'helper_ms_compiled_one_row_2048_slots': round(done['rows 1, prefix 1024, cache 2048']['extrapolated_full_model_ms'], 3),
       'helper_ms_charged_128_slots': round(charged, 3), 'helper_ms_at_2048_slots': round(full, 3), 'helper_ms_formula_at_256_slots': round(helper_ms(256), 2), 'unpriced_work_low_ms': LOW, 'unpriced_work_high_ms': HIGH,
       'note': 'the unpriced work is the audit\'s arithmetic, not a compile: the head on 64 rows, the log-softmax over the vocabulary, small kernels; judge_look on the old 80 is +11.18 (results.csv)',
       'groups': {}}
for name, d in rows.items():
    g, ms = d['gain_pct'], d['ms_a_round']
    at = lambda e: round(100*((1 + g/100)*ms/(ms + e) - 1), 2)
    out['groups'][name] = {'ms_a_round': ms, **{f'gain_pct_{k}': at(e) for k, e in extra.items()}, 'points_lost_per_ms': round(at(0) - at(1), 2),
                           'tiny_judge_alone_gain_pct': judge[name],
                           'helper_ms_at_which_the_1b_stops_paying_over_the_tiny_judge': round(charged + ms*((1 + g/100)/(1 + judge[name]/100) - 1), 1),
                           'helper_ms_at_which_the_gain_is_20_pct': round(charged + ms*((1 + g/100)/1.20 - 1), 2)}
(HERE/'h39_price.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
