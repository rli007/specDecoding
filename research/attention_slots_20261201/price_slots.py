#!/usr/bin/env python3
"""Re-price the baseline decoder with the cache sized closer to the filled length (card H16).  CPU, seconds.

Reads the compiles made by compile.py (runs/*/summary.json) and the saved 80-prompt yields by tree size.
Writes slots.csv (one row per compile), priced.csv (the decoder at each cache size and tree size) and
summary.json.  Cache sizes that were not compiled (the filled length) are a straight line through the
compiled sizes and are labeled as extrapolated.

    python research/attention_slots_20261201/price_slots.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT/'lab'))
import compile as compiles  # noqa: E402
import price  # noqa: E402

YIELDS = ROOT/'research/make_rows_pay_20261130/dflash_bound.csv'
BASELINE = 2048
PREFIX = 1024


def yields():
    out = {}
    with YIELDS.open(newline='') as f:
        for r in csv.DictReader(f):
            if r['precision'] == 'nf4' and r['split'] == 'all80' and r['selection'].startswith('ddtree_'):
                out[int(r['selection'].split('_')[1])] = float(r['tokens_per_round'])
    return out


def line(points, x):
    """Least-squares straight line through (x, y) points, evaluated at x."""
    n = len(points)
    mx, my = sum(p[0] for p in points)/n, sum(p[1] for p in points)/n
    slope = sum((p[0] - mx)*(p[1] - my) for p in points)/sum((p[0] - mx)**2 for p in points)
    return my + slope*(x - mx), slope


CLASSES = (('output head', lambda n, k: 'lm_head' in n), ('FFN projections', lambda n, k: 'mlp' in n and 'proj' in n),
           ('attention projections and feature fusion', lambda n, k: 'proj' in n or n == 'fc' or n.endswith('_fc')),
           ('softmax', lambda n, k: 'softmax' in n), ('attention matmuls', lambda n, k: n.startswith('matmul_mx')),
           ('value re-quantization', lambda n, k: n.startswith('quantize_mx') and k['read_bytes'] >= 2_000_000))


def layer_window(ops):
    """The decoder layer's span, as profile_target.py measures it: records whose node or kernel names layer 0."""
    recs = [r for r in ops['records'] if 'layers_0_' in r['node_name'] + r['kernel']]
    return min(r['start'] for r in recs), max(r['end'] for r in recs)


def anatomy():
    """One baseline round (24-row target pass + drafter pass, 2,048 slots) by kernel class, against its weight streams.

    Target kernels inside the decoder-layer window are scaled to 32 layers; kernels outside it (embedding, final norm,
    output head) run once per pass.  This reproduces profile_target.py's extrapolation (rest + 32 x layer span)."""
    out, total_ms, stream_ms, kernel_ms = {}, 0.0, 0.0, 0.0
    weight_kernel_ms = other_kernel_ms = 0.0
    for kind, name, layers in (('target', 'target_nf4_n24_s2048', price.LAYERS), ('drafter', 'draft_nf4_n13_s2048', 1)):
        run = HERE/'runs'/name
        js = json.loads((run/'summary.json').read_text())
        ops = json.loads((run/'operations.json').read_text())
        head_bytes = next(k['read_bytes'] for k in ops['kernels'] if 'lm_head' in k['kernel'])
        lo, hi = layer_window(ops) if kind == 'target' else (None, None)
        reads_weights = {r['kernel'] for r in ops['records'] if r.get('category') == 'weight'}
        for k in ops['kernels']:
            label = next((c for c, test in CLASSES if test(k['kernel'], k)), 'norms and the rest')
            inside = kind == 'target' and k['start'] >= lo and k['end'] <= hi
            ms = (layers if inside else 1)*k['span']/1e6
            out.setdefault(label, {'target': 0.0, 'drafter': 0.0})[kind] += ms
            kernel_ms += ms
            if k['kernel'] in reads_weights:
                weight_kernel_ms += ms
            else:
                other_kernel_ms += ms
        if kind == 'target':
            total_ms += js['extrapolated_full_model_ms']
            layer_weights = js['dram_weight_bytes'] - head_bytes            # one layer's weights: everything but the head
            stream_ms += (layers*layer_weights + head_bytes)/(js['hardware']['dram_bandwidth']*1e9)*1e3
        else:
            total_ms += js['latency_ms']
            stream_ms += js['dram_weight_bytes']/(js['hardware']['dram_bandwidth']*1e9)*1e3
    table = [{'kernels': label, 'target_ms': round(v['target'], 3), 'drafter_ms': round(v['drafter'], 3), 'round_ms': round(v['target'] + v['drafter'], 3),
              'share_of_round_pct': round(100*(v['target'] + v['drafter'])/total_ms, 2)} for label, v in sorted(out.items(), key=lambda kv: -(kv[1]['target'] + kv[1]['drafter']))]
    key_axis = sum(r['round_ms'] for r in table if r['kernels'] in ('softmax', 'attention matmuls', 'value re-quantization'))
    return {'round_ms': round(total_ms, 3), 'kernel_sum_ms': round(kernel_ms, 3),
            'weight_stream_ms': round(stream_ms, 3), 'above_weight_stream_ms': round(total_ms - stream_ms, 3),
            'above_weight_stream_pct': round(100*(total_ms - stream_ms)/total_ms, 2),
            'time_in_weight_kernels_ms': round(weight_kernel_ms, 3), 'time_in_other_kernels_ms': round(other_kernel_ms, 3),
            'time_in_other_kernels_pct': round(100*other_kernel_ms/total_ms, 2),
            'weight_kernels_above_their_stream_ms': round(weight_kernel_ms - stream_ms, 3),
            'key_axis_kernels_ms': round(key_axis, 3), 'key_axis_kernels_pct': round(100*key_axis/total_ms, 2), 'by_kernel_class': table}


def slope(points):
    """Least-squares ms per row through (rows, ms) points."""
    return line(points, 0)[1]


def main():
    rows = compiles.summary()
    target = {}
    for r in rows:
        if r['kind'] == 'target':
            target.setdefault(r['rows'], {})[r['cache_slots']] = r['pass_ms']
    draft = {r['cache_slots']: r['pass_ms'] for r in rows if r['kind'] == 'draft'}
    for n, table in target.items():                                   # the 2,048-slot price of every row count, from the saved compiles
        if BASELINE not in table and n > 1:
            ms, how = price.verify_ms(price.REFERENCE, n)
            if how == 'compiled':
                table[BASELINE] = ms
    # The controls compiled here must equal the prices every other study uses.
    for n, table in target.items():
        if BASELINE in table:
            ref = price.plain_ms(price.REFERENCE) if n == 1 else price.verify_ms(price.REFERENCE, n)[0]
            assert abs(table[BASELINE] - ref) < 1e-3, (n, table[BASELINE], ref)
    assert abs(draft[BASELINE] - price.dflash_draft_ms(price.REFERENCE, 13)[0]) < 1e-3
    tokens = yields()
    y16 = 4.4247                                                    # the 16-prompt yield of CLAIMS.md A5, for the headline row
    sizes = sorted({s for t in target.values() for s in t}, reverse=True)
    priced, summary = [], {'basis': 'NF4, 32 GB/s, 64x64 array, Voyager db08440, 1,024-token prefix', 'compiled_cache_sizes': sizes, 'by_cache': {}}
    for slots in sizes + ['filled']:
        def pass_ms(n):
            table = target[n]
            if slots != 'filled':
                return table.get(slots), 'compiled'
            if len(table) < 2:
                return None, 'missing'
            value, _ = line(sorted(table.items()), PREFIX + n)      # the filled length: the prefix plus this pass's rows
            return value, f'straight line through {len(table)} compiled sizes, at {PREFIX + n} slots'
        plain, note1 = pass_ms(1)
        # The drafter is compiled at 2,048 and 1,280 slots (and at 1,088, where it is slower than at 1,280: not used).
        if slots == BASELINE:
            d, d_note = draft[BASELINE], 'compiled'
        elif slots == 1280:
            d, d_note = draft[1280], 'compiled'
        else:
            d, d_note = draft[1280], 'drafter priced at 1,280 slots, its smallest consistent compile'
        entry = {'plain_ms': None if plain is None else round(plain, 3), 'draft_ms': round(d, 3), 'draft_note': d_note, 'trees': {}}
        for n in (24, 32, 64):
            v, note = pass_ms(n)
            if v is None or plain is None:
                continue
            round_ms = v + d
            row = {'cache_slots': slots, 'rows': n, 'verify_ms': round(v, 3), 'draft_ms': round(d, 3), 'round_ms': round(round_ms, 3),
                   'plain_ms': round(plain, 3), 'tokens_per_round_80_prompts': tokens[n], 'tokens_per_s': round(1000*tokens[n]/round_ms, 3),
                   'speedup_over_plain': round(tokens[n]*plain/round_ms, 3), 'price_note': note}
            priced.append(row)
            entry['trees'][str(n)] = row
        v24, _ = pass_ms(24)
        v64, _ = pass_ms(64)
        if v24 is not None and v64 is not None:
            entry['ms_per_extra_row_24_to_64'] = round((v64 - v24)/40, 4)
        fit_points = [(n, pass_ms(n)[0]) for n in (8, 24, 32, 64) if n in target and pass_ms(n)[0] is not None]
        if len(fit_points) == 4:
            entry['ms_per_extra_row_fit_8_24_32_64'] = round(slope(fit_points), 4)
        if '24' in entry['trees'] and '32' in entry['trees']:
            entry['rows_24_over_32_tokens_per_s_pct'] = round(100*(entry['trees']['24']['tokens_per_s']/entry['trees']['32']['tokens_per_s'] - 1), 2)
        if v24 is not None and plain is not None:
            round_ms = v24 + d
            entry['baseline_16_prompts'] = {'round_ms': round(round_ms, 3), 'tokens_per_s': round(1000*y16/round_ms, 3),
                                            'speedup_over_plain': round(y16*plain/round_ms, 3)}
        summary['by_cache'][str(slots)] = entry
    base = summary['by_cache'][str(BASELINE)]
    for key, entry in summary['by_cache'].items():
        if 'baseline_16_prompts' in entry:
            entry['verify_24_rows_saved_ms'] = round(base['trees']['24']['verify_ms'] - entry['trees']['24']['verify_ms'], 3)
            entry['verify_64_rows_saved_ms'] = round(base['trees']['64']['verify_ms'] - entry['trees']['64']['verify_ms'], 3)
            entry['plain_saved_ms'] = round(base['plain_ms'] - entry['plain_ms'], 3)
            entry['tokens_per_s_gain_pct'] = round(100*(entry['baseline_16_prompts']['tokens_per_s']/base['baseline_16_prompts']['tokens_per_s'] - 1), 2)
            entry['best_rows_80_prompts'] = max(entry['trees'], key=lambda n: entry['trees'][n]['tokens_per_s'])
            red = lambda new, old: round(100*(1 - new/old), 2)
            entry['reduction_pct'] = {'round': red(entry['baseline_16_prompts']['round_ms'], base['baseline_16_prompts']['round_ms']),
                                      'plain_step': red(entry['plain_ms'], base['plain_ms']),
                                      'verify_24_rows': red(entry['trees']['24']['verify_ms'], base['trees']['24']['verify_ms']),
                                      'verify_64_rows': red(entry['trees']['64']['verify_ms'], base['trees']['64']['verify_ms']),
                                      'drafter_pass': red(entry['draft_ms'], base['draft_ms']),
                                      'row_price_two_point': red(entry['ms_per_extra_row_24_to_64'], base['ms_per_extra_row_24_to_64'])}
            if 'ms_per_extra_row_fit_8_24_32_64' in entry and 'ms_per_extra_row_fit_8_24_32_64' in base:
                entry['reduction_pct']['row_price_fit'] = red(entry['ms_per_extra_row_fit_8_24_32_64'], base['ms_per_extra_row_fit_8_24_32_64'])
    # What the key-axis kernels still cost at the smallest compiled cache, 24 rows.
    smallest = min(s for s in target[24])
    left = next(r for r in rows if r['kind'] == 'target' and r['rows'] == 24 and r['cache_slots'] == smallest)
    summary['key_axis_cycles_per_layer_24_rows'] = {str(r['cache_slots']): {k: r[k] for k in ('softmax_cycles', 'attention_matmul_cycles', 'value_requantize_cycles')}
                                                   for r in rows if r['kind'] == 'target' and r['rows'] == 24}
    summary['key_axis_ms_left_per_24_row_pass_at_smallest_cache'] = round(32*(left['softmax_cycles'] + left['attention_matmul_cycles'] + left['value_requantize_cycles'])/1e6, 3)
    summary['one_round_at_2048_slots'] = anatomy()
    summary['drafter_pass_ms_by_cache'] = {str(s): round(v, 3) for s, v in sorted(draft.items(), reverse=True)}
    with (HERE/'anatomy.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(summary['one_round_at_2048_slots']['by_kernel_class'][0]))
        w.writeheader()
        w.writerows(summary['one_round_at_2048_slots']['by_kernel_class'])
    with (HERE/'priced.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(priced[0]))
        w.writeheader()
        w.writerows(priced)
    (HERE/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    for key, entry in summary['by_cache'].items():
        if 'baseline_16_prompts' not in entry:
            continue
        print(f'cache {key:>6}: plain {entry["plain_ms"]:7.2f}  verify24 {entry["trees"]["24"]["verify_ms"]:7.2f}  verify64 {entry["trees"]["64"]["verify_ms"]:7.2f}  '
              f'draft {entry["draft_ms"]:5.2f}  row {entry.get("ms_per_extra_row_24_to_64")} ms  baseline {entry["baseline_16_prompts"]["tokens_per_s"]} tok/s '
              f'({entry["tokens_per_s_gain_pct"]:+.2f}%), {entry["baseline_16_prompts"]["speedup_over_plain"]}x; best tree {entry["best_rows_80_prompts"]} rows')
    one = summary['one_round_at_2048_slots']
    print(f'one round {one["round_ms"]} ms; its weight streams {one["weight_stream_ms"]} ms; above them {one["above_weight_stream_ms"]} ms ({one["above_weight_stream_pct"]}%); '
          f'key-axis kernels {one["key_axis_kernels_ms"]} ms ({one["key_axis_kernels_pct"]}%)')
    for r in one['by_kernel_class']:
        print(f'   {r["kernels"]:42s} target {r["target_ms"]:8.3f}  drafter {r["drafter_ms"]:7.3f}  round {r["round_ms"]:8.3f} ms  {r["share_of_round_pct"]:5.2f}%')
    print('key-axis kernels still cost', summary['key_axis_ms_left_per_24_row_pass_at_smallest_cache'], 'ms per 24-row pass at the smallest compiled cache')


if __name__ == '__main__':
    main()
