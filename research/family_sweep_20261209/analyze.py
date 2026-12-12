#!/usr/bin/env python3
"""Price the compiles of card H31 through lab/price.py and write the tables its README quotes.

    python3 research/family_sweep_20261209/analyze.py

Reads runs/ (through lab/price.py) and the saved 16-prompt acceptance in research/sphinx_vllm_methods_20261113/.
Writes ratios.csv, decoders.csv, models.csv, knobs.csv, nvfp4.csv and summary.json.  Bases not compiled yet are
left out, so it can be run while the compiles are still going.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG2 = ROOT/'research/fig2_sphinx_calibrated_20261103'
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402

BYTES = {'nf4': 0.5, 'int8': 1.0, 'bf16': 2.0, 'nvfp4': 0.5625, 'nvfp4_linear': 0.5625}   # per weight; nf4 and int8 without block scales
QWEN = {'Qwen3-8B': 'Qwen/Qwen3-8B', 'Qwen3-4B': 'Qwen/Qwen3-4B'}


def square(precision, gbps, size, **extra):
    return price.Basis(precision, float(gbps), size, 2*size, size, **extra)


def balance(b):
    """Memory's weights per cycle over the array's: 1 is balanced, 2 is twice the balanced bandwidth."""
    return b.gbps/(b.cols*BYTES[b.precision])


def verify(b, rows):
    try:
        ms, note = price.verify_ms(b, rows)
    except KeyError:
        return None
    return ms if ms is not None and note == 'compiled' else None


def plain(b):
    return price.costs()[0].get(b, {}).get(1)


def ratio(b, rows=24):
    return verify(b, rows)/plain(b) if plain(b) and verify(b, rows) else None


def write(name, rows):
    if not rows:
        return
    with (HERE/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    print(f'\n{name}')
    for r in rows:
        print('  ', {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})


def reference(precision, r):
    """The 64x64 Llama basis at the same precision and balance."""
    return price.Basis(precision, r*64*BYTES[precision])


def ratios():
    out = []
    plan = [('A', square('nf4', g, s)) for s, g in ((32, 16), (128, 64), (32, 32), (128, 128))]
    plan += [('C', square(p, g, s)) for p, s, g in (('int8', 32, 32), ('int8', 128, 128), ('bf16', 32, 64))]
    plan += [('D', price.Basis('nf4', float(g), model=m)) for m in QWEN.values() for g in (32, 64)]
    for group, b in plan:
        mine = ratio(b)
        if mine is None:
            continue
        ref = ratio(reference(b.precision, balance(b)))
        wide = ratio(b, 64)
        out.append({'group': group, 'model': b.model.split('/')[-1], 'precision': b.precision, 'array': f'{b.pe_rows}x{b.cols}', 'gbps': b.gbps,
                    'balance': balance(b), 'plain_ms': plain(b), 'plain_tok_s': 1000/plain(b), 'verify24_ms': verify(b, 24), 'verify24_over_plain': mine,
                    'reference_64x64_llama': ref, 'departure_pct': 100*(mine/ref - 1), 'verify64_over_plain': wide if wide else ''})
    return out


def acceptance():
    """{method: [(rows, depth, width, tokens per round)]} measured on Llama with the NF4 target, 16 prompts."""
    out = {'DFlash + DDTree': [], 'EAGLE-3 greedy': []}
    with price.SPHINX_NUMBERS.open(newline='') as f:
        for row in csv.DictReader(f):
            if row['basis'] == 'NF4, 32 GB/s' and row['method'] in out:
                depth, width = (0, 0) if row['method'].startswith('DFlash') else (int(x[1:]) for x in row['config'].split(',')[0].split('/'))
                out[row['method']].append((int(row['verify_rows']), depth, width, float(row['tokens_per_step'])))
    return out


def decode(b, rows_allowed=None):
    """The best decoder on a basis from the saved Llama NF4 acceptance, over every tree size priced between compiles."""
    best = {}
    compiled = [n for n in price.compiled_rows(b) if n >= 2]
    for method, options in acceptance().items():
        for rows, depth, width, tokens in options:
            if not compiled or not min(compiled) <= rows <= max(compiled) or (rows_allowed and rows not in rows_allowed):
                continue
            draft = price.dflash_draft_ms(b)[0] if method.startswith('DFlash') else price.eagle_draft_ms(b, depth, width)[0]
            if draft is None:
                continue
            p = price.round_price(b, tokens, rows, draft)
            if method not in best or p['speedup'] > best[method]['speedup']:
                best[method] = {**p, 'draft_ms': draft}
    return best


def decoders():
    out = []
    for b in (square('nf4', 16, 32), price.REFERENCE, square('nf4', 64, 128), price.ABOVE_BALANCE):
        for rows_allowed, kind in (({24}, '24 rows'), ({24, 30, 32, 60, 64}, 'best of 24 to 64 rows')):
            for method, p in decode(b, rows_allowed).items():
                out.append({'array': f'{b.pe_rows}x{b.cols}', 'gbps': b.gbps, 'method': method, 'choice': kind, 'rows': p['rows'],
                            'tokens_per_round': p['tokens_per_round'], 'verify_ms': p['verify_ms'], 'draft_ms': p['draft_ms'], 'round_ms': p['round_ms'],
                            'speedup': p['speedup'], 'tokens_per_s': p['tokens_per_s'], 'tokens_per_s_per_1000_multipliers': 1000*p['tokens_per_s']/(b.pe_rows*b.cols),
                            'verify_price': p['note']})
    return out


LAYER_24 = {'Llama-3.1-8B-Instruct': 'ctl_nf4_bw32_n24', 'Qwen3-8B': 'd_qwen8b_nf4_bw32_n24', 'Qwen3-4B': 'd_qwen4b_nf4_bw32_n24'}


def attention_share(name):
    """Share of one decoder layer of a 24-row pass spent in the attention matmuls, the softmax and the cache requantize.

    Reads operations.json, which is not kept in git; without it the share saved in models.csv is reused.
    """
    run = HERE/'runs'/LAYER_24[name]
    if not (run/'operations.json').exists():
        with (HERE/'models.csv').open(newline='') as f:
            return float(next(r['attention_pct_of_layer_24_rows'] for r in csv.DictReader(f) if r['model'] == name and float(r['gbps']) == 32.0))
    kernels = json.loads((run/'operations.json').read_text())['kernels']
    cycles = sum(k['span'] for k in kernels if k['kernel'].startswith(('matmul_mx', 'softmax'))
                 or (k['kernel'].startswith('quantize_mx') and k['read_bytes'] > 2e6))
    return 100*cycles/1e6/json.loads((run/'summary.json').read_text())['decoder_layer_ms']


def extra_cost():
    """Where the extra cost of a 24-row pass over a plain step sits, in percent of the plain step (NF4, 32 GB/s, 64x64).

    Like attention_share, reads operations.json; without it, the saved extra_cost.csv stands.
    """
    names = {'Llama-3.1-8B-Instruct': (FIG2/'runs_bw32'/'target_nf4_n1_r256', HERE/'runs'/'ctl_nf4_bw32_n24'),
             'Qwen3-8B': (HERE/'runs'/'d_qwen8b_nf4_bw32_n1', HERE/'runs'/'d_qwen8b_nf4_bw32_n24'),
             'Qwen3-4B': (HERE/'runs'/'d_qwen4b_nf4_bw32_n1', HERE/'runs'/'d_qwen4b_nf4_bw32_n24')}
    if not all((d/'operations.json').exists() for pair in names.values() for d in pair):
        return []

    def parts(d):
        js = json.loads((d/'summary.json').read_text())
        out = {'attention': 0.0, 'linear layers': 0.0}
        for k in json.loads((d/'operations.json').read_text())['kernels']:
            name = k['kernel']
            if name.startswith(('matmul_mx', 'softmax')) or (name.startswith('quantize_mx') and k['read_bytes'] > 2e6):
                out['attention'] += k['span']/1e6
            elif 'layers_0' in name and ('_proj' in name):
                out['linear layers'] += k['span']/1e6
        out['rest of the layer'] = js['decoder_layer_ms'] - out['attention'] - out['linear layers']
        out = {key: v*js['extrapolated_layers'] for key, v in out.items()}
        out['output head and other'] = js['rest_ms']
        return out, js['extrapolated_full_model_ms']

    rows = []
    for name, (one, many) in names.items():
        (a, plain_total), (b, total) = parts(one), parts(many)
        rows.append({'model': name, **{key: 100*(b[key] - a[key])/plain_total for key in a}, 'total': 100*(total - plain_total)/plain_total})
    return rows


def fixed_bandwidth():
    """NF4 Llama at one bandwidth, array size changing: the pairs compiled, with the decoder where the drafter was."""
    out = []
    for gbps, sizes in ((32, (32, 64)), (64, (64, 128))):
        for size in sizes:
            b = square('nf4', gbps, size)
            draft = price.dflash_draft_ms(b)[0]
            p = price.round_price(b, 4.4247, 24, draft) if draft else {}
            out.append({'gbps': gbps, 'array': f'{size}x{size}', 'plain_tok_s': 1000/plain(b), 'verify24_over_plain': ratio(b),
                        'dflash_speedup': p.get('speedup', ''), 'dflash_tok_s': p.get('tokens_per_s', '')})
    return out


def models():
    out = []
    for name, repo in (('Llama-3.1-8B-Instruct', price.LLAMA), *QWEN.items()):
        for gbps in (32.0, 64.0):
            b = price.Basis('nf4', gbps, model=repo)
            full = price.Basis('bf16', gbps, model=repo)
            if not ratio(b):
                continue
            dflash, eagle = price.dflash_draft_ms(b)[0], price.eagle_draft_ms(b, 5, 10)[0]
            borrowed = price.round_price(b, 4.4247, 24, dflash) if dflash else {}
            out.append({'model': name, 'gbps': gbps, 'plain_ms': plain(b), 'plain_tok_s': 1000/plain(b), 'bf16_plain_ms': plain(full) or '',
                        'quantization_speedup': plain(full)/plain(b) if plain(full) else '', 'verify24_over_plain': ratio(b), 'verify64_over_plain': ratio(b, 64) or '',
                        'dflash_ms': dflash or '', 'dflash_pct_of_plain': 100*dflash/plain(b) if dflash else '', 'eagle_d5k10_ms': eagle or '',
                        'ms_per_extra_row': (verify(b, 64) - verify(b, 24))/40 if verify(b, 64) else '',
                        'extra_row_pct_of_plain': 100*(verify(b, 64) - verify(b, 24))/40/plain(b) if verify(b, 64) else '',
                        'attention_pct_of_layer_24_rows': attention_share(name) if gbps == 32.0 else '',
                        'break_even_tokens_24_rows': borrowed.get('break_even_tokens', ''), 'tokens_per_round_for_3x': 3*borrowed['break_even_tokens'] if borrowed else '',
                        'speedup_with_llama_acceptance': borrowed.get('speedup', '')})
    return out


def knobs():
    ref, out = price.REFERENCE, []
    draft = price.dflash_draft_ms(ref)[0]
    round24 = verify(ref, 24) + draft
    for variant in ('1 MiB scratchpad', '4 MiB scratchpad', '256-lane vector unit'):
        b = ref._replace(variant=variant)
        for rows in (1, 24, 64):
            mine, base = (plain(b), plain(ref)) if rows == 1 else (verify(b, rows), verify(ref, rows))
            if mine:
                out.append({'knob': variant, 'gbps': 32, 'rows': rows, 'ms': mine, 'reference_ms': base, 'change_pct': 100*(mine/base - 1),
                            'round_change_pct': 100*(mine - base)/round24 if rows == 24 else ''})
    b, ref64 = price.ABOVE_BALANCE._replace(variant='64-lane MVU'), price.ABOVE_BALANCE
    if plain(b):
        out.append({'knob': '64-lane MVU', 'gbps': 64, 'rows': 1, 'ms': plain(b), 'reference_ms': plain(ref64), 'change_pct': 100*(plain(b)/plain(ref64) - 1), 'round_change_pct': ''})
    return out


def nvfp4():
    out = []
    for precision, label in (('nvfp4', "the compiler's NVFP4"), ('nvfp4_linear', 'NVFP4 linears, INT6 attention'), ('nf4', 'NF4')):
        b = price.Basis(precision, 64.0)
        if plain(b) and verify(b, 24):
            out.append({'config': label, 'plain_ms': plain(b), 'verify24_ms': verify(b, 24), 'verify24_over_plain': ratio(b)})
    return out


def main():
    for conflict in price.costs()[3]:
        print('CONFLICT', conflict)
    tables = {'ratios': ratios(), 'decoders': decoders(), 'models': models(), 'knobs': knobs(), 'nvfp4': nvfp4(),
              'extra_cost': extra_cost(), 'fixed_bandwidth': fixed_bandwidth()}
    for name, rows in tables.items():
        write(f'{name}.csv', rows)
    runs = sorted(p.parent.name for p in (HERE/'runs').glob('*/summary.json'))
    departures = [abs(r['departure_pct']) for r in tables['ratios']]
    b = price.REFERENCE
    at24 = {(r['array'], r['method']): r for r in tables['decoders'] if r['choice'] == '24 rows' and r['array'] != '64x64'}
    home = price.round_price(b, 4.4247, 24, price.dflash_draft_ms(b)[0])
    dflash = {size: at24[size, 'DFlash + DDTree'] for size in ('32x32', '128x128') if (size, 'DFlash + DDTree') in at24}
    above, narrow = price.ABOVE_BALANCE, price.ABOVE_BALANCE._replace(variant='64-lane MVU')
    draft64 = price.dflash_draft_ms(above)[0]
    mvu = {'plain_ms_128_lanes': plain(above), 'plain_ms_64_lanes': plain(narrow), 'verify24_over_plain_64_lanes': verify(above, 24)/plain(narrow),
           'dflash_speedup_128_lanes': price.round_price(above, 4.4247, 24, draft64)['speedup'],
           'dflash_speedup_64_lanes': price.round_price(above, 4.4247, 24, draft64)['speedup']*plain(narrow)/plain(above)} if plain(narrow) else {}
    extra = {'balanced_squares': {k: {'speedup': round(v['speedup'], 4), 'tokens_per_s': round(v['tokens_per_s'], 4),
                                      'speedup_vs_64x64_pct': round(100*(v['speedup']/home['speedup'] - 1), 2)} for k, v in dflash.items()},
             'matrix_vector_unit_at_64_gbps': {k: round(v, 4) for k, v in mvu.items()}}
    (HERE/'summary.json').write_text(json.dumps({
        'basis': 'Voyager db08440, one decoder layer scaled to the model, 1,024-token prefix, 2,048 cache slots, random weights; acceptance is Llama NF4, 16 prompts, oracle replay',
        'compiles_complete': len(runs), 'conflicts': price.costs()[3], 'largest_departure_pct': round(max(departures), 2) if departures else None,
        'reference_24_rows_over_plain': round(ratio(b), 4), **extra, **{k: len(v) for k, v in tables.items()}}, indent=2) + '\n')


if __name__ == '__main__':
    main()
