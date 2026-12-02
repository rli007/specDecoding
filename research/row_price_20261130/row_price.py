#!/usr/bin/env python3
"""What one extra verified row costs, per kernel, from saved Voyager compile reports.

No compile and no model: this only reads the operations.json and summary.json files that the
November compile campaign left in research/fig2_sphinx_calibrated_20261103/.  Standard library only.

For each basis it fits a straight line, cycles = a + b x rows, to every kernel group across all compiled
tree sizes from 8 to 64 rows (the sizes that share one dispatch pattern), and reports the slope b:
the cycles one more row adds, per decoder layer.  1 cycle = 1 ns at 1 GHz.

    python research/row_price_20261130/row_price.py        writes row_price.csv and levers.csv next to this file

levers.csv answers "how much speedup is the row price worth?" by re-pricing the baseline decoder
(DFlash + DDTree, block 13) through lab/price.py with the softmax slope, or every per-row cost, taken out.

operations.json is machine-local (ignored by git, rebuilt only by recompiling), so row_price.csv is the
durable record.  If the reports are missing the script says so and leaves the CSV untouched.
"""
from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG2 = HERE.parent/'fig2_sphinx_calibrated_20261103'
sys.path.insert(0, str(HERE.parents[1]/'lab'))
import price  # noqa: E402  (the shared pricing module)

SPHINX_NUMBERS = HERE.parent/'sphinx_vllm_methods_20261113'/'sphinx_numbers.csv'
ROWS = range(8, 65)                              # fit window: 8 to 64 rows
LAYERS = 32
GROUPS = [                                       # first match wins
    ('attention softmax', r'^softmax'),
    ('attention matmuls (scores, values)', r'^matmul'),
    ('layer norms (two)', r'layernorm'),
    ('q, k, v, o projections', r'self_attn_[qkvo]_proj'),
    ('MLP projections (gate, up, down)', r'mlp_(gate|up|down)_proj'),
    ('key and value quantize', r'^quantize_mx'),
]
BASES = [('NF4, 32 GB/s', 'nf4', 32.0), ('NF4, 64 GB/s', 'nf4', 64.0), ('BF16, 64 GB/s', 'bf16', 64.0)]


def reports(precision, gbps):
    """{rows: (operations, summary)} for 64x64, standard-feed target compiles on this basis."""
    found = {}
    for folder in ('runs', 'runs_bw32'):
        for run in sorted((FIG2/folder).glob(f'target_{precision}_n*')):
            ops, summary = run/'operations.json', run/'summary.json'
            if not (ops.exists() and summary.exists()):
                continue
            s = json.loads(summary.read_text())
            hw = s['hardware']
            if (s.get('status') != 'complete' or hw['pe_array_size'] != [64, 64] or hw['bank_width'] != 128
                    or float(hw['dram_bandwidth']) != gbps or s.get('probe_layers') != 1 or s['tokens'] not in ROWS):
                continue
            found.setdefault(s['tokens'], (json.loads(ops.read_text()), s))
    return found


def by_group(operations):
    """({group: cycles}, layer cycles, dispatch) for the one compiled decoder layer."""
    kernels = operations['kernels']
    names = [k['kernel'] for k in kernels]
    first = next(i for i, n in enumerate(names) if 'input_layernorm' in n)
    last = next(i for i, n in enumerate(names) if 'mlp_down_proj' in n)
    totals = {}
    for k in kernels[first:last + 1]:
        group = next((g for g, pattern in GROUPS if re.search(pattern, k['kernel'])), 'rotary, cache update and other small kernels')
        totals[group] = totals.get(group, 0) + k['span']
    softmax = next(k for k in kernels if k['kernel'].startswith('softmax'))
    return totals, kernels[last]['end'] - kernels[first]['start'], operations['gemm_dispatch_counts'], softmax


def slope(points):
    """(slope, r squared) of a least-squares line through [(x, y)]."""
    n = len(points)
    mx, my = sum(x for x, _ in points)/n, sum(y for _, y in points)/n
    sxx = sum((x - mx)**2 for x, _ in points)
    sxy = sum((x - mx)*(y - my) for x, y in points)
    syy = sum((y - my)**2 for _, y in points)
    b = sxy/sxx
    return b, (sxy*sxy/(sxx*syy) if syy else 1.0)


def main():
    out, missing = [], []
    for label, precision, gbps in BASES:
        runs = reports(precision, gbps)
        if len(runs) < 3:
            missing.append(label)
            continue
        sizes = sorted(runs)
        parsed = {n: by_group(runs[n][0]) for n in sizes}
        dispatch = {json.dumps(parsed[n][2], sort_keys=True) for n in sizes}
        layer_slope, layer_r2 = slope([(n, parsed[n][1]) for n in sizes])
        model_slope, model_r2 = slope([(n, runs[n][1]['extrapolated_full_model_ms']) for n in sizes])
        plain = json.loads((FIG2/('runs' if gbps == 64.0 else 'runs_bw32')/f'target_{precision}_n1{"" if gbps == 64.0 else "_r256"}'/'summary.json').read_text())['extrapolated_full_model_ms']
        common = {'basis': label, 'rows_fitted': ' '.join(map(str, sizes)), 'one_dispatch_pattern': len(dispatch) == 1}
        groups = sorted({g for n in sizes for g in parsed[n][0]})
        for group in groups:
            b, r2 = slope([(n, parsed[n][0].get(group, 0)) for n in sizes])
            out.append({**common, 'quantity': group, 'unit': 'cycles per extra row, per layer', 'value': round(b, 1),
                        'share_of_layer_pct': round(100*b/layer_slope, 1), 'r_squared': round(r2, 4)})
        out.append({**common, 'quantity': 'whole decoder layer', 'unit': 'cycles per extra row, per layer', 'value': round(layer_slope, 1),
                    'share_of_layer_pct': 100.0, 'r_squared': round(layer_r2, 4)})
        out.append({**common, 'quantity': 'full model', 'unit': 'ms per extra row', 'value': round(model_slope, 4),
                    'share_of_layer_pct': '', 'r_squared': round(model_r2, 4)})
        out.append({**common, 'quantity': 'full model, share of one plain step', 'unit': 'percent per extra row',
                    'value': round(100*model_slope/plain, 3), 'share_of_layer_pct': '', 'r_squared': ''})
        for field in ('read_bytes', 'write_bytes'):
            b, r2 = slope([(n, parsed[n][3][field]) for n in sizes])
            out.append({**common, 'quantity': f'attention softmax {field.replace("_", " ")}', 'unit': 'bytes per extra row, per layer',
                        'value': round(b, 1), 'share_of_layer_pct': '', 'r_squared': round(r2, 4)})
        out.append({**common, 'quantity': 'attention softmax bound label at the largest size', 'unit': 'compiler label',
                    'value': parsed[sizes[-1]][3]['bound'], 'share_of_layer_pct': '', 'r_squared': ''})
    if missing:
        print('no compile reports on this machine for: ' + ', '.join(missing) + ' (operations.json is not in git)')
    if not out:
        return 1
    with (HERE/'row_price.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    levers(out)
    for row in out:
        print(f"{row['basis']:14s} {row['quantity']:52s} {str(row['value']):>10s} {row['unit']:34s} share {str(row['share_of_layer_pct']):>5s}  r2 {row['r_squared']}")
    return 0


def levers(table):
    """Re-price the baseline decoder on the reference system with part of the row price removed."""
    basis = price.REFERENCE
    slopes = {r['quantity']: r['value'] for r in table if r['basis'] == 'NF4, 32 GB/s'}
    softmax_ms = LAYERS * slopes['attention softmax'] / 1e6          # full model, per extra row
    all_ms = slopes['full model']
    draft = price.dflash_draft_ms(basis, 13)[0]
    with SPHINX_NUMBERS.open(newline='') as f:
        tokens = {int(r['verify_rows']): float(r['tokens_per_step']) for r in csv.DictReader(f)
                  if r['basis'] == 'NF4, 32 GB/s' and r['method'] == 'DFlash + DDTree'}
    out = []
    for rows in (24, 64):
        for case, saved in (('as priced today', 0.0), ('softmax per-row cost removed', softmax_ms*(rows - 1)),
                            ('every per-row cost removed', all_ms*(rows - 1))):
            p = price.round_price(basis, tokens[rows], rows, draft, extra_ms=-saved)
            out.append({'basis': basis.label, 'decoder': 'DFlash + DDTree, block 13', 'rows': rows, 'tokens_per_round': tokens[rows],
                        'acceptance': '16 MT-Bench first turns, NF4 target, oracle replay', 'case': case,
                        'round_ms': round(p['round_ms'], 3), 'speedup': round(p['speedup'], 4), 'tokens_per_s': round(p['tokens_per_s'], 3)})
    with (HERE/'levers.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    for r in out:
        print(f"lever  {r['rows']:>2} rows  {r['case']:32s} {r['speedup']:.3f}x  {r['tokens_per_s']:.2f} tok/s")


if __name__ == '__main__':
    sys.exit(main())
