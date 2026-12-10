#!/usr/bin/env python3
"""Compile the target with 6-bit inputs on every linear layer (card H18).

One compile at a time, single thread, about a minute each.  Every compile repeats the command of the saved
reference runs (NF4 weights, 32 GB/s, 64x64 array, 1,024-token prefix, 2,048 cache slots, one layer scaled
to 32) and changes only the quantization config:

    reference   mxlut4_int6_e5m3_attn_head_int6   linear inputs through the 16-level table; attention and head inputs 6-bit
    this card   mxlut4_int6_e5m3_a_int6           every activation 6-bit (the config the drafter already uses)

The reference prices come from lab/price.py; today's control compiles in research/attention_slots_20261201
reproduce them exactly.

    python research/target_input_bits_20261201/compile.py            runs whatever is missing
    python research/target_input_bits_20261201/compile.py --summary  only rebuilds cost.csv and cost.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG2 = ROOT/'research/fig2_sphinx_calibrated_20261103'
COMPILER = ROOT/'scratch/voyager-compiler-main'
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402

QCONFIG = 'mxlut4_int6_e5m3_a_int6'
ROWS = (1, 24, 32, 64)


def folder(rows):
    return HERE/'runs'/f'target_a_int6_n{rows}'


def command(rows):
    return [sys.executable, str(FIG2/'profile_target.py'), '--compiler-root', str(COMPILER), '--threads', '1', '--output', str(folder(rows)),
            '--kind', 'target', '--tokens', str(rows), '--precision', 'nf4', '--qconfig', QCONFIG, '--bandwidth', '32.0', '--layers', '1',
            '--extra-compiler-flag=--residual_length=256', '--cache-slots', '2048']


def summary():
    table = []
    for rows in ROWS:
        path = folder(rows)/'summary.json'
        if not path.exists():
            continue
        js = json.loads(path.read_text())
        if js.get('status') != 'complete':
            continue
        assert js['qconfig'] == QCONFIG and js['hardware']['dram_bandwidth'] == 32.0 and js['cache_slots'] == 2048
        reference = price.plain_ms(price.REFERENCE) if rows == 1 else price.verify_ms(price.REFERENCE, rows)[0]
        table.append({'rows': rows, 'pass_ms_6bit_inputs': round(js['extrapolated_full_model_ms'], 4), 'pass_ms_reference': round(reference, 4),
                      'added_ms': round(js['extrapolated_full_model_ms'] - reference, 4),
                      'added_pct': round(100*(js['extrapolated_full_model_ms']/reference - 1), 3),
                      'one_layer_ms': round(js['decoder_layer_ms'], 6), 'rest_ms': round(js['rest_ms'], 6),
                      'activation_bytes_one_layer_compile': js['dram_activation_bytes'], 'weight_bytes_one_layer_compile': js['dram_weight_bytes'],
                      'qconfig': js['qconfig'], 'compiler_commit': js['compiler_commit'][:7], 'dram_gbps': js['hardware']['dram_bandwidth']})
    if table:
        with (HERE/'cost.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        by_rows = {str(r['rows']): r for r in table}
        out = {'basis': 'Llama-3.1-8B-Instruct shapes, NF4 weights, 32 GB/s, 64x64 array, Voyager db08440, 1,024-token prefix, 2,048 cache slots',
               'qconfig_reference': 'mxlut4_int6_e5m3_attn_head_int6', 'qconfig_6bit_inputs': QCONFIG, 'by_rows': by_rows}
        if '24' in by_rows and '64' in by_rows:
            out['ms_per_extra_row_24_to_64'] = {'6bit_inputs': round((by_rows['64']['pass_ms_6bit_inputs'] - by_rows['24']['pass_ms_6bit_inputs'])/40, 4),
                                                'reference': round((by_rows['64']['pass_ms_reference'] - by_rows['24']['pass_ms_reference'])/40, 4)}
        (HERE/'cost.json').write_text(json.dumps(out, indent=2) + '\n')
    for r in table:
        print(r)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()
    if not args.summary:
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
        for rows in ROWS:
            out = folder(rows)
            if (out/'summary.json').exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            print('compiling the 6-bit-input target at', rows, 'rows', flush=True)
            done = subprocess.run(command(rows), cwd=ROOT, env=env, capture_output=True, text=True)
            (out/'compile.log').write_text(done.stdout[-20000:] + '\n--- stderr ---\n' + done.stderr[-20000:])
            if done.returncode:
                print('  FAILED, see', out/'compile.log', flush=True)
    summary()


if __name__ == '__main__':
    main()
