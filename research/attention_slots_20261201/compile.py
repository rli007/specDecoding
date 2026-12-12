#!/usr/bin/env python3
"""Compile the target and the drafter with the cache sized to the filled length (card H16).

One compile at a time, single thread, about a minute each.  Every compile repeats the command of a saved
run in research/fig2_sphinx_calibrated_20261103 (NF4, 32 GB/s, 64x64 array, 1,024-token prefix, one layer)
and changes only `--cache-slots`.  Controls at the usual 2,048 slots are compiled here too, so the
comparison does not lean on files made on another day.

    python research/attention_slots_20261201/compile.py            runs whatever is missing
    python research/attention_slots_20261201/compile.py --summary  only rebuilds slots.csv from the runs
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
KEY_AXIS = ('softmax_fused', 'matmul_mx_default_fused', 'matmul_mx_default_1_fused', 'quantize_mx_default_9')
# (kind, rows, cache slots, residual length).  The compiler sizes the cache in whole windows on top of the 1,024-token
# prefix: 1,280 slots with the usual residual window of 256, 1,152 with a window of 64 (1,088 is refused).
PLAN = [('target', 24, 2048, 256), ('target', 24, 1280, 256), ('target', 24, 1152, 64), ('target', 24, 2048, 64),
        ('target', 1, 2048, 256), ('target', 1, 1280, 256), ('target', 1, 1152, 64),
        ('target', 64, 2048, 256), ('target', 64, 1280, 256), ('target', 64, 1152, 64),
        ('target', 8, 1280, 256), ('target', 32, 1280, 256), ('target', 8, 1152, 64), ('target', 32, 1152, 64),
        ('draft', 13, 2048, 0), ('draft', 13, 1280, 0), ('draft', 13, 1088, 0)]


def folder(kind, rows, slots, residual):
    name = f'{kind}_nf4_n{rows}_s{slots}' + (f'_r{residual}' if residual not in (0, 256) else '')
    return HERE/'runs'/name


def command(kind, rows, slots, residual):
    out = folder(kind, rows, slots, residual)
    if kind == 'target':
        return [sys.executable, str(FIG2/'profile_target.py'), '--compiler-root', str(COMPILER), '--threads', '1', '--output', str(out),
                '--kind', 'target', '--tokens', str(rows), '--precision', 'nf4', '--bandwidth', '32.0', '--layers', '1',
                f'--extra-compiler-flag=--residual_length={residual}', '--cache-slots', str(slots)]
    return [sys.executable, str(FIG2/'profile_dflash_drafter.py'), '--compiler-root', str(COMPILER), '--threads', '1', '--output', str(out),
            '--block', str(rows), '--carry', '5', '--precision', 'nf4', '--bandwidth', '32.0', '--cache-slots', str(slots)]


def summary():
    rows = []
    for kind, n, slots, residual in PLAN:
        path = folder(kind, n, slots, residual)/'summary.json'
        if not path.exists():
            continue
        js = json.loads(path.read_text())
        ops = json.loads((folder(kind, n, slots, residual)/'operations.json').read_text())
        if js.get('status') != 'complete':
            continue
        spans = {}
        for k in ops['kernels']:
            name = k['kernel']
            if name.startswith('quantize_mx_default') and k['read_bytes'] >= 2_000_000:
                name = 'value_requantize'                       # the per-pass re-quantization of a layer's cached values
            elif name.startswith('matmul_mx_default'):
                name = 'attention_matmuls'
            elif name.startswith('softmax'):
                name = 'softmax'
            else:
                continue
            spans[name] = spans.get(name, 0) + k['span']
        full = js['extrapolated_full_model_ms'] if kind == 'target' else js['latency_ms']
        rows.append({'kind': kind, 'rows': n, 'cache_slots': slots, 'residual_length': residual or '', 'pass_ms': round(full, 4),
                     'one_layer_ms': round(js['decoder_layer_ms'], 6) if kind == 'target' else '',
                     'softmax_cycles': spans.get('softmax', 0), 'attention_matmul_cycles': spans.get('attention_matmuls', 0),
                     'value_requantize_cycles': spans.get('value_requantize', 0), 'total_cycles': ops['total_cycles'],
                     'compiler_commit': js['compiler_commit'][:7], 'dram_gbps': js['hardware']['dram_bandwidth']})
    if rows:
        with (HERE/'slots.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    args = ap.parse_args()
    if not args.summary:
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
        for kind, n, slots, residual in PLAN:
            out = folder(kind, n, slots, residual)
            if (out/'summary.json').exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            print('compiling', kind, n, 'rows,', slots, 'slots, residual window', residual, flush=True)
            done = subprocess.run(command(kind, n, slots, residual), cwd=ROOT, env=env, capture_output=True, text=True)
            (out/'compile.log').write_text(done.stdout[-20000:] + '\n--- stderr ---\n' + done.stderr[-20000:])
            if done.returncode:
                print('  FAILED, see', out/'compile.log', flush=True)
    summary()


if __name__ == '__main__':
    main()
