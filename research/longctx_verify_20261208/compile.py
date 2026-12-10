#!/usr/bin/env python3
"""Compile the NF4 target at long prefixes (card H25, rung 2).  One compile at a time, single thread.

Each compile repeats the command of research/attention_slots_20261201/compile.py (NF4, 32 GB/s, 64x64 array, one
decoder layer, chain tree layout) and changes only the prefix (`--context`) and the cache, sized as the compiler
does: the prefix plus one residual window of 256 slots.

    python research/longctx_verify_20261208/compile.py              runs whatever is missing (or --only CONTEXT ROWS)
    python research/longctx_verify_20261208/compile.py --summary    only rebuilds compiled.csv from the runs
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG2 = ROOT/'research/fig2_sphinx_calibrated_20261103'
COMPILER = ROOT/'scratch/voyager-compiler-main'
WINDOW = 256
PLAN = [(c, n) for c in (4096, 8192, 16384) for n in (24, 1, 64)]


def folder(context, rows):
    return HERE/'runs'/f'target_nf4_n{rows}_c{context}'


def command(context, rows):
    return [sys.executable, str(FIG2/'profile_target.py'), '--compiler-root', str(COMPILER), '--threads', '1',
            '--output', str(folder(context, rows)), '--kind', 'target', '--tokens', str(rows), '--precision', 'nf4',
            '--bandwidth', '32.0', '--layers', '1', f'--extra-compiler-flag=--residual_length={WINDOW}',
            '--context', str(context), '--cache-slots', str(context + WINDOW)]


def summary():
    rows = []
    for c, n in PLAN:
        path = folder(c, n)/'summary.json'
        if not path.exists():
            continue
        js = json.loads(path.read_text())
        if js.get('status') != 'complete':
            continue
        ops = json.loads((folder(c, n)/'operations.json').read_text())
        spans = {}
        for k in ops['kernels']:
            name = k['kernel']
            if name.startswith('quantize_mx_default') and k['read_bytes'] >= 2_000_000:
                name = 'value_requantize'
            elif name.startswith('matmul_mx_default'):
                name = 'attention_matmuls'
            elif name.startswith('softmax'):
                name = 'softmax'
            else:
                continue
            spans[name] = spans.get(name, 0) + k['span']
        rows.append({'kind': 'target', 'rows': n, 'context': c, 'cache_slots': c + WINDOW,
                     'pass_ms': round(js['extrapolated_full_model_ms'], 4), 'one_layer_ms': round(js['decoder_layer_ms'], 6),
                     'softmax_cycles': spans.get('softmax', 0), 'attention_matmul_cycles': spans.get('attention_matmuls', 0),
                     'value_requantize_cycles': spans.get('value_requantize', 0), 'total_cycles': ops['total_cycles'],
                     'compiler_commit': js['compiler_commit'][:7], 'dram_gbps': js['hardware']['dram_bandwidth'],
                     'compile_seconds': js.get('compile_seconds', '')})
    if rows:
        with (HERE/'compiled.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--only', nargs=2, type=int, metavar=('CONTEXT', 'ROWS'))
    args = ap.parse_args()
    if not args.summary:
        env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
        for c, n in ([tuple(args.only)] if args.only else PLAN):
            out = folder(c, n)
            if (out/'summary.json').exists():
                continue
            out.mkdir(parents=True, exist_ok=True)
            print('compiling', n, 'rows at a', c, 'token prefix,', c + WINDOW, 'slots', flush=True)
            t = time.monotonic()
            done = subprocess.run(command(c, n), cwd=ROOT, env=env, capture_output=True, text=True)
            (out/'compile.log').write_text(done.stdout[-20000:] + '\n--- stderr ---\n' + done.stderr[-20000:])
            print('  ', 'FAILED, see ' + str(out/'compile.log') if done.returncode else 'done', f'{time.monotonic() - t:.0f} s', flush=True)
    summary()


if __name__ == '__main__':
    main()
