#!/usr/bin/env python3
"""Card H39: compile the 1B helper where the picker uses it, so its time comes from a compile and not from `helper_ms`.
NOT RUN YET.  Each compile needs the owner's yes.

One compile at a time, single thread, about a minute each (the saved one-row 1B compile took 34 seconds).  No model weights
are loaded: the profiler builds one randomly initialised layer from the model's config, as every compile in
research/fig2_sphinx_calibrated_20261103 does.  NF4 weights with INT6 inputs, 32 GB/s, 64x64 array, Voyager db08440.

    python research/tree_picker_20261209/compile_1b.py            runs whatever is missing, in the order below
    python research/tree_picker_20261209/compile_1b.py --summary  only rebuilds helper_compiled.json from the runs

The plan, as (rows, prefix tokens, cache slots):
    (1, 1024, 2048)    control: must reproduce the saved 29.388 ms of fig2's runs_bw32/draft1b_nf4_n1
    (64, 1024, 2048)   the 64-row pass at the cache size every other price in the repo uses
    (64, 128, 256)     the same with a 128-token look-back: a 128-token prefix and one 128-slot window that holds the rows
    (1, 128, 256)      its one-row point

The compiler sizes a cache as the prefix plus whole windows of 128 slots, so 256 is the smallest cache that holds a
128-token look-back and 64 rows.  No saved compile uses a prefix other than 1,024, so the last two may be refused.
Not covered by any of these: the log-softmax over the vocabulary on 64 rows, the search for the 1B's top 4 tokens, and the
rows the 1B needs to catch up on accepted tokens it never read.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG2 = ROOT/'research/fig2_sphinx_calibrated_20261103'
COMPILER = ROOT/'scratch/voyager-compiler-main'
PLAN = [(1, 1024, 2048), (64, 1024, 2048), (64, 128, 256), (1, 128, 256)]
KEEP = ('status', 'kind', 'model', 'tokens', 'precision', 'qconfig', 'context', 'cache_slots', 'residual_length', 'probe_layers', 'extrapolated_layers',
        'latency_ms', 'decoder_layer_ms', 'rest_ms', 'extrapolated_full_model_ms', 'compiler_commit')


def folder(rows, prefix, slots):
    return HERE/'compiles'/f'draft1b_nf4_n{rows}_p{prefix}_s{slots}'


def command(rows, prefix, slots):
    return [sys.executable, str(FIG2/'profile_target.py'), '--compiler-root', str(COMPILER), '--threads', '1', '--output', str(folder(rows, prefix, slots)),
            '--kind', 'draft', '--tokens', str(rows), '--precision', 'nf4', '--bandwidth', '32.0', '--layers', '1',
            '--context', str(prefix), '--cache-slots', str(slots)]


def summary():
    out = {'basis': 'Llama-3.2-1B, NF4 weights with INT6 inputs, 32 GB/s, 64x64 array; one layer compiled and extrapolated to 16 by the profiler', 'runs': {}}
    for rows, prefix, slots in PLAN:
        path, name = folder(rows, prefix, slots)/'summary.json', f'rows {rows}, prefix {prefix}, cache {slots}'
        if path.exists():
            js = json.loads(path.read_text())
            out['runs'][name] = {k: js.get(k) for k in KEEP}
        elif (folder(rows, prefix, slots)/'compile.log').exists():
            out['runs'][name] = {'status': 'failed', 'log': str((folder(rows, prefix, slots)/'compile.log').relative_to(ROOT))}
    (HERE/'helper_compiled.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: (v.get('extrapolated_full_model_ms') or v['status']) for k, v in out['runs'].items()}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    if not a.summary:
        for rows, prefix, slots in PLAN:
            out = folder(rows, prefix, slots)
            if (out/'summary.json').exists() and json.loads((out/'summary.json').read_text()).get('status') == 'complete':
                continue
            out.mkdir(parents=True, exist_ok=True)
            print(f'compiling the 1B: {rows} rows, prefix {prefix}, {slots} slots', flush=True)
            with (out/'compile.log').open('w') as log:
                code = subprocess.run(command(rows, prefix, slots), stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS='1')).returncode
            if code:
                print(f'  FAILED, see {out}/compile.log', flush=True)
    summary()


if __name__ == '__main__':
    main()
