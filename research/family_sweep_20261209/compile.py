#!/usr/bin/env python3
"""The 53 compiles of card H31: other array sizes, precisions, models and hardware knobs.  One at a time, one thread.

    python research/family_sweep_20261209/compile.py --list              the jobs, and which are done
    python research/family_sweep_20261209/compile.py --only 'ctl_*'      run some (fnmatch, comma separated)
    python research/family_sweep_20261209/compile.py                     run whatever is missing

A job is one subprocess of a profiler in research/fig2_sphinx_calibrated_20261103, writing runs/<name>/.  A finished
job is skipped, so a rerun resumes.  Everything not named in a job is the November basis: Llama-3.1-8B-Instruct,
64x64 array, 2 MiB scratchpad, 128-lane matrix-vector unit, 1,024-token prefix, 2,048 cache slots.

When the array changes size, the matrix-vector unit, the vector unit and the weight port (bank width) are scaled with
its columns (2 lanes, 2 lanes and 2 bytes per column, as on 64x64).  The scratchpad stays at 2 MiB, and the
quantization block stays at 64 values.
"""
from __future__ import annotations

import argparse
import fnmatch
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
RUNS = HERE/'runs'
PYTHON = '/opt/anaconda3/bin/python'          # the interpreter of every November compile

MODELS = {                                     # hidden size, drafter MLP width, attention head size
    'qwen8b': ('Qwen/Qwen3-8B', 'qwen3-8b.json', 4096, 12288, 128),
    'qwen4b': ('Qwen/Qwen3-4B', 'qwen3-4b.json', 2560, 9728, 128),
}


def array(size):
    return [] if size == 64 else ['--array', f'{size},{size}', '--mvu-width', str(2*size), '--vector-width', str(2*size),
                                  '--bank-width', str(2*size)]


def target(name, precision, gbps, rows, *, size=64, model=None, extra=()):
    args = ['--kind', 'target', '--tokens', str(rows), '--precision', precision, '--bandwidth', f'{float(gbps)}',
            '--layers', '1', '--extra-compiler-flag=--residual_length=256', *array(size), *extra]
    if model:
        args += ['--model', MODELS[model][0], '--config-json', str(HERE/'model_configs'/MODELS[model][1])]
    return name, 'profile_target.py', args


def drafters(prefix, precision, gbps, *, size=64, model=None, dflash=True, eagle=True):
    base = ['--precision', precision, '--bandwidth', f'{float(gbps)}', *array(size)]
    if model:
        repo, _, hidden, wide, head = MODELS[model]
        base += ['--model', repo, '--hidden', str(hidden), '--intermediate', str(wide)]
    out = []
    if dflash:
        vocab = ['--draft-vocab', '151936'] if model else []
        out.append((f'{prefix}_dflash_b13', 'profile_dflash_drafter.py', ['--block', '13', '--carry', '5', *vocab, *base]))
    if eagle:
        head = ['--head-dim', str(MODELS[model][4])] if model else []
        out.append((f'{prefix}_eagle_frontier10', 'profile_eagle3_drafter.py', ['--mode', 'frontier', '--width', '10', *head, *base]))
        out.append((f'{prefix}_eagle_carry4', 'profile_eagle3_drafter.py', ['--mode', 'carry', '--width', '4', *head, *base]))
    return out


def jobs():
    out = [target('ctl_nf4_bw32_n24', 'nf4', 32, 24)]
    # The first of each new kind come first, so a problem shows in the first ten minutes.
    first = ['a_nf4_s32_bw16_n24', 'a_nf4_s128_bw64_n24', 'c_nvfp4lin_bw64_n24', 'd_qwen8b_nf4_bw32_n24', 'd_qwen4b_nf4_bw32_n24',
             'd_qwen4b_nf4_bw32_dflash_b13', 'd_qwen4b_nf4_bw32_eagle_frontier10', 'd_qwen4b_nf4_bw32_eagle_carry4']
    # A. Array size, NF4: balanced, then twice the balanced bandwidth.
    for size, gbps, rows in ((32, 16, (24, 1, 32, 64)), (128, 64, (24, 1, 64)), (32, 32, (24, 1)), (128, 128, (24, 1))):
        out += [target(f'a_nf4_s{size}_bw{gbps}_n{n}', 'nf4', gbps, n, size=size) for n in rows]
        if 2*gbps == size:
            out += drafters(f'a_nf4_s{size}_bw{gbps}', 'nf4', gbps, size=size)
    # C. Precision at the balanced bandwidth, and NVFP4 without the per-pass cache rescaling.
    for precision, size, gbps in (('int8', 32, 32), ('int8', 128, 128), ('bf16', 32, 64)):
        out += [target(f'c_{precision}_s{size}_bw{gbps}_n{n}', precision, gbps, n, size=size) for n in (24, 1)]
    out += [target(f'c_nvfp4lin_bw64_n{n}', 'nvfp4_linear', 64, n) for n in (24, 1)]
    # D. Two Qwen3 targets on the 64x64 array.
    for m in ('qwen8b', 'qwen4b'):
        out += [target(f'd_{m}_nf4_bw32_n{n}', 'nf4', 32, n, model=m) for n in (24, 1, 64)]
        out += drafters(f'd_{m}_nf4_bw32', 'nf4', 32, model=m)
        out += [target(f'd_{m}_nf4_bw64_n{n}', 'nf4', 64, n, model=m) for n in (24, 1)]
        out += drafters(f'd_{m}_nf4_bw64', 'nf4', 64, model=m, eagle=False)
        out += [target(f'd_{m}_bf16_bw32_n1', 'bf16', 32, 1, model=m)]
    # E. One knob at a time from the reference.
    for mib in (1, 4):
        out += [target(f'e_sram{mib}_nf4_bw32_n{n}', 'nf4', 32, n, extra=('--scratchpad', str(mib*2**20))) for n in (24, 1)]
    out += [target('e_mvu64_nf4_bw64_n1', 'nf4', 64, 1, extra=('--mvu-width', '64'))]
    out += [target(f'e_vec256_nf4_bw32_n{n}', 'nf4', 32, n, extra=('--vector-width', '256')) for n in (24, 64)]
    out.sort(key=lambda j: 0 if j[0].startswith('ctl') else 1 if j[0] in first else 2)
    return out


def complete(name):
    path = RUNS/name/'summary.json'
    return path.exists() and json.loads(path.read_text()).get('status') == 'complete'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--only', default='*')
    args = ap.parse_args()
    todo = [j for j in jobs() if any(fnmatch.fnmatch(j[0], p) for p in args.only.split(','))]
    if args.list:
        for name, script, a in todo:
            print('done' if complete(name) else '    ', name, script, ' '.join(a))
        print(len(todo), 'jobs')
        return
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', VECLIB_MAXIMUM_THREADS='1')
    for i, (name, script, a) in enumerate(todo, 1):
        if complete(name):
            continue
        out = RUNS/name
        out.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        with (out/'compile.log').open('w') as log:
            code = subprocess.call([PYTHON, '-B', str(FIG2/script), '--compiler-root', str(COMPILER), '--threads', '1', '--output', str(out), *a],
                                   cwd=FIG2, env=env, stdout=log, stderr=subprocess.STDOUT)
        seconds = time.monotonic() - started
        if code == 0 and complete(name):
            js = json.loads((out/'summary.json').read_text())
            print(f'{i}/{len(todo)} done {name}: {js.get("extrapolated_full_model_ms", js["latency_ms"]):.3f} ms ({seconds:.0f} s)', flush=True)
        else:
            tail = (out/'compile.log').read_text().splitlines()[-1:]
            print(f'{i}/{len(todo)} FAILED {name} exit {code}: {" ".join(tail)[:300]} ({seconds:.0f} s)', flush=True)


if __name__ == '__main__':
    main()
