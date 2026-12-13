#!/usr/bin/env python3
"""How much of a compiled decode step leaves DRAM idle, and where (between-kernel vs inside-kernel).

Reads saved Voyager timelines (operations.json) only; compiles nothing.  Standard library only.

For each kernel it sums the busy cycles of every unit from the walked event records plus the loop
periods the scheduler folded (`skips`: repeats x one period's template events).  The full model is
priced the way the compile summary does it: rest + 32 x (span of layer 0's kernels).

    python research/kernel_gaps_20261212/gaps.py                 # NF4 and BF16 targets, 32 and 64 GB/s
    python research/kernel_gaps_20261212/gaps.py RUN_DIR ...     # any compile folders
"""
from __future__ import annotations

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FIG2 = ROOT/'research'/'fig2_sphinx_calibrated_20261103'
# the compiles lab/price.py uses for NF4 at 32 GB/s (1, 16, 24, 32, 64 rows), then BF16 at 32 GB/s and NF4 at 64 GB/s
DEFAULT = [FIG2/'runs_bw32/target_nf4_n1_r256', FIG2/'runs_bw32/target_nf4_n16_r256', FIG2/'runs/target_nf4_n24_bw32',
           FIG2/'runs_bw32/target_nf4_n32_r256', FIG2/'runs_bw32/target_nf4_n64_r256'] + \
          [FIG2/f'runs_bw32/target_bf16_n{n}_r256' for n in (1, 16, 32, 64)] + \
          [FIG2/f'runs/target_nf4_n{n}_r256' for n in (1, 16, 32, 64)]


def kind(name: str) -> str:
    """Kernel class: a weight-streaming linear layer, attention over the cache, or everything else."""
    if name.endswith('_proj_fused') or name == 'model_lm_head':
        return 'weight_linear'
    if name.startswith(('softmax', 'matmul_mx_default', 'quantize_mx_default')):
        return 'attention'
    return 'other'
UNITS = ('dram', 'mma', 'vector')
LAYERS = 32


def kernel_stats(ops: dict) -> dict:
    """Per kernel: busy cycles per unit, DRAM transfer count, cycles before the first and after the last
    DRAM event (walked records only; folded periods sit strictly inside a kernel)."""
    recs = {r['eid']: r for r in ops['records']}
    st = defaultdict(lambda: {'busy': defaultdict(int), 'xfers': 0, 'first_dram': None, 'last_dram': None})

    def add(r, times=1):
        s = st[r['kernel']]
        for u in set(r['resource']) & set(UNITS):
            s['busy'][u] += times * (r['end'] - r['start'])
        if 'dram' in r['resource']:
            s['xfers'] += times
            if times == 1:
                s['first_dram'] = r['start'] if s['first_dram'] is None else min(s['first_dram'], r['start'])
                s['last_dram'] = r['end'] if s['last_dram'] is None else max(s['last_dram'], r['end'])

    for r in ops['records']:
        add(r)
    for sk in ops['skips']:
        for eid in sk['template']:
            add(recs[eid], sk['repeats'])
    return st


def analyse(run: Path) -> dict:
    ops = json.loads((run/'operations.json').read_text())
    summ = json.loads((run/'summary.json').read_text())
    st = kernel_stats(ops)
    ks = ops['kernels']
    layer = [k for k in ks if 'layers_0_' in k['kernel']]
    lo, hi = layer[0]['start'], layer[-1]['end']

    def part(kern):
        span = sum(k['span'] for k in kern)
        busy = {u: sum(st[k['kernel']]['busy'][u] for k in kern) for u in UNITS}
        xfers = sum(st[k['kernel']]['xfers'] for k in kern)
        head = tail = 0
        for k in kern:
            s = st[k['kernel']]
            if s['first_dram'] is None:           # kernel touches no DRAM at all
                head += k['span']
                continue
            head += s['first_dram'] - k['start']
            tail += k['end'] - s['last_dram']
        return dict(span=span, busy=busy, xfers=xfers, edge=head + tail)

    inside = lambda k: lo <= k['start'] and k['end'] <= hi
    lay = part([k for k in ks if inside(k)])
    rest = part([k for k in ks if not inside(k)])
    by_kind = defaultdict(int)                  # full-model DRAM-idle cycles by kernel class
    for k in ks:
        by_kind[kind(k['kernel'])] += (LAYERS if inside(k) else 1) * (k['span'] - st[k['kernel']]['busy']['dram'])
    full = lambda f: f(rest) + LAYERS*f(lay)
    total = full(lambda p: p['span'])
    busy = {u: full(lambda p, u=u: p['busy'][u]) for u in UNITS}
    xfers = full(lambda p: p['xfers'])
    edge = full(lambda p: p['edge'])
    hw = summ['hardware']
    # check: probe totals reproduce the summary's own counters
    probe_dram = sum(s['busy']['dram'] for s in st.values())
    assert sum(k['span'] for k in ks) == summ['total_cycles'], run
    assert abs(probe_dram - summ['busy_dram']) <= 1, (run, probe_dram, summ['busy_dram'])
    assert abs(total/1e6 - summ['extrapolated_full_model_ms']) < 1e-3, (run, total, summ['extrapolated_full_model_ms'])
    return {
        'run': run.relative_to(ROOT).as_posix(), 'precision': summ['precision'], 'rows': summ['tokens'],
        'gbps': hw['dram_bandwidth'], 'commit': summ['compiler_commit'][:7],
        'step_ms': total/1e6,
        'dram_busy_ms': busy['dram']/1e6, 'mma_busy_ms': busy['mma']/1e6, 'vector_busy_ms': busy['vector']/1e6,
        'dram_idle_ms': (total - busy['dram'])/1e6,
        'dram_idle_pct': 100*(total - busy['dram'])/total,
        'idle_at_kernel_edges_ms': edge/1e6,
        'idle_in_attention_ms': by_kind['attention']/1e6,
        'idle_in_weight_linears_ms': by_kind['weight_linear']/1e6,
        'idle_in_other_ms': by_kind['other']/1e6,
        'dram_transfers': xfers,
        'latency_in_dram_busy_ms': xfers*hw['dram_access_latency']*hw['frequency']/1e6,
    }


def main(argv):
    runs = [Path(a).resolve() for a in argv] or [r for r in DEFAULT if (r/'operations.json').exists()]
    rows = [analyse(run) for run in runs]
    out = Path(__file__).with_name('gaps.csv')
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.3f}' if isinstance(v, float) else v) for k, v in r.items()})
    cols = ['precision', 'gbps', 'rows', 'step_ms', 'dram_busy_ms', 'dram_idle_pct', 'idle_at_kernel_edges_ms',
            'idle_in_attention_ms', 'idle_in_weight_linears_ms', 'mma_busy_ms', 'vector_busy_ms',
            'latency_in_dram_busy_ms']
    print(' '.join(c[:12].rjust(12) for c in cols))
    for r in rows:
        print(' '.join((f'{r[c]:.2f}' if isinstance(r[c], float) else str(r[c])).rjust(12) for c in cols))
    print(f'wrote {out.relative_to(ROOT)}')


if __name__ == '__main__':
    main(sys.argv[1:])
