"""DFlash drafter cost sweep (Voyager db08440, 64x64, 1024-token prefix) at 64 and 32 GB/s,
and DFlash speedup on both bandwidth bases.

Inputs (all saved artifacts):
  ../fig2_sphinx_calibrated_20261103/runs/dflash_block_<p>_b<block>_c<carry>/      64 GB/s
  ../fig2_sphinx_calibrated_20261103/runs_bw32/dflash_block_<p>_b<block>_c<carry>/ 32 GB/s
  target / EAGLE-3 drafter costs from the same two folders
  ../dflash_tree_replay_20261112/replay.json   DFlash acceptance (16 held-out, <=160 tokens)
  ../method_comparison_20261112/numbers.csv    EAGLE-3 N64 D7 K10 acceptance (same 16 q)

Run after the `dflash` campaign stage:  python research/dflash_cost_sweep_20261112/summarize.py
"""
from __future__ import annotations

import csv
import json
import re
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG2 = HERE.parent/'fig2_sphinx_calibrated_20261103'
BASES = {64.0: FIG2/'runs', 32.0: FIG2/'runs_bw32'}
REPLAY = HERE.parent/'dflash_tree_replay_20261112/replay.json'
NUMBERS = HERE.parent/'method_comparison_20261112/numbers.csv'
NAME = re.compile(r'^dflash_block_(\w+?)_b(\d+)_c(\d+)$')
TARGET = re.compile(r'^target_(\w+?)_n(\d+)(_r256)?(_bw\d+)?$')   # 64x64 only: iso-area names end in _c<cols>

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
DFLASH, EAGLE, AQUA = '#2a78d6', '#eb6834', '#1baf7a'
PREC_COLOR = {'bf16': INK2, 'nf4': DFLASH, 'int8': AQUA}
PREC_LABEL = {'bf16': 'BF16', 'nf4': 'NF4/INT6 (Sphinx)', 'int8': 'INT8'}

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.axisbelow': True, 'font.size': 10, 'axes.titlesize': 10.5,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'legend.frameon': False, 'lines.linewidth': 2,
})


def load():
    drafter, target, eagle = {}, {}, {}
    # Key every run by its own DRAM bandwidth: runs/ also holds the older 32 GB/s target
    # compiles (*_bw32, N = 1, 2, 8, 24, 60), identical in commit and hardware to runs_bw32/.
    for runs in BASES.values():
        for d in sorted(runs.iterdir()):
            s = d/'summary.json'
            if not s.exists():
                continue
            js = json.loads(s.read_text())
            bw = float(js.get('hardware', {}).get('dram_bandwidth', 0))
            if js.get('status') != 'complete' or bw not in BASES:
                continue
            if js['hardware']['pe_array_size'] != [64, 64]:
                continue
            ms = js.get('extrapolated_full_model_ms', js.get('latency_ms'))
            m = NAME.match(d.name)
            if m and js['kind'] == 'dflash_block':
                p, b, c = m.group(1), int(m.group(2)), int(m.group(3))
                drafter[(bw, p, b, c)] = {
                    'ms': js['latency_ms'], 'head_ms': js['lm_head_span_ms'],
                    'compute_busy': js['busy_compute']/js['total_cycles'],
                    'dram_busy': js['busy_dram']/js['total_cycles'],
                    'weight_mb': js['dram_weight_bytes']/1e6, 'act_mb': js['dram_activation_bytes']/1e6,
                    'dispatch': js.get('gemm_dispatch_counts')}
                continue
            m = TARGET.match(d.name)
            if m and js['kind'] == 'target':
                target.setdefault((bw, m.group(1)), {})[int(m.group(2))] = ms
            elif js['kind'] in ('eagle3_frontier', 'eagle3_carry'):
                eagle[(bw, js['precision'], js['kind'], js['tokens'])] = ms
    return drafter, target, eagle


def target_ms(target, bw, p, n):
    """Exact if compiled; else linear between compiled N >= 2; else the next compiled N above (upper bound)."""
    t = target.get((bw, p), {})
    if n in t:
        return t[n], ''
    lo = [k for k in t if 2 <= k < n]
    hi = [k for k in t if k > n]
    if lo and hi:
        a, b = max(lo), min(hi)
        return t[a] + (t[b] - t[a])*(n - a)/(b - a), f'interp {a}-{b}'
    if hi:
        return t[min(hi)], f'priced at N={min(hi)} (upper bound)'
    return None, 'missing'


def acceptance():
    r = json.loads(REPLAY.read_text())
    rows = {x['rows']: x['tokens_per_round'] for x in r['runs'] if x['split'] == 'heldout' and x['tree'] == 'ddtree'}
    chain = next(x['tokens_per_round'] for x in r['runs'] if x['split'] == 'heldout' and x['tree'] == 'chain')
    eagle = {}
    with open(NUMBERS) as f:
        for row in csv.DictReader(f):
            if row['method'].startswith('EAGLE-3') and row['precision'] == 'bf16':
                eagle[row['method'].split(', ')[1]] = float(row['tokens_per_round'])
    return rows, chain, eagle


def price(drafter, target, eagle_costs):
    rows, chain, eagle_acc = acceptance()
    out = []
    for bw in BASES:
        for p in ('bf16', 'nf4', 'int8'):
            d = drafter.get((bw, p, 13, 5))
            plain = target.get((bw, p), {}).get(1)
            if not d or not plain:
                continue
            configs = [('DFlash chain', 13, chain)] + [('DFlash + DDTree', n, rows[n]) for n in sorted(rows)]
            for name, n, tpr in configs:
                t, note = target_ms(target, bw, p, n)
                if t is None or 'upper' in note and name != 'DFlash chain':
                    continue
                rnd = t + d['ms']
                out.append({'bandwidth': bw, 'precision': p, 'method': name, 'rows': n, 'tokens_per_round': round(tpr, 4),
                            'verify_ms': round(t, 3), 'draft_ms': round(d['ms'], 3), 'round_ms': round(rnd, 3),
                            'tok_s': round(tpr/rnd*1000, 3), 'plain_ms': round(plain, 3),
                            'speedup': round(tpr*plain/rnd, 4), 'note': note})
            fr, ca = eagle_costs.get((bw, p, 'eagle3_frontier', 10)), eagle_costs.get((bw, p, 'eagle3_carry', 4))
            t, note = target_ms(target, bw, p, 64)
            if fr and ca and t:
                for rule, tpr in eagle_acc.items():
                    rnd = t + 7*fr + ca
                    out.append({'bandwidth': bw, 'precision': p, 'method': f'EAGLE-3 {rule} (64 rows, D7, K10)',
                                'rows': 64, 'tokens_per_round': round(tpr, 4), 'verify_ms': round(t, 3),
                                'draft_ms': round(7*fr + ca, 3), 'round_ms': round(rnd, 3),
                                'tok_s': round(tpr/rnd*1000, 3), 'plain_ms': round(plain, 3),
                                'speedup': round(tpr*plain/rnd, 4), 'note': note})
    return out


def fig_drafter(drafter):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    for ax, bw in zip(axes, (64.0, 32.0)):
        for p in ('bf16', 'nf4'):
            pts = sorted((b, v) for (w, q, b, c), v in drafter.items() if w == bw and q == p and c == 5)
            if not pts:
                continue
            xs = [b for b, _ in pts]
            ax.plot(xs, [v['ms'] for _, v in pts], marker='o', color=PREC_COLOR[p], label=f'{PREC_LABEL[p]}, whole pass')
            ax.plot(xs, [v['head_ms'] for _, v in pts], marker='o', ms=4, ls=(0, (3, 2)), lw=1.4, color=PREC_COLOR[p],
                    label=f'{PREC_LABEL[p]}, of which lm_head + log-softmax')
            b, v = pts[-1]
            ax.annotate(f"{v['ms']:.1f} ms", (b, v['ms']), xytext=(6, 0), textcoords='offset points', va='center',
                        color=INK, fontsize=8.5)
        i8 = drafter.get((bw, 'int8', 13, 5))
        if i8:
            ax.plot([13], [i8['ms']], marker='D', ms=8, color=AQUA, mec=SURFACE, ls='none', label='INT8, block 13')
        ax.axvline(13, color=INK2, lw=1, ls=(0, (2, 3)), zorder=0.5)
        ax.text(13.2, 40, 'block used in\nreplay + trees', color=INK2, fontsize=8, va='bottom')
        ax.set_title(f'{bw:g} GB/s DRAM', loc='left')
        ax.set_xlabel('DFlash block (pending root + draft slots), carry 5')
        ax.set_xlim(3, 19.5)
    axes[0].set_ylabel('one drafter pass, ms')
    axes[0].set_ylim(0, None)
    axes[0].legend(loc='upper left', fontsize=8)
    fig.suptitle('DFlash drafter cost vs. block size (complete drafter + shared 128k lm_head, compiled)', x=0.01,
                 ha='left', fontweight='bold', color=INK, fontsize=12)
    fig.text(0.01, 0.01, 'Voyager db08440, 64x64 array, 128-lane vector unit, 2 MiB scratchpad, 1024-token prefix, '
             '2048-slot cache, seeded random weights. Carry = new context rows from the previous round.',
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.05, 1, 0.94))
    return fig


def fig_speedup(priced):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    for ax, p in zip(axes, ('bf16', 'nf4')):
        for bw, ls, fill, dy in ((64.0, '-', True, -13), (32.0, (0, (4, 2)), False, 10)):
            tree = sorted((r for r in priced if r['bandwidth'] == bw and r['precision'] == p
                           and r['method'] == 'DFlash + DDTree'), key=lambda r: r['rows'])
            if tree:
                ax.plot([r['rows'] for r in tree], [r['speedup'] for r in tree], color=DFLASH, ls=ls, marker='o',
                        mfc=DFLASH if fill else SURFACE, mew=1.8, label=f'DFlash + DDTree, {bw:g} GB/s')
                last = max(tree, key=lambda r: r['speedup'])
                ax.annotate(f"best {last['speedup']:.2f}x @ {last['rows']}", (last['rows'], last['speedup']),
                            xytext=(0, dy), textcoords='offset points', ha='center', va='center', color=INK, fontsize=8.5)
            for r in priced:
                if r['bandwidth'] != bw or r['precision'] != p:
                    continue
                if r['method'] == 'DFlash chain':
                    ax.plot([r['rows']], [r['speedup']], marker='D', ms=8, mfc=DFLASH if fill else SURFACE,
                            mec=DFLASH, mew=2, ls='none', label=f'DFlash chain (13 rows), {bw:g} GB/s', zorder=5)
                    ax.annotate(f"{r['speedup']:.2f}x", (r['rows'], r['speedup']), xytext=(9, 0.6*dy),
                                textcoords='offset points', va='center', color=INK, fontsize=8.5)
                if r['method'].startswith('EAGLE-3 greedy'):
                    ax.plot([r['rows']], [r['speedup']], marker='s', ms=8, color=EAGLE,
                            mfc=EAGLE if fill else SURFACE, mew=1.8, ls='none',
                            label=f'EAGLE-3 greedy (64 rows, depth 7), {bw:g} GB/s', zorder=5)
        ax.axhline(1, color=INK2, lw=1, ls=(0, (3, 3)))
        ax.set_title(PREC_LABEL[p], loc='left')
        ax.set_xlabel('verify rows N'); ax.set_ylabel('speedup over plain decoding')
        ax.set_xlim(0, 132); ax.set_ylim(0.8, None)
    axes[0].legend(loc='lower right', fontsize=8)
    fig.suptitle('DFlash speedup on Sphinx at 64 vs. 32 GB/s (block 13 drafter; same acceptance on both)', x=0.01,
                 ha='left', fontweight='bold', color=INK, fontsize=12)
    fig.text(0.01, 0.01, textwrap.fill(
        'Speedup is against plain decoding at the same precision and bandwidth. Filled = 64 GB/s, hollow/dashed = 32 GB/s. '
        'Acceptance: DFlash oracle replay and live EAGLE-3, 16 held-out MT-Bench first turns, first 160 tokens, BF16 '
        '(reused for NF4). Target cost between compiled N is interpolated linearly (compiled at 1, 2, 8, 16, 24, 32, '
        '60, 64, 96 on both bases; 128 at 64 GB/s only).', 190), fontsize=7.5, color=INK2, linespacing=1.4)
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    return fig


def main():
    drafter, target, eagle = load()
    with open(HERE/'drafter_costs.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['bandwidth_gbs', 'precision', 'block', 'carry', 'pass_ms', 'layers_ms', 'lm_head_logsoftmax_ms',
                    'compute_busy', 'dram_busy', 'weight_mb', 'activation_mb', 'gemm_dispatch'])
        for (bw, p, b, c), v in sorted(drafter.items()):
            w.writerow([bw, p, b, c, round(v['ms'], 3), round(v['ms'] - v['head_ms'], 3), round(v['head_ms'], 3),
                        round(v['compute_busy'], 3), round(v['dram_busy'], 3), round(v['weight_mb'], 1),
                        round(v['act_mb'], 1), json.dumps(v['dispatch'])])
    priced = price(drafter, target, eagle)
    with open(HERE/'dflash_pricing.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(priced[0]))
        w.writeheader(); w.writerows(priced)
    for name, fig in (('figA_drafter_cost_vs_block.png', fig_drafter(drafter)),
                      ('figB_dflash_speedup_32_vs_64.png', fig_speedup(priced))):
        fig.savefig(HERE/name, dpi=160); plt.close(fig)
        print('wrote', HERE/name)
    print('\nbw  prec  block carry   pass   layers  head  compute dram  weightMB')
    for (bw, p, b, c), v in sorted(drafter.items()):
        print(f"{bw:4g} {p:5s} {b:3d} {c:3d}  {v['ms']:7.2f} {v['ms']-v['head_ms']:7.2f} {v['head_ms']:6.2f}  "
              f"{v['compute_busy']:.2f}   {v['dram_busy']:.2f}  {v['weight_mb']:7.1f}")
    print('\nbw  prec  method                              rows  tpr    round   tok/s  speedup  note')
    for r in priced:
        if r['method'] == 'DFlash + DDTree' and r['rows'] not in (16, 32, 64, 96):
            continue
        print(f"{r['bandwidth']:4g} {r['precision']:5s} {r['method']:36s} {r['rows']:3d} {r['tokens_per_round']:.3f} "
              f"{r['round_ms']:7.1f} {r['tok_s']:6.2f} {r['speedup']:.3f}  {r['note']}")


if __name__ == '__main__':
    main()
