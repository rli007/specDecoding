"""Six summary figures for research/outline_20261116/OUTLINE.md and SLIDES.md.  Reads saved artifacts only
(no compiler, no GPU, no model loads); runs in a few seconds.

    python research/outline_20261116/make_figures.py

  figA_project_arc.png           every method priced on Sphinx so far, BF16 vs Sphinx-quantized
  figB_ingest_law.png            where the NF4 1 -> 2 row verify step comes from
  figC_speedups_do_not_multiply.png   quantization x speculation vs the naive product, 7 bases
  figD_retention_gpu_vs_sphinx.png    share of the BF16 speculative speedup that survives 4-bit
  figE_bf16_premise.png          at BF16 the premise holds: rows are nearly free and return tokens
  figF_drafter_cost_vs_yield.png the drafter design space: ms of drafting vs tokens per step

Sources
  August basis (frozen results, typed in below with their files):
      docs/all_configs_and_isscc_comparison.md                         Medusa-1, standard SD (Llama-3.1-8B)
      voyager_out/followups_steps1_3_ctx512_20260816/summary.md        EAGLE-1, Medusa-2, EAGLE-3
      voyager_out/vicuna_assisted_sphinx_ctx512_20260816/comparison.json   standard SD (Vicuna)
  November basis (read from disk):
      research/sphinx_vllm_methods_20261113/sphinx_numbers.csv         DFlash, EAGLE-3 on seven bases
      research/method_comparison_20261112/numbers.csv                  standard SD, k=7
      research/fig2_sphinx_calibrated_20261103/bandwidth.csv           target pass vs rows, by precision and GB/s
      research/fig2_sphinx_calibrated_20261103/runs_feed2/             hypothetical 2x weight feed
      run_logs/vllm/sweep_20261113-101823/summary.csv                  GPU sweep (gitignored; fallback below)
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG2 = ROOT/'research/fig2_sphinx_calibrated_20261103'
SPHINX = ROOT/'research/sphinx_vllm_methods_20261113/sphinx_numbers.csv'
NUMBERS = ROOT/'research/method_comparison_20261112/numbers.csv'
VLLM = ROOT/'run_logs/vllm/sweep_20261113-101823/summary.csv'

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE, AQUA, GRAY = '#2a78d6', '#eb6834', '#1baf7a', '#b9b8b2'
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.axisbelow': True, 'font.size': 10, 'axes.titlesize': 10.5,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'legend.frameon': False, 'lines.linewidth': 2,
    'hatch.color': SURFACE, 'hatch.linewidth': 1.5,
})


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def chosen():
    """{(basis, method): row} for the plotted (fastest) shape of each method on each basis."""
    return {(r['basis'], r['method']): r for r in rows(SPHINX) if r['chosen'] == 'True'}


def note(fig, text, y=0.012):
    fig.text(0.012, y, text, fontsize=7.6, color=INK2, va='bottom', ha='left', wrap=True)


# --------------------------------------------------------------------------- A: project arc

AUGUST = [  # (label, BF16 speedup, Sphinx-quantized speedup)
    ('Medusa-1 · Vicuna-7B', 1.966, 1.188),                    # all_configs: N=64 BF16, N=32 quantized
    ('Standard SD k=5 · Vicuna-7B + 160M draft', 2.214, 1.328),  # vicuna_assisted .../comparison.json
    ('Medusa-2 · Vicuna-7B v1.5', 2.36, 1.39),                 # followups summary.md
    # followups summary.md reports 2.63 / 1.56 with five drafter forwards per step; official EAGLE-1 runs four.
    # Corrected 2026-10-14 (12.48 and 21.98 tok/s); docs/eagle1_sphinx_results.md still has the old values.
    ('EAGLE-1 · Vicuna-7B†', 2.74, 1.63),
    ('Standard SD k=5 · Llama-3.1-8B + 1B draft', 2.606, 1.740),  # all_configs
    ('EAGLE-3 · Llama-3.1-8B', 3.74, 1.94),                    # followups summary.md
]


def november():
    c = chosen()
    sd = {r['precision']: float(r['speedup']) for r in rows(NUMBERS) if r['method'] == 'Standard SD'}
    out = [('Standard SD k=7 · 1B draft', sd['bf16'], sd['nf4'])]
    for label, method in (('DFlash chain (official)', 'DFlash chain'),
                          ('EAGLE-3 tree, greedy', 'EAGLE-3 greedy'),
                          ('DFlash + DDTree', 'DFlash + DDTree')):
        out.append((label, float(c[('BF16, 64 GB/s', method)]['speedup']),
                    float(c[('NF4, 64 GB/s', method)]['speedup'])))
    return out


def fig_arc():
    nov = november()
    groups = [('August basis: 512-token context, pre-calibration compiler,\nBF16 acceptance reused for the quantized rows', AUGUST),
              ('November basis: Llama-3.1-8B-Instruct, 1024-token context,\nRTL-calibrated compiler, measured NF4/INT6 acceptance*', nov)]
    fig, ax = plt.subplots(figsize=(10.4, 6.6))
    y, ticks, labels = 0.0, [], []
    for title, items in groups:
        ax.text(0.62, y - 0.15, title, fontsize=8.6, color=INK, fontweight='bold', va='bottom', ha='left')
        y += 0.75
        for label, bf, q in items:
            ax.plot([q, bf], [y, y], color=GRID, lw=5, solid_capstyle='round', zorder=1)
            ax.scatter([bf], [y], s=70, color=INK2, zorder=3)
            ax.scatter([q], [y], s=70, color=BLUE, zorder=3)
            ax.text(bf + 0.07, y, f'{bf:.2f}x', va='center', ha='left', fontsize=9, color=INK2)
            ax.text(q - 0.07, y, f'{q:.2f}x', va='center', ha='right', fontsize=9, color=BLUE)
            ticks.append(y)
            labels.append(label)
            y += 1.0
        y += 0.9
    ax.axvline(1.0, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(1.0, y - 1.3, 'plain decoding', fontsize=8, color=INK2, ha='center', va='bottom')
    ax.set_yticks(ticks, labels, fontsize=9)
    ax.set_ylim(y - 0.9, -0.9)
    ax.set_xlim(0.6, 4.4)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('speedup over plain decoding at the same precision (Voyager cost model, 64 GB/s)')
    ax.scatter([], [], s=70, color=INK2, label='BF16 target')
    ax.scatter([], [], s=70, color=BLUE, label='Sphinx NF4/INT6 target')
    ax.legend(loc='upper right', fontsize=9, bbox_to_anchor=(1.0, 1.0))
    fig.suptitle('Every method tried loses a third to a half of its speedup once the target is quantized',
                 x=0.012, ha='left', fontsize=12.5, fontweight='bold', color=INK)
    note(fig, 'Each row is that method at its fastest measured shape. The two groups use different contexts, compiler '
              'versions and prompt sets, so compare within a group, not across.\n*Standard SD k=7 uses 5 questions and '
              'one acceptance value for both precisions. †Corrected for one over-charged drafter pass (repo docs still '
              'say 2.63x / 1.56x). Greedy decoding, batch 1. Compiler estimates, not silicon.')
    fig.subplots_adjust(left=0.33, right=0.97, top=0.92, bottom=0.17)
    fig.savefig(HERE/'figA_project_arc.png', dpi=160)
    plt.close(fig)
    return nov


# --------------------------------------------------------------------------- B: ingest law

BYTES_PER_WEIGHT = {'bf16': 2.0, 'int8': 1.0, 'nf4': 0.5, 'w4a16': 0.5, 'nvfp4': 0.5}   # nominal, scales excluded


def target_curves():
    cur = {}
    for r in rows(FIG2/'bandwidth.csv'):
        cur.setdefault((r['precision'], float(r['bandwidth'])), {})[int(r['N'])] = float(r['target_ms'])
    feed2 = {}
    for d in (FIG2/'runs_feed2').iterdir():
        m = re.match(r'^target_nf4_n(\d+)_r256$', d.name)
        f = d/'summary.json'
        if m and f.exists():
            js = json.loads(f.read_text())
            if js.get('status') == 'complete':
                feed2[int(m.group(1))] = js['extrapolated_full_model_ms']
    # both NF4 families have more compiled sizes on disk (64x64 array only) than bandwidth.csv lists
    for folder, bw in ((FIG2/'runs', 64.0), (FIG2/'runs_bw32', 32.0)):
        for d in folder.iterdir():
            m = re.match(r'^target_nf4_n(\d+)(_r256)?(_bw32)?$', d.name)
            f = d/'summary.json'
            if m and f.exists():
                js = json.loads(f.read_text())
                if js.get('status') == 'complete' and float(js['hardware']['dram_bandwidth']) == bw:
                    cur[('nf4', bw)].setdefault(int(m.group(1)), js['extrapolated_full_model_ms'])
    return cur, feed2


def fig_ingest():
    cur, feed2 = target_curves()
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.4, 5.6), gridspec_kw={'width_ratios': [1.15, 1]})

    series = [('64 GB/s (today\'s Sphinx basis)', cur[('nf4', 64.0)], BLUE, '-'),
              ('32 GB/s', cur[('nf4', 32.0)], ORANGE, '-'),
              ('64 GB/s + 2x array weight feed (hypothetical)', feed2, AQUA, (0, (4, 2)))]
    for label, pts, color, ls in series:
        xs = [n for n in sorted(pts) if n <= 128]
        a.plot(xs, [pts[n] for n in xs], color=color, ls=ls, marker='o', ms=4.5, label=label)
    a.set_xscale('log', base=2)
    a.set_xticks([1, 2, 4, 8, 16, 32, 64, 128], ['1', '2', '4', '8', '16', '32', '64', '128'])
    a.set_ylim(0, 320)
    a.set_xlabel('rows N checked in one target pass (1 = plain decoding)')
    a.set_ylabel('NF4/INT6 target pass, ms')
    a.set_title('NF4 target pass: 2 rows cost 1.7x one row, then rows are nearly free to 64', loc='left')
    a.legend(loc='upper left', fontsize=8.6)
    n64 = cur[('nf4', 64.0)]
    a.annotate(f'{n64[1]:.0f} ms -> {n64[2]:.0f} ms\n1 row: vector unit, fed at the DRAM rate\n'
               '2+ rows: 64x64 array, fed one weight row per cycle',
               xy=(2, n64[2]), xytext=(2.25, 14), fontsize=8.4, color=INK,
               arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
    a.annotate('past 64 rows the array\nruns out of rows:\ncompute-bound',
               xy=(96, n64[96]), xytext=(34, 262), fontsize=8.4, color=INK,
               arrowprops=dict(arrowstyle='->', color=INK2, lw=1))

    style = {'bf16': (INK2, 'o', 'BF16', True), 'int8': (AQUA, '^', 'INT8', True),
             'nf4': (BLUE, 's', 'NF4/INT6', True), 'w4a16': (BLUE, 'D', 'W4A16', False),
             'nvfp4': (ORANGE, 'D', 'NVFP4', False)}
    seen = set()
    for (p, bw), pts in sorted(cur.items()):
        if 1 not in pts or 2 not in pts:
            continue
        x, yv = bw / BYTES_PER_WEIGHT[p], pts[2] / pts[1]
        color, marker, label, filled = style[p]
        b.scatter([x], [yv], s=80, marker=marker, color=color if filled else SURFACE, edgecolor=color,
                  linewidth=1.8, zorder=3, label=None if p in seen else label)
        seen.add(p)
        if x == 64:                       # three bases land on the fill rate; labelled together below
            continue
        if x > 200:                       # NF4 at 128 and 256 GB/s: one label below, one above
            up = x > 400
            b.annotate(f'{label} @ {bw:.0f}', (x, yv), xytext=(0, 9 if up else -9), textcoords='offset points',
                       fontsize=7.8, color=INK2, ha='center', va='bottom' if up else 'top')
        else:
            b.text(x * 1.13, yv, f'{label} @ {bw:.0f}', fontsize=7.8, color=INK2, va='center', ha='left')
    b.annotate('BF16 @ 128, INT8 @ 64,\nNF4/INT6 @ 32: all 0.99-1.00', (64, 0.985), xytext=(72, 1.13), fontsize=7.8,
               color=INK2, ha='left', va='bottom', arrowprops=dict(arrowstyle='->', color=INK2, lw=0.9))
    b.axvline(64, color=INK, lw=1.2, ls=(0, (3, 3)))
    b.text(61, 2.12, 'array fill rate:\n64 weights / cycle', fontsize=8.4, color=INK, ha='right', va='top')
    b.axhline(1.0, color=INK2, lw=1)
    b.axvspan(64, 800, color=ORANGE, alpha=0.06, lw=0)
    b.text(700, 1.36, 'DRAM outruns the array:\nverification pays a step', fontsize=8.4, color=INK, ha='right', va='bottom')
    b.text(14.5, 1.06, 'DRAM is the limit either way:\nextra rows are free', fontsize=8.4, color=INK, ha='left', va='bottom')
    b.set_xscale('log', base=2)
    b.set_xticks([16, 32, 64, 128, 256, 512], ['16', '32', '64', '128', '256', '512'])
    b.set_xlim(13, 800)
    b.set_ylim(0.85, 2.2)
    b.set_xlabel('weights DRAM delivers per cycle = GB/s / bytes per weight (1 GHz)')
    b.set_ylabel('2-row pass time / 1-row pass time')
    b.set_title('The step appears once DRAM delivers > 64 weights/cycle', loc='left')
    b.legend(loc='center left', fontsize=8.4, bbox_to_anchor=(0.0, 0.66))

    fig.suptitle('Why quantization and speculation collide on Sphinx: the array ingests weights slower than 4-bit DRAM '
                 'delivers them', x=0.012, ha='left', fontsize=12.5, fontweight='bold', color=INK)
    note(fig, 'Llama-3.1-8B-Instruct shapes, Voyager db08440, 64x64 array, 128-lane vector unit, 1024-token prefix, one '
              'layer compiled and extrapolated x32. Right panel labels give DRAM GB/s; bytes per weight are nominal '
              '(2, 1, 0.5).\nHollow markers change activation or scale format as well as weight width. The 1-row price '
              'assumes the vector unit is fed at the DRAM rate, which the HLS source does not confirm. The 2x feed is an '
              'env-gated compiler patch, not RTL-calibrated.')
    fig.subplots_adjust(left=0.06, right=0.985, top=0.86, bottom=0.25, wspace=0.2)
    fig.savefig(HERE/'figB_ingest_law.png', dpi=160)
    plt.close(fig)
    return cur, feed2


# --------------------------------------------------------------------------- C: no multiplication

def fig_product():
    c = chosen()
    order = [('64 GB/s', ['BF16, 64 GB/s', 'INT8, 64 GB/s', 'NF4, 64 GB/s', 'NF4, 64 GB/s, 2x feed*']),
             ('32 GB/s', ['BF16, 32 GB/s', 'INT8, 32 GB/s', 'NF4, 32 GB/s'])]
    fig, ax = plt.subplots(figsize=(12.4, 5.6))
    x, ticks, labels, table = 0.0, [], [], []
    step, width = 1.45, 0.86
    for band, bases in order:
        ref = c[(f'BF16, {band}', 'DFlash + DDTree')]
        ref_plain, ref_sd = float(ref['plain_ms']), float(ref['speedup'])
        start = x
        for basis in bases:
            r = c[(basis, 'DFlash + DDTree')]
            quant = ref_plain / float(r['plain_ms'])
            sd = float(r['speedup'])
            total, naive = quant * sd, quant * ref_sd
            color = {'BF16': INK2, 'INT8': AQUA}.get(basis.split(',')[0], BLUE)
            ax.bar(x, quant, width=width, color=color, zorder=2)
            ax.bar(x, total - quant, bottom=quant, width=width, color=color, alpha=0.42, hatch='//', zorder=2)
            ax.text(x, quant / 2, f'quantization\n{quant:.2f}x' if quant > 1.01 else 'BF16\nplain', ha='center',
                    va='center', fontsize=8.2, color=SURFACE, fontweight='bold')
            ax.text(x, quant + (total - quant) / 2, f'speculation\nx{sd:.2f}', ha='center', va='center',
                    fontsize=8.2, color=INK)
            if naive > total * 1.01:
                ax.plot([x - 0.52, x + 0.52], [naive, naive], color=INK, lw=2, zorder=4)
                ax.text(x, naive + 0.2, f'{naive:.1f}x if multiplied', ha='center', va='bottom', fontsize=8.4,
                        color=INK)
                if naive - total > 1.5:
                    ax.text(x, total + 0.2, f'{total:.1f}x', ha='center', va='bottom', fontsize=10, color=INK,
                            fontweight='bold')
                else:                     # line sits just above the bar: put the total inside its top edge
                    ax.text(x, total - 0.18, f'{total:.1f}x', ha='center', va='top', fontsize=10, color=INK,
                            fontweight='bold')
            else:
                ax.text(x, total + 0.22, f'{total:.1f}x', ha='center', va='bottom', fontsize=9.5, color=INK,
                        fontweight='bold')
            ticks.append(x)
            labels.append(basis.split(',')[0] + ('\n+ 2x feed*' if 'feed' in basis else ''))
            table.append((basis, quant, sd, total, naive))
            x += step
        ax.text((start + x - step) / 2, -1.9, f'DRAM {band}', ha='center', va='top', fontsize=10, color=INK,
                fontweight='bold')
        x += 0.8
    ax.set_xticks(ticks, labels)
    ax.set_ylim(0, 15.5)
    ax.set_xlim(-0.75, x - step - 0.05)
    ax.grid(axis='x', visible=False)
    ax.set_ylabel('tokens/s relative to BF16 plain decoding\nat the same DRAM bandwidth')
    fig.suptitle('Quantization and speculation multiply at INT8 and at 32 GB/s, but not at NF4 on 64 GB/s',
                 x=0.012, ha='left', fontsize=12.5, fontweight='bold', color=INK)
    note(fig, 'Solid = plain decoding at that precision. Hatched = added by DFlash + DDTree at its fastest tree size on '
              'that basis (16 held-out MT-Bench prompts, in-sample). Black line = quantization speedup x the BF16 '
              'speculative speedup.\nNF4 bars use measured NF4/INT6 acceptance; INT8 bars reuse BF16 acceptance. '
              '*Hypothetical hardware (2 weight rows per cycle + 256 B bank port). Voyager db08440 estimates.',
         y=0.012)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.26)
    fig.savefig(HERE/'figC_speedups_do_not_multiply.png', dpi=160)
    plt.close(fig)
    return table


# --------------------------------------------------------------------------- D: retention

VLLM_FALLBACK = {('bf16', 'eagle3'): 2.587, ('nvfp4', 'eagle3'): 1.97, ('bf16', 'dflash'): 2.59, ('nvfp4', 'dflash'): 2.08}


def vllm():
    if not VLLM.exists():
        return dict(VLLM_FALLBACK), 'README values (run_logs not on disk)'
    out = {(r['precision'], r['algo']): float(r['speedup']) for r in rows(VLLM)}
    return out, 'summary.csv'


def fig_retention():
    c = chosen()
    g, src = vllm()
    groups = [('GPU, measured\n(vLLM, NVFP4 target,\nchains)', GRAY,
               [('EAGLE-3', g[('bf16', 'eagle3')], g[('nvfp4', 'eagle3')]),
                ('DFlash', g[('bf16', 'dflash')], g[('nvfp4', 'dflash')])])]
    for label, color, bf, q in (('Sphinx 64 GB/s\n(NF4/INT6, trees)', BLUE, 'BF16, 64 GB/s', 'NF4, 64 GB/s'),
                                ('Sphinx 64 GB/s\n+ 2x feed*', AQUA, 'BF16, 64 GB/s', 'NF4, 64 GB/s, 2x feed*'),
                                ('Sphinx 32 GB/s\n(NF4/INT6, trees)', ORANGE, 'BF16, 32 GB/s', 'NF4, 32 GB/s')):
        groups.append((label, color,
                       [('EAGLE-3', float(c[(bf, 'EAGLE-3 greedy')]['speedup']), float(c[(q, 'EAGLE-3 greedy')]['speedup'])),
                        ('DFlash', float(c[(bf, 'DFlash + DDTree')]['speedup']), float(c[(q, 'DFlash + DDTree')]['speedup']))]))
    fig, ax = plt.subplots(figsize=(10.4, 4.9))
    ticks, labels, out = [], [], []
    for i, (label, color, items) in enumerate(groups):
        for j, (method, bf, q) in enumerate(items):
            x = i * 2.6 + j
            keep = 100 * q / bf
            ax.bar(x, keep, width=0.82, color=color, hatch=None if j else '//', zorder=2)
            ax.text(x, keep + 1.5, f'{keep:.0f}%', ha='center', va='bottom', fontsize=10.5, color=INK, fontweight='bold')
            ax.text(x, keep / 2, f'{method}\n{bf:.2f}x\n-> {q:.2f}x', ha='center', va='center', fontsize=8.4,
                    color=INK if color == GRAY else SURFACE, fontweight='bold',
                    bbox=dict(boxstyle='round,pad=0.25', fc=color, ec='none'))
            out.append((label.replace('\n', ' '), method, bf, q, keep))
        ticks.append(i * 2.6 + 0.5)
        labels.append(label)
    ax.axhline(100, color=INK2, lw=1, ls=(0, (3, 3)))
    ax.text(groups.__len__() * 2.6 - 1.2, 101, 'speedups multiply', fontsize=8.4, color=INK2, ha='right', va='bottom')
    ax.set_xticks(ticks, labels)
    ax.set_ylim(0, 112)
    ax.grid(axis='x', visible=False)
    ax.set_ylabel('4-bit speculative speedup as a share\nof the BF16 speculative speedup')
    fig.suptitle('Sphinx at 64 GB/s keeps half of its speculative speedup at 4 bits; a GPU keeps about three quarters',
                 x=0.012, ha='left', fontsize=12.5, fontweight='bold', color=INK)
    note(fig, f'GPU: vLLM 0.33 on one RTX PRO 6000, 5 MT-Bench questions x 256 tokens, greedy, BF16 drafters, chains only '
              f'({src}). Sphinx: Voyager db08440 estimates, 16 held-out prompts, each method at its fastest tree, '
              'drafter quantized with the target.\nThe platforms differ in 4-bit format, drafter precision, tree use and '
              'prompts, so read this as direction, not a controlled comparison. *Hypothetical hardware.')
    fig.subplots_adjust(left=0.1, right=0.985, top=0.9, bottom=0.27)
    fig.savefig(HERE/'figD_retention_gpu_vs_sphinx.png', dpi=160)
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- E: BF16 premise

def fig_premise():
    cost = {int(r['N']): float(r['target_ms']) for r in rows(FIG2/'bandwidth.csv')
            if r['precision'] == 'bf16' and float(r['bandwidth']) == 64.0}
    for d in (FIG2/'runs').iterdir():                      # compiled sizes past 60 rows (64x64 array)
        m = re.match(r'^target_bf16_n(\d+)(_r256)?$', d.name)
        f = d/'summary.json'
        if m and f.exists():
            js = json.loads(f.read_text())
            if js.get('status') == 'complete' and float(js['hardware']['dram_bandwidth']) == 64.0:
                cost.setdefault(int(m.group(1)), js['extrapolated_full_model_ms'])
    acc = {1: 1.0}
    for r in rows(FIG2/'out_checkpoints/fig2_panel_a.csv'):
        if r['method'] == 'eagle3' and r['acceptance_precision'] == 'bf16':
            acc[int(r['N'])] = float(r['tokens_per_round'])
    fig, (a, b) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    xs = sorted(cost)
    a.plot(xs, [cost[n] for n in xs], color=INK2, marker='o', ms=4.5)
    a.axvspan(1, 64, color=AQUA, alpha=0.08, lw=0)
    a.axhline(cost[1], color=INK2, lw=1, ls=(0, (3, 3)))
    a.text(150, cost[1] - 9, f'plain decoding, {cost[1]:.0f} ms', fontsize=8.4, color=INK2, ha='right', va='top')
    a.annotate(f'64 rows: {cost[64]:.0f} ms\n(+{100 * (cost[64] / cost[1] - 1):.0f}% over one row)', xy=(64, cost[64]),
               xytext=(70, 190), fontsize=8.6, color=INK, arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
    a.text(32, 440, 'weights stream from DRAM once;\nthe idle array checks more rows', fontsize=8.6, color=INK,
           ha='center', va='top')
    a.text(118, 440, 'array is full:\nrows cost time', fontsize=8.6, color=INK, ha='center', va='top')
    a.set_xlim(0, 165)
    a.set_ylim(0, 460)
    a.set_xlabel('rows N checked in one target pass')
    a.set_ylabel('BF16 target pass, ms')
    a.set_title('Cost: a BF16 pass over 64 rows takes about as long as over 1', loc='left')
    xs = sorted(acc)
    b.plot(xs, [acc[n] for n in xs], color=BLUE, marker='o', ms=4.5)
    b.axvspan(1, 64, color=AQUA, alpha=0.08, lw=0)
    b.annotate(f'{acc[64]:.1f} tokens per pass\nat 64 rows', xy=(64, acc[64]), xytext=(78, 3.4), fontsize=8.6,
               color=INK, arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
    b.annotate('plain decoding:\n1 token per pass', xy=(1, 1.0), xytext=(14, 1.25), fontsize=8.6, color=INK,
               arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
    b.set_xlim(0, 165)
    b.set_ylim(0, 6)
    b.set_xlabel('rows N in the draft tree (EAGLE-3, depth 5, top-10)')
    b.set_ylabel('tokens committed per pass')
    b.set_title('Yield: the same pass commits 4 to 5 tokens instead of 1', loc='left')
    fig.suptitle('At BF16 the premise holds: checking 64 rows is nearly free, and it returns five tokens',
                 x=0.012, ha='left', fontsize=12.5, fontweight='bold', color=INK)
    note(fig, 'Llama-3.1-8B-Instruct. Cost: Voyager db08440, 64x64 array, 64 GB/s, 1024-token prefix, one layer x32. '
              'Yield: EAGLE-3 greedy, oracle replay on an A100, 16 MT-Bench first turns, 256-token cap.\n'
              'Drafting cost is not in the left panel; with it, EAGLE-3 reaches 3.7x at 64 rows.')
    fig.subplots_adjust(left=0.065, right=0.985, top=0.86, bottom=0.2, wspace=0.18)
    fig.savefig(HERE/'figE_bf16_premise.png', dpi=160)
    plt.close(fig)
    return cost, acc


# --------------------------------------------------------------------------- F: drafter plane

def fig_plane():
    """Every drafter as a point: how long it drafts per step vs how many tokens the step commits."""
    import numpy as np
    allrows = rows(SPHINX)
    sd = next(r for r in rows(NUMBERS) if r['method'] == 'Standard SD' and r['precision'] == 'nf4')
    panels = [('NF4, 64 GB/s', "Today's Sphinx basis: NF4, 64 GB/s", 145.0),
              ('NF4, 64 GB/s, 2x feed*', 'Cheap verification: NF4, 64 GB/s, 2x feed*', 93.0)]
    pick = [('DFlash chain', 'block 13 chain', 'DFlash chain', BLUE, 'o', False),
            ('DFlash + DDTree', None, 'DFlash + DDTree', BLUE, 'o', True),
            ('EAGLE-3 greedy', None, 'EAGLE-3, depth 5', ORANGE, 's', True),
            ('EAGLE-3 greedy', 'd7/K10, 64 rows', 'EAGLE-3, depth 7', ORANGE, '^', True),
            ('EAGLE-3 typical (lossy)', None, 'EAGLE-3 typical (lossy)', ORANGE, 'D', False)]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 5.4), sharey=True)
    out = []
    for ax, (basis, title, verify) in zip(axes, panels):
        plain = float(next(r for r in allrows if r['basis'] == basis)['plain_ms'])
        d = np.linspace(0, 125, 200)
        levels = [1.5, 2.0, 2.5] if verify > 120 else [2.0, 2.5, 3.0, 3.5]
        for lv in levels:
            y = lv * (verify + d) / plain
            ax.plot(d, y, color=GRID, lw=1.4, zorder=1)
            k = np.searchsorted(y, 7.05) - 1 if y[-1] > 7.05 else len(d) - 1
            ax.text(d[k], min(y[k], 7.05), f'{lv:.1f}x', fontsize=8.2, color=INK2, ha='right', va='bottom')
        pts = []
        for method, config, label, color, marker, filled in pick:
            cands = [r for r in allrows if r['basis'] == basis and r['method'] == method
                     and (r['config'] == config if config else r['chosen'] == 'True')]
            # skip a shape whose own verify pass is far from the one the guide lines assume
            if cands and abs(float(cands[0]['verify_ms']) - verify) / verify <= 0.15:
                r = cands[0]
                pts.append((label, float(r['step_ms']) - float(r['verify_ms']), float(r['tokens_per_step']),
                            float(r['speedup']), color, marker, filled))
        if basis == 'NF4, 64 GB/s':
            pts.append(('Standard SD, 7 draft passes', float(sd['round_ms']) - float(sd['verify_ms']),
                        float(sd['tokens_per_round']), float(sd['speedup']), AQUA, 'P', True))
        for label, dms, tok, sp, color, marker, filled in pts:
            ax.scatter([dms], [tok], s=95, marker=marker, color=color if filled else SURFACE, edgecolor=color,
                       linewidth=1.8, zorder=3)
            below = label.startswith('DFlash chain') or label.startswith('EAGLE-3, depth 5')
            left = label.startswith('Standard SD') or label.startswith('DFlash + DDTree')
            ax.annotate(f'{label}\n{sp:.2f}x', (dms, tok), xytext=(-9 if left else 9, -4 if below else 4),
                        textcoords='offset points', fontsize=8.4, color=INK, va='top' if below else 'bottom',
                        ha='right' if left else 'left')
            out.append((basis, label, dms, tok, sp))
        ax.set_xlim(0, 125)
        ax.set_ylim(2.5, 7.2)
        ax.set_xlabel('drafting time per step, ms')
        ax.set_title(f'{title}\n(lines: equal speedup for a {verify:.0f} ms verify pass)', loc='left')
    axes[0].set_ylabel('tokens committed per step')
    axes[0].annotate('better', xy=(4, 6.9), xytext=(26, 5.9), fontsize=9, color=INK2, ha='center',
                     arrowprops=dict(arrowstyle='->', color=INK2, lw=1.2))
    fig.suptitle('The drafter design space: up is more tokens, left is cheaper drafting, and verification sets the '
                 'exchange rate', x=0.012, ha='left', fontsize=12.5, fontweight='bold', color=INK)
    note(fig, 'Llama-3.1-8B-Instruct, 16 held-out MT-Bench prompts, measured NF4/INT6 acceptance (typical: estimated; '
              'standard SD: 5 questions). Drafting time is compiled (Voyager db08440). Labels give each point\'s own '
              'priced speedup.\nGray lines assume one verify cost, so they are a guide: real verify cost varies by '
              'tree size (132-153 ms today, 83-154 ms with the 2x feed). *Hypothetical hardware; standard SD is not '
              'compiled there.')
    fig.subplots_adjust(left=0.06, right=0.985, top=0.83, bottom=0.2, wspace=0.06)
    fig.savefig(HERE/'figF_drafter_cost_vs_yield.png', dpi=160)
    plt.close(fig)
    return out


def main():
    nov = fig_arc()
    cur, feed2 = fig_ingest()
    table = fig_product()
    keep = fig_retention()
    pcost, pacc = fig_premise()
    plane = fig_plane()
    with open(HERE/'figure_numbers.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['figure', 'row', 'a', 'b', 'c', 'd'])
        for label, bf, q in AUGUST:
            w.writerow(['A', f'August | {label}', f'bf16_speedup={bf}', f'quantized_speedup={q}', '', ''])
        for label, bf, q in nov:
            w.writerow(['A', f'November | {label}', f'bf16_speedup={bf:.3f}', f'quantized_speedup={q:.3f}', '', ''])
        for (p, bw), pts in sorted(cur.items()):
            if 1 in pts and 2 in pts:
                w.writerow(['B', f'{p} @ {bw:.0f} GB/s', f'weights_per_cycle={bw / BYTES_PER_WEIGHT[p]:.0f}',
                            f't1_ms={pts[1]:.2f}', f't2_ms={pts[2]:.2f}', f'ratio={pts[2] / pts[1]:.3f}'])
        w.writerow(['B', 'nf4 @ 64 GB/s, 2x feed', '', f't1_ms={feed2[1]:.2f}', f't2_ms={feed2[2]:.2f}',
                    f'ratio={feed2[2] / feed2[1]:.3f}'])
        for basis, quant, sd, total, naive in table:
            w.writerow(['C', basis, f'quant={quant:.3f}', f'sd={sd:.3f}', f'total={total:.3f}', f'naive={naive:.3f}'])
        for label, method, bf, q, pct in keep:
            w.writerow(['D', f'{label} | {method}', f'bf16={bf:.3f}', f'four_bit={q:.3f}', f'kept_pct={pct:.1f}', ''])
        for n in sorted(pcost):
            w.writerow(['E', f'bf16 @ 64 GB/s, N={n}', f'target_ms={pcost[n]:.2f}',
                        f'tokens_per_pass={pacc[n]:.3f}' if n in pacc else '', '', ''])
        for basis, label, dms, tok, sp in plane:
            w.writerow(['F', f'{basis} | {label}', f'draft_ms={dms:.2f}', f'tokens_per_step={tok:.3f}',
                        f'speedup={sp:.3f}', ''])
    print('wrote 6 figures + figure_numbers.csv to', HERE)


if __name__ == '__main__':
    main()
