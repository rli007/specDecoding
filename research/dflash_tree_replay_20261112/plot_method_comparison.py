"""Llama-3.1-8B method comparison on Sphinx: DFlash (+DDTree), EAGLE-3, standard SD.

Reads only saved artifacts:
  replay.json                      DFlash chain + DDTree replay, compiled drafter cost
  matched.json                     EAGLE-3 on the SAME 16 held-out prompts (compare_matched.py)
  ../fig2_sphinx_calibrated_20261103/fig2_panel_b.csv   target(N) cost, 64 GB/s
  ../fig2_sphinx_calibrated_20261103/fig2_panel_c.csv   standard SD row (Llama-3.2-1B, k=7)

Writes cmp1..cmp4 PNGs beside this file. Run: python plot_method_comparison.py
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG2 = HERE.parent/'fig2_sphinx_calibrated_20261103'

# Reference palette (dataviz skill, light mode). Slots 1-3 validate all-pairs.
SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
DFLASH, EAGLE, SD, VERIFY = '#2a78d6', '#eb6834', '#1baf7a', '#b9b8b2'
PRECISIONS = (('bf16', 'BF16'), ('nf4', 'NF4/INT6 (Sphinx quantized)'))

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False, 'font.size': 10, 'axes.titlesize': 10.5, 'axes.titleweight': 'bold',
    'axes.titlecolor': INK, 'legend.frameon': False, 'lines.linewidth': 2, 'lines.markersize': 6,
    'hatch.color': SURFACE, 'hatch.linewidth': 1.5, 'axes.axisbelow': True,
})

FOOTER = ('Llama-3.1-8B-Instruct, greedy. Costs: calibrated Voyager db08440, 64 GB/s, 1024-token prefix. '
          'DFlash and EAGLE-3: oracle replay on the same 16 held-out MT-Bench prompts (160 tokens).\n'
          'Standard SD: Llama-3.2-1B draft, MT-Bench Q81-85 (512 tokens) - different prompts. '
          'NF4 rows reuse BF16-basis acceptance for every method.')


def load():
    replay = json.loads((HERE/'replay.json').read_text())
    matched = json.loads((HERE/'matched.json').read_text())
    with open(FIG2/'fig2_panel_b.csv') as f:
        target = {(r['precision'], int(r['N'])): float(r['target_ms'])
                  for r in csv.DictReader(f) if float(r['bandwidth']) == 64.0}
    with open(FIG2/'fig2_panel_c.csv') as f:
        sd = {r['precision']: r for r in csv.DictReader(f) if r['method'] == 'chain_sd'}

    dflash_tree = sorted((r for r in replay['runs'] if r['split'] == 'heldout' and r['tree'] == 'ddtree'),
                         key=lambda r: r['rows'])
    chain = next(r for r in replay['runs'] if r['split'] == 'heldout' and r['tree'] == 'chain')
    ar = {p: target[(p, 1)] for p, _ in PRECISIONS}

    # Normalize every method to: rows, tokens/round, and per precision verify/draft ms per round.
    def dflash_row(r):
        out = {'rows': r['rows'], 'tpr': r['tokens_per_round']}
        for p, _ in PRECISIONS:
            if r[p]:
                out[p] = {'verify': r[p]['target_ms'], 'draft': r[p]['draft_ms']}
        return out

    eagle = []
    for r in matched['eagle3']:
        out = {'rows': r['rows'], 'tpr': r['tokens_per_round'], 'config': r['config']}
        for p, _ in PRECISIONS:
            verify = target[(p, r['rows'])]
            out[p] = {'verify': verify, 'draft': r[p]['round_ms'] - verify}
        eagle.append(out)

    sd_row = {'rows': int(sd['bf16']['N']), 'tpr': float(sd['bf16']['tokens_per_round'])}
    for p, _ in PRECISIONS:
        sd_row[p] = {'verify': float(sd[p]['target_ms']), 'draft': float(sd[p]['draft_ms'])}

    methods = {
        'tree': [dflash_row(r) for r in dflash_tree],
        'chain': dflash_row(chain),
        'eagle': eagle,
        'sd': sd_row,
    }
    for rows in (methods['tree'], methods['eagle'], [methods['chain']], [methods['sd']]):
        for m in rows:
            for p, _ in PRECISIONS:
                if p in m:
                    c = m[p]
                    c['round'] = c['verify'] + c['draft']
                    c['tok_s'] = m['tpr']/c['round']*1000
                    c['speedup'] = c['tok_s']/(1000/ar[p])
    return methods, ar


def at(rows, n):
    return next(r for r in rows if r['rows'] == n)


def headline_rows(m):
    """Best config of each method in the range Sphinx can verify cheaply (<=60 rows)."""
    return [
        ('DFlash + DDTree tree\n(60 rows, 1 drafter pass)', at(m['tree'], 60), DFLASH, None),
        ('EAGLE-3 tree\n(60 rows, depth 5, top-10)', at(m['eagle'], 60), EAGLE, None),
        ('DFlash chain, official\n(13 rows, 1 drafter pass)', m['chain'], DFLASH, '//'),
        ('Standard SD, 1B draft\n(k=7, 7 drafter passes)', m['sd'], SD, None),
    ]


def footer(fig, y=0.01):
    fig.text(0.01, y, FOOTER, fontsize=7.5, color=INK2, ha='left', va='bottom', linespacing=1.4)


def fig_headline(m, ar):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), sharex=True, sharey=True)
    rows = headline_rows(m)[::-1]
    for ax, (p, title) in zip(axes, PRECISIONS):
        for i, (label, r, color, hatch) in enumerate(rows):
            ax.barh(i, r[p]['speedup'], color=color, hatch=hatch, height=0.62, edgecolor=SURFACE, linewidth=2)
            ax.text(r[p]['speedup'] + 0.05, i, f"{r[p]['speedup']:.2f}x   {r[p]['tok_s']:.1f} tok/s",
                    va='center', color=INK, fontsize=9)
        ax.axvline(1, color=INK2, lw=1, ls=(0, (3, 3)), zorder=0.5)
        ax.text(1.05, -0.62, f'1x = plain decoding, {1000/ar[p]:.1f} tok/s', color=INK2, fontsize=8, va='center')
        ax.set_ylim(-0.9, len(rows) - 0.5)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.set_xlim(0, 5.0)
        ax.grid(axis='y', visible=False)
        ax.set_title(title, loc='left')
        ax.set_xlabel('speedup over plain decoding at the same precision')
    fig.suptitle('Llama-3.1-8B on Sphinx: speedup by speculative method', x=0.01, ha='left',
                 fontweight='bold', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    footer(fig)
    return fig


def fig_speedup_vs_rows(m):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for ax, (p, title) in zip(axes, PRECISIONS):
        tree = [r for r in m['tree'] if p in r]
        ax.plot([r['rows'] for r in tree], [r[p]['speedup'] for r in tree], marker='o', color=DFLASH,
                label='DFlash + DDTree tree')
        ax.plot([r['rows'] for r in m['eagle']], [r[p]['speedup'] for r in m['eagle']], marker='s',
                color=EAGLE, label='EAGLE-3 tree')
        c = m['chain']
        ax.plot([c['rows']], [c[p]['speedup']], marker='o', ms=9, mfc=SURFACE, mec=DFLASH, mew=2, ls='none',
                label='DFlash chain (official)')
        s = m['sd']
        ax.plot([s['rows']], [s[p]['speedup']], marker='D', ms=8, color=SD, mec=SURFACE, mew=1.5, ls='none',
                label='Standard SD, 1B draft, k=7')
        # Direct labels at line ends and on the single points.
        for x, y, text, dx, dy, ha in (
                (tree[-1]['rows'], tree[-1][p]['speedup'], 'DFlash tree', 6, 7, 'left'),
                (m['eagle'][-1]['rows'], m['eagle'][-1][p]['speedup'], 'EAGLE-3', 6, -9, 'left'),
                (c['rows'], c[p]['speedup'], 'DFlash chain', 9, 0, 'left'),
                (s['rows'], s[p]['speedup'], 'Std SD', 0, -13, 'center')):
            ax.annotate(f'{text}  {y:.2f}x', (x, y), xytext=(dx, dy), textcoords='offset points', ha=ha,
                        va='center', color=INK, fontsize=8.5)
        lo = min(s[p]['speedup'], c[p]['speedup'])
        hi = max(tree[-1][p]['speedup'], m['eagle'][-1][p]['speedup'])
        pad = (hi - lo)*0.18
        ax.set_ylim(lo - pad*1.4, hi + pad)
        ax.set_xlim(0, 84)
        ax.set_title(title, loc='left')
        ax.set_xlabel('verify rows N (tokens checked in one target pass)')
        ax.set_ylabel('speedup over plain decoding')
    axes[0].legend(loc='lower right', fontsize=8.5)
    fig.suptitle('Speedup vs. verification width (y-axes differ per panel)', x=0.01, ha='left',
                 fontweight='bold', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    footer(fig)
    return fig


def fig_acceptance(m):
    fig, ax = plt.subplots(figsize=(10.5, 4.8))
    tree = m['tree']
    ax.plot([r['rows'] for r in tree], [r['tpr'] for r in tree], marker='o', color=DFLASH,
            label='DFlash + DDTree tree')
    ax.plot([r['rows'] for r in m['eagle']], [r['tpr'] for r in m['eagle']], marker='s', color=EAGLE,
            label='EAGLE-3 tree')
    c, s = m['chain'], m['sd']
    ax.plot([c['rows']], [c['tpr']], marker='o', ms=9, mfc=SURFACE, mec=DFLASH, mew=2, ls='none',
            label='DFlash chain (official)')
    ax.plot([s['rows']], [s['tpr']], marker='D', ms=8, color=SD, mec=SURFACE, mew=1.5, ls='none',
            label='Standard SD, 1B draft, k=7')
    ax.annotate(f"Std SD {s['tpr']:.2f}: highest per round,\nbut 7 sequential 1B drafter passes\n"
                f"(different prompts, 512-token answers)",
                (s['rows'], s['tpr']), xytext=(16, 5.42), color=INK, fontsize=8.5,
                arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
    ax.annotate(f"DFlash chain {c['tpr']:.2f}", (c['rows'], c['tpr']), xytext=(8, -4), textcoords='offset points',
                color=INK, fontsize=8.5, va='top')
    e60, t60 = at(m['eagle'], 60), at(tree, 60)
    ax.annotate(f"EAGLE-3 {e60['tpr']:.2f}", (60, e60['tpr']), xytext=(6, 6), textcoords='offset points',
                color=INK, fontsize=8.5)
    ax.annotate(f"DFlash tree {t60['tpr']:.2f}", (60, t60['tpr']), xytext=(6, -10), textcoords='offset points',
                color=INK, fontsize=8.5)
    ax.axvspan(2, 60, color=INK2, alpha=0.05, lw=0)
    ax.text(31, 3.32, 'going from 2 to 60 rows raises Sphinx verify cost only 12-15%', ha='center', color=INK2, fontsize=8.5)
    ax.set_xlim(0, 132); ax.set_ylim(3.25, 5.75)
    ax.set_xlabel('verify rows N (tree nodes incl. the free root)')
    ax.set_ylabel('output tokens per target pass')
    ax.legend(loc='lower right', fontsize=8.5)
    fig.suptitle('Acceptance: tokens kept per verification round', x=0.01, ha='left', fontweight='bold',
                 color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    footer(fig)
    return fig


def fig_per_token(m, ar):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharex=True, sharey=True)
    # Top to bottom: plain decoding, then the headline order.
    rows = [('Plain decoding', None, INK2, None)] + [
        (label.split('\n')[0], r, color, hatch) for label, r, color, hatch in headline_rows(m)]
    rows = rows[::-1]
    for ax, (p, title) in zip(axes, PRECISIONS):
        for i, (label, r, color, hatch) in enumerate(rows):
            if r is None:
                verify, draft, sp = ar[p], 0.0, 1.0
            else:
                verify, draft, sp = r[p]['verify']/r['tpr'], r[p]['draft']/r['tpr'], r[p]['speedup']
            ax.barh(i, verify, color=VERIFY, height=0.62, edgecolor=SURFACE, linewidth=2)
            if draft:
                ax.barh(i, draft, left=verify, color=color, hatch=hatch, height=0.62, edgecolor=SURFACE,
                        linewidth=2)
            text = f'{verify + draft:.1f} ms' + (f'  (draft {draft:.1f})   {sp:.2f}x' if r else '')
            ax.text(verify + draft + 4, i, text, va='center', color=INK, fontsize=8.5)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.set_xlim(0, 330)
        ax.grid(axis='y', visible=False)
        ax.set_title(title, loc='left')
        ax.set_xlabel('ms per output token  (gray = verify, color = drafting)')
    fig.suptitle('Where each output token\'s time goes', x=0.01, ha='left', fontweight='bold', color=INK,
                 fontsize=12)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95))
    footer(fig)
    return fig


def main():
    m, ar = load()
    for name, fig in (('cmp1_headline_speedup.png', fig_headline(m, ar)),
                      ('cmp2_speedup_vs_rows.png', fig_speedup_vs_rows(m)),
                      ('cmp3_acceptance.png', fig_acceptance(m)),
                      ('cmp4_ms_per_token.png', fig_per_token(m, ar))):
        fig.savefig(HERE/name, dpi=160)
        plt.close(fig)
        print('wrote', HERE/name)
    print('\nmethod, precision, rows, tokens/round, verify ms, draft ms, tok/s, speedup')
    for label, r, *_ in headline_rows(m):
        for p, _ in PRECISIONS:
            c = r[p]
            print(f"{label.splitlines()[0]:28s} {p:5s} {r['rows']:3d} {r['tpr']:.3f} {c['verify']:8.2f} "
                  f"{c['draft']:7.2f} {c['tok_s']:6.2f} {c['speedup']:.3f}")


if __name__ == '__main__':
    main()
