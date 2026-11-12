"""Figures for the DFlash tree replay (2026-11-12). Reads only saved artifacts:
replay.json (this folder), fig2_panel_b.csv / fig2_panel_c.csv (calibrated Voyager
target + EAGLE-3 rows) and the two compiled DFlash drafter summaries."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
FIG2 = HERE.parent/'fig2_sphinx_calibrated_20261103'

# Reference palette (dataviz skill, light mode): slot 1 blue, 2 orange, 3 aqua.
SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
DFLASH, EAGLE, DRAFT, VERIFY = '#2a78d6', '#eb6834', '#1baf7a', '#b9b8b2'

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False, 'font.size': 10, 'axes.titlesize': 11, 'axes.titleweight': 'bold',
    'axes.titlecolor': INK, 'legend.frameon': False, 'lines.linewidth': 2, 'lines.markersize': 6,
})


def load():
    replay = json.loads((HERE/'replay.json').read_text())
    target = {}
    with open(FIG2/'fig2_panel_b.csv') as f:
        for r in csv.DictReader(f):
            if float(r['bandwidth']) == 64.0 and r['precision'] in ('nf4', 'bf16'):
                target.setdefault(r['precision'], {})[int(r['N'])] = float(r['target_ms'])
    eagle = {}
    with open(FIG2/'fig2_panel_c.csv') as f:
        for r in csv.DictReader(f):
            if r['method'] == 'eagle3' and r['precision'] in ('nf4', 'bf16') and 'interp' not in r['flags']:
                eagle.setdefault(r['precision'], []).append(
                    {k: float(r[k]) for k in ('N', 'tokens_per_round', 'target_ms', 'draft_ms', 'carry_ms',
                                              'round_ms', 'speedup')})
    for p in eagle:
        eagle[p].sort(key=lambda r: r['N'])
    matched = HERE/'matched.json'
    if matched.exists():   # same 16 held-out prompts as DFlash (compare_matched.py) replaces Fig 2's 6 others
        rows = json.loads(matched.read_text())['eagle3']
        eagle = {p: [{'N': r['rows'], 'tokens_per_round': r['tokens_per_round'], 'speedup': r[p]['speedup_vs_ar'],
                      **{k: v for k, v in next(e for e in eagle[p] if e['N'] == r['rows']).items()
                         if k in ('target_ms', 'draft_ms', 'carry_ms')}} for r in rows] for p in ('nf4', 'bf16')}
        eagle['label'] = 'EAGLE-3, same 16 prompts'
    else:
        eagle['label'] = 'EAGLE-3 (Fig 2, 6 OTHER prompts)'
    return replay, target, eagle


def runs(replay, split, tree):
    return sorted((r for r in replay['runs'] if r['split'] == split and r['tree'] == tree and r['horizon'] == 12),
                  key=lambda r: r['rows'])


def note(fig, text):
    fig.text(0.01, 0.01, text, fontsize=8, color=INK2, ha='left', va='bottom')


def fig_cost(target):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for p, label in (('bf16', 'BF16 target'), ('nf4', 'NF4/INT6 target (Sphinx)')):
        n = sorted(target[p]); ms = [target[p][k] for k in n]
        ax.plot(n, ms, marker='o', color=DFLASH if p == 'nf4' else INK2, label=label)
        ax.annotate(label, (n[-1], ms[-1]), xytext=(6, 0), textcoords='offset points', va='center', color=INK, fontsize=9)
    t = target['nf4']
    ax.annotate(f'N=1 -> 2: +{t[2]-t[1]:.0f} ms\n(1 row on the MVU at DRAM speed;\n2+ rows on the matrix unit,\nwhich takes weights in at half that rate)',
                xy=(2, t[2]), xytext=(12, 30), color=INK, fontsize=8.5,
                arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
    ax.annotate(f'N=2 -> 60: only +{t[60]-t[2]:.0f} ms', xy=(40, t[40]), xytext=(25, 185), color=INK, fontsize=8.5,
                arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
    ax.set_xlim(0, 72); ax.set_ylim(0, 300)
    ax.set_xlabel('verify rows N (tokens checked in one target pass)'); ax.set_ylabel('target verify step, ms')
    ax.set_title('1. What Sphinx charges to verify N tokens at once')
    note(fig, 'Calibrated Voyager db08440, Llama-3.1-8B, 64 GB/s, 1024-token prefix (fig2_panel_b.csv).')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def fig_acceptance(replay, eagle):
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    held, all80 = runs(replay, 'heldout', 'ddtree'), runs(replay, 'all80', 'ddtree')
    chain = runs(replay, 'heldout', 'chain')[0]
    ax.plot([r['rows'] for r in held], [r['tokens_per_round'] for r in held], marker='o', color=DFLASH,
            label='DFlash tree, 16 held-out prompts')
    ax.plot([r['rows'] for r in all80], [r['tokens_per_round'] for r in all80], color=DFLASH, lw=1, ls='--',
            label='DFlash tree, all 80 prompts')
    ax.plot([chain['rows']], [chain['tokens_per_round']], marker='o', ms=8, mfc=SURFACE, mec=DFLASH, mew=2, ls='none',
            label='DFlash chain (official), 13 rows')
    e = eagle['bf16']
    ax.plot([r['N'] for r in e], [r['tokens_per_round'] for r in e], marker='s', color=EAGLE,
            label=eagle['label'])
    t13 = next(r for r in held if r['rows'] == 13)
    ax.annotate(f"same 13 rows:\n{chain['tokens_per_round']:.2f} -> {t13['tokens_per_round']:.2f} (+"
                f"{t13['tokens_per_round']/chain['tokens_per_round']*100-100:.0f}%)",
                xy=(13, t13['tokens_per_round']), xytext=(22, 3.55), color=INK, fontsize=8.5,
                arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
    ax.axvspan(2, 60, color=DFLASH, alpha=0.05, lw=0)
    ax.text(31, 3.05, 'rows Sphinx verifies for ~the same cost (fig 1)', ha='center', color=INK2, fontsize=8.5)
    ax.set_xlim(0, 132); ax.set_ylim(3.0, 5.5)
    ax.set_xlabel('verify rows N (tree nodes incl. the free root)'); ax.set_ylabel('tokens per round')
    ax.set_title('2. What a tree buys: tokens kept per target pass')
    ax.legend(loc='lower right', fontsize=8.5)
    note(fig, 'BF16 greedy replay vs saved references (both methods). DFlash: block 12, DDTree rule, top-32. '
              'EAGLE-3: depth 5.')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def fig_speedup(replay, eagle):
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2))
    held = runs(replay, 'heldout', 'ddtree')
    chain = runs(replay, 'heldout', 'chain')[0]
    for ax, p, title in ((axes[0], 'nf4', 'NF4/INT6 (Sphinx)'), (axes[1], 'bf16', 'BF16')):
        pts = [r for r in held if r[p]]
        ax.plot([r['rows'] for r in pts], [r[p]['speedup_vs_ar'] for r in pts], marker='o', color=DFLASH,
                label='DFlash tree')
        ax.plot([chain['rows']], [chain[p]['speedup_vs_ar']], marker='o', ms=8, mfc=SURFACE, mec=DFLASH, mew=2,
                ls='none', label='DFlash chain')
        e = eagle[p]
        ax.plot([r['N'] for r in e], [r['speedup'] for r in e], marker='s', color=EAGLE, label=eagle['label'])
        last = pts[-1]
        ax.annotate(f"{last[p]['speedup_vs_ar']:.2f}x", (last['rows'], last[p]['speedup_vs_ar']), xytext=(6, 0),
                    textcoords='offset points', va='center', color=INK, fontsize=9)
        ax.annotate(f"{e[-1]['speedup']:.2f}x", (e[-1]['N'], e[-1]['speedup']), xytext=(6, 0),
                    textcoords='offset points', va='center', color=INK, fontsize=9)
        ax.set_xlim(0, 68); ax.set_title(title)
        ax.set_xlabel('verify rows N'); ax.set_ylabel('speedup vs plain decoding on Sphinx')
    axes[0].set_ylim(1.5, 2.3); axes[1].set_ylim(2.8, 4.0)
    axes[0].legend(loc='lower right', fontsize=8.5)
    fig.suptitle('3. Speedup on Sphinx = tokens per round / (verify + draft time)', fontweight='bold', color=INK,
                 fontsize=11)
    note(fig, 'Compiled costs (Voyager db08440, 64 GB/s). Both methods use BF16 acceptance on the same 16 prompts, '
              'also in the NF4 panel.')
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    return fig


def fig_breakdown(replay, eagle):
    fig, ax = plt.subplots(figsize=(8.0, 3.9))
    dflash_ms = {p: replay['draft_ms'][p]['ms'] for p in ('nf4', 'bf16')}
    held24 = next(r for r in runs(replay, 'heldout', 'ddtree') if r['rows'] == 24)
    rows = []
    for p, name in (('nf4', 'NF4'), ('bf16', 'BF16')):
        e = next(r for r in eagle[p] if r['N'] == 24)
        rows.append((f'EAGLE-3, {name}', e['target_ms'], e['draft_ms'] + e['carry_ms'], '5 passes + carry'))
        rows.append((f'DFlash tree, {name}', held24[p]['target_ms'], dflash_ms[p], '1 drafter pass'))
    labels = [r[0] for r in rows][::-1]
    for i, (label, verify, draft, how) in enumerate(rows[::-1]):
        ax.barh(i, verify, color=VERIFY, height=0.6, edgecolor=SURFACE, linewidth=2,
                label='target verify (N=24)' if i == 0 else None)
        ax.barh(i, draft, left=verify, color=DRAFT, height=0.6, edgecolor=SURFACE, linewidth=2,
                label='drafting' if i == 0 else None)
        ax.text(verify + draft + 6, i, f'{verify + draft:.0f} ms   (draft {draft:.1f} ms, {how})', va='center',
                color=INK, fontsize=8.5)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlim(0, 600); ax.grid(axis='y', visible=False)
    ax.set_xlabel('ms per round'); ax.set_title('4. Where one round goes at N=24')
    ax.legend(loc='upper center', bbox_to_anchor=(0.45, -0.2), ncol=2, fontsize=8.5)
    note(fig, 'Same target cost for both at N=24; the difference is drafting. Compiled drafter costs.')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return fig


def main():
    replay, target, eagle = load()
    for name, fig in (('fig1_verify_cost.png', fig_cost(target)),
                      ('fig2_acceptance.png', fig_acceptance(replay, eagle)),
                      ('fig3_speedup.png', fig_speedup(replay, eagle)),
                      ('fig4_round_breakdown.png', fig_breakdown(replay, eagle))):
        fig.savefig(HERE/name, dpi=160)
        plt.close(fig)
        print('wrote', HERE/name)


if __name__ == '__main__':
    main()
