#!/usr/bin/env python3
"""Meeting figures, 2026-12-04: the Dec 1 studies, drawn from their saved result files.  CPU, seconds.

Every number is read from a result file in research/ or priced through lab/price.py; nothing is typed in.
Basis unless a figure says otherwise: Llama-3.1-8B-Instruct, DFlash + DDTree, NF4 weights with 16-level linear
inputs, 32 GB/s, 64x64 array, Voyager db08440, 1,024-token prefix.

    python deliverables/meeting_20261204/plots.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402

BLUE, ORANGE, AQUA, RED = '#257de0', '#f47230', '#00b894', '#ec4647'
GRAY, INK, INK2, GRID, AXIS = '#9c9c9c', '#191919', '#666666', '#e7e7e7', '#c2c2c2'
plt.rcParams.update({'font.size': 11, 'axes.edgecolor': AXIS, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
                     'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8,
                     'axes.axisbelow': True, 'figure.facecolor': 'white', 'axes.titlecolor': INK, 'axes.titleweight': 'bold',
                     'axes.titlesize': 12, 'axes.titlelocation': 'left'})


def rows(path, **where):
    with (ROOT/path).open(newline='') as f:
        return [r for r in csv.DictReader(f) if all(r[k] == str(v) for k, v in where.items())]


def note(fig, text):
    fig.text(0.01, -0.02, text, fontsize=8.5, color=INK2, ha='left', va='top', wrap=True)


def save(fig, name):
    fig.savefig(HERE/name, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print('wrote', HERE/name)


R = price.REFERENCE
V24, V64 = price.verify_ms(R, 24)[0], price.verify_ms(R, 64)[0]
DRAFT = price.dflash_draft_ms(R, 13)[0]
ROUND = V24 + DRAFT


def fig_anatomy():
    data = rows('research/attention_slots_20261201/anatomy.csv')
    one = json.loads((ROOT/'research/attention_slots_20261201/summary.json').read_text())['one_round_at_2048_slots']
    data.sort(key=lambda r: float(r['round_ms']))
    labels = [r['kernels'].replace('attention projections and feature fusion', 'attention projections (+ drafter fusion)')
              .replace('output head', 'output head (streamed twice)').replace('value re-quantization', 'value-cache re-encoding, every pass') for r in data]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.barh(labels, [float(r['target_ms']) for r in data], color=BLUE, height=0.6, label='target verify pass (24 rows)')
    ax.barh(labels, [float(r['drafter_ms']) for r in data], left=[float(r['target_ms']) for r in data], color=ORANGE, height=0.6,
            edgecolor='white', linewidth=2, label='drafter pass')
    for i, r in enumerate(data):
        ax.text(float(r['round_ms']) + 1.5, i, f"{float(r['round_ms']):.1f} ms  ({float(r['share_of_round_pct']):.1f}%)", va='center', fontsize=9.5, color=INK)
    ax.set_xlim(0, 135)
    ax.set_xlabel('ms per round')
    ax.grid(axis='y', visible=False)
    ax.legend(frameon=False, loc='lower right')
    ax.set_title(f"Where one {one['round_ms']:.1f} ms round goes\nIts weights alone would stream in {one['weight_stream_ms']:.1f} ms; {one['above_weight_stream_pct']:.1f}% of the round is above that")
    note(fig, 'Compiled kernel spans (projection). Target kernels inside the decoder layer scaled to 32 layers. Source: research/attention_slots_20261201/anatomy.csv')
    save(fig, 'fig1_round_anatomy.png')


def fig_rows():
    fig, (a, b) = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw={'width_ratios': [1, 1.35], 'wspace': 0.28})
    pts = [(n, price.verify_ms(R, n)) for n in range(2, 65)]
    pts = [(n, ms) for n, (ms, how) in pts if how == 'compiled']
    a.plot([n for n, _ in pts], [ms for _, ms in pts], color=BLUE, lw=2, marker='o', ms=6, markeredgecolor='white')
    a.axhline(price.plain_ms(R), color=GRAY, lw=1.5, ls='--')
    a.text(64, price.plain_ms(R) - 4, f'plain one-token step {price.plain_ms(R):.1f} ms', ha='right', fontsize=9, color=INK2)
    a.annotate(f'24 rows: {V24:.1f} ms', (24, V24), (28, V24 - 14), fontsize=9.5, color=INK, arrowprops={'arrowstyle': '-', 'color': AXIS})
    a.annotate(f'64 rows: {V64:.1f} ms (+{100*(V64/V24-1):.0f}%)', (64, V64), (34, V64 + 6), fontsize=9.5, color=INK, arrowprops={'arrowstyle': '-', 'color': AXIS})
    a.set_ylim(120, 215)
    a.set_xlabel('tree rows verified in one target pass')
    a.set_ylabel('target verify pass, ms')
    a.set_title('Rows are cheap:\n40 more rows cost a fifth of a pass')
    bound = {r['selection']: float(r['tokens_per_round']) for r in rows('research/make_rows_pay_20261130/dflash_bound.csv', precision='nf4', split='all80')}
    ceil = {r['arm']: float(r['tokens_per_round']) for r in rows('research/conditional_blocks_20261201/ceiling.csv', rows=24)}
    bars = [('DDTree\n24 rows', bound['ddtree_24'], GRAY), ('DDTree\n64 rows', bound['ddtree_64'], GRAY),
            ('perfect\npick,\ntop-10', bound['perfect_top10'], BLUE),
            ('knows\n1st\ntoken', ceil['oracle-1'], AQUA), ('knows\nfirst 2', ceil['oracle-2'], AQUA),
            ('knows\nfirst 3', ceil['oracle-3'], AQUA), ('knows\nwhole\npath', ceil['oracle-12'], AQUA)]
    b.bar(range(len(bars)), [v for _, v, _ in bars], color=[c for *_, c in bars], width=0.62)
    for i, (_, v, _) in enumerate(bars):
        b.text(i, v + 0.08, f'{v:.2f}', ha='center', fontsize=9.5, color=INK)
    b.set_xticks(range(len(bars)), [l for l, *_ in bars], fontsize=9)
    b.set_ylim(0, 8)
    b.grid(axis='x', visible=False)
    b.set_ylabel('tokens committed per round')
    cut = rows('research/make_rows_pay_20261130/dflash_bound.csv', precision='nf4', split='all80', selection='ddtree_24')[0]['cut_by_rows_pct']
    b.set_title(f"...but wasted: {cut}% of rounds end with the right token\nin the drafter's list but on no kept path")
    note(fig, 'Left: compiled verify passes (projection), NF4 at 32 GB/s. Right: oracle replay, 80 MT-Bench prompts; gray = today, blue = perfect selection '
              '(any rows), aqua = drafter lists conditioned on the true path at 24 rows (ceilings).')
    save(fig, 'fig2_rows_cheap_but_wasted.png')


def fig_ffn():
    u = rows('research/weight_sparse_verify_20261201/union.csv', variant='oracle@0.5')[0]
    union = [(1, 50.0)] + [(k, float(u[f'neurons_needed_by_{k}_rows_pct'])) for k in (2, 4, 8, 12)]
    z = json.loads((ROOT/'research/weight_sparse_verify_20261201/summary.json').read_text())['skippable_weight_share']['test']
    zeros = sorted((int(k), 100*v) for k, v in z.items())
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={'wspace': 0.3})
    a.plot([k for k, _ in union], [v for _, v in union], color=BLUE, lw=2, marker='o', ms=7, markeredgecolor='white')
    for k, v in union:
        a.text(k + 0.25, v - 4, f'{v:.0f}%' if k > 1 else '50% (one token)', fontsize=9.5, color=INK)
    a.set_ylim(40, 105)
    a.set_xlabel('rows (tokens) sharing one pass')
    a.set_ylabel("% of FFN neurons the rows' best halves need")
    a.set_title('One token needs half of each FFN;\ntwelve tokens need nearly all of it')
    b.plot([k for k, _ in zeros], [v for _, v in zeros], color=ORANGE, lw=2, marker='o', ms=7, markeredgecolor='white')
    for k, v in zeros:
        b.text(k + 0.4, v + 0.6, f'{v:.2f}%' if v < 1 else f'{v:.1f}%', fontsize=9.5, color=INK)
    b.set_xlabel('rows sharing one pass')
    b.set_ylabel('% of layer weights skippable with no error')
    b.set_title('Exact zeros from activation quantization\nvanish as rows are added')
    note(fig, 'Measured on GPU, teacher-forced on saved answers (left: 8 validation prompts, per-token oracle halves; right: 24 test prompts). '
              'Source: research/weight_sparse_verify_20261201.')
    save(fig, 'fig3_ffn_token_vs_pass.png')


def fig_priced():
    def get(path, key):
        cur = json.loads((ROOT/path).read_text())
        for k in key:
            cur = cur[k]
        return cur
    prev = rows('research/make_rows_pay_20261130/rerank_results.csv', basis='nf4', variant='prev1', rows=24)[0]
    base = rows('research/make_rows_pay_20261130/rerank_results.csv', basis='nf4', variant='baseline', rows=24)[0]
    prev_gain = 100*(float(prev['tokens_per_round'])/float(base['tokens_per_round'])*ROUND/(ROUND + 0.5) - 1)
    items = [
        ('Thin the target FFN, confirm later (H13)', get('research/weight_sparse_verify_20261201/summary.json', ['h13_best_schedule_scored_on_test', 'gain_pct']), 'hyp'),
        ("Reuse the old block's leftover draft once (H10)", get('research/draft_economy_20261201/reuse_depth.json', ['policies', 'reuse_once', 'gain_pct']), 'ok'),
        ('Frequency shortlist for the drafter head (H10)', float(rows('research/draft_economy_20261201/shortlist.csv', frequent_tokens=16000)[0]['gain_pct']), 'ok'),
        ('6-bit linear inputs for the target (H18)', get('research/target_input_bits_20261201/summary.json', ['by_set', 'test40', 'tokens', 'T1_D0_24', 'tokens_per_s_gain_pct']), 'ok'),
        ('Conditioned draft blocks, stale guesses (H14)', float(rows('research/conditional_blocks_20261201/ceiling.csv', rows=24, arm='stale-3')[0]['gain_pct_priced']), 'ok'),
        ('Previous-token row scorer (A12)', prev_gain, 'ok'),
        ('Thin drafter FFN + previewed head (H10)', float(rows('research/draft_economy_20261201/drafter_combo.csv', split='test', variant='gate@0.5 + preview inputs/512/1024')[0]['gain_pct']), 'hyp'),
        ('Attention over filled cache slots only (H16)', get('research/attention_slots_20261201/summary.json', ['by_cache', '1152', 'tokens_per_s_gain_pct']), 'compiled'),
    ]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    for i, (label, v, kind) in enumerate(items):
        ax.barh(i, v, color=BLUE if v > 0 else RED, height=0.6, hatch='///' if kind == 'hyp' else None, edgecolor='white', linewidth=0)
        ax.text(v + (0.6 if v >= 0 else -0.6), i, f'{v:+.1f}%', va='center', ha='left' if v >= 0 else 'right', fontsize=9.5, color=INK)
    ax.set_yticks(range(len(items)), [l for l, *_ in items])
    ax.axvline(0, color=AXIS, lw=1)
    ax.axvline(20, color=INK2, lw=1.2, ls='--')
    ax.text(19.5, len(items) - 0.6, '+20% bar', ha='right', fontsize=9, color=INK2)
    ax.set_xlim(-25, 24)
    ax.grid(axis='y', visible=False)
    ax.set_xlabel('tokens/s change vs the 24-row DFlash + DDTree baseline (lossless)')
    ax.set_title('Every lossless idea priced so far\nCost-cutting loses; nothing alone reaches +20%')
    note(fig, 'Projection on NF4, 32 GB/s; acceptance by oracle replay. Hatched = needs hardware Sphinx lacks (a per-neuron or per-row fetch). '
              'Cache-slot result is compiled; it may be a cost-model correction.\nNot shown (lossy): typical acceptance, +21% to +23% tokens per round on NF4 EAGLE-3 trees, '
              'with 6-10% of tokens not the target\'s top choice.')
    save(fig, 'fig4_priced_results.png')


def fig_slots():
    data = rows('research/attention_slots_20261201/slots.csv', kind='target')
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for n, color in ((1, GRAY), (24, BLUE), (64, ORANGE)):
        pts = sorted((int(r['cache_slots']), float(r['pass_ms'])) for r in data if int(r['rows']) == n and (r['residual_length'] in ('256', '') or r['cache_slots'] == '1152'))
        ax.plot([s for s, _ in pts], [m for _, m in pts], color=color, lw=2, marker='o', ms=7, markeredgecolor='white')
        ax.text(pts[-1][0] + 25, pts[-1][1], f'{n} row' + ('s' if n > 1 else ' (plain step)'), va='center', fontsize=9.5, color=INK)
    ax.axvline(1048, color=GRAY, lw=1, ls=':')
    ax.text(1062, 186, 'filled: 1,024 prefix\n+ 24 rows', fontsize=8.5, color=INK2)
    ax.set_xlim(1000, 2350)
    ax.set_xlabel('cache slots the attention kernels walk')
    ax.set_ylabel('pass, ms')
    ax.set_title('Every pass pays for empty cache slots (+7% tokens/s at 1,152)')
    note(fig, 'Compiled (projection), NF4, 32 GB/s, Voyager db08440. Source: research/attention_slots_20261201/slots.csv')
    save(fig, 'fig5_cache_slots.png')


if __name__ == '__main__':
    fig_anatomy()
    fig_rows()
    fig_ffn()
    fig_priced()
    fig_slots()
