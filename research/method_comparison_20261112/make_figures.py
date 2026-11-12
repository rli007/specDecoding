"""Llama-3.1-8B on Sphinx: acceptance, cost breakdown and speedup for standard SD,
DFlash (chain and DDTree), and EAGLE-3 (greedy and typical acceptance).

Common acceptance horizon: the first 160 output tokens of each answer (DFlash's
saved references stop at 160). Questions:
  * DFlash, EAGLE-3: the 16 held-out MT-Bench first turns of E43 (qid x2, x3).
    DFlash is an oracle replay against BF16 greedy references (user-only prompt);
    EAGLE-3 is the live A100 BF16 run of the typical sweep (default chat template),
    so the text differs after the first divergence.
  * Standard SD: MT-Bench Q81-85 first turns (writing only), Sept 7-8 run.
Costs: compiled Voyager db08440, 64x64 array, 64 GB/s, 1024-token prefix, one layer
x32. One table for every method (research/fig2_sphinx_calibrated_20261103/runs).

    python research/method_comparison_20261112/make_figures.py
"""
from __future__ import annotations

import csv
import json
import sys
import textwrap
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from tools.dflash_tree_replay import accepted_drafts, best_first_tree, chain_tree  # noqa: E402

RUNS = ROOT/'research/fig2_sphinx_calibrated_20261103/runs'
TOPK = ROOT/'run_logs/dflash_topk_20261112/topk.pt'
EAGLE = ROOT/'run_logs/eagle3_search_20261103'
SD_ROUNDS = ROOT/'deliverables/sd_acceptance_20261013/data/rounds.csv'
CAP = 160
HELD = {c + d for c in range(81, 161, 10) for d in (1, 2)}   # 82, 83, 92, 93, ..., 152, 153
SD_K, SD_ROWS = 7, 8
EAGLE_SHAPE = 'N64_D7_K10'
DFLASH_ROWS = 64

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
DFLASH, EAGLE_C, SD, VERIFY = '#2a78d6', '#eb6834', '#1baf7a', '#b9b8b2'
PRECISIONS = (('bf16', 'BF16 target and drafter'), ('nf4', 'NF4/INT6 target and drafter (Sphinx)'))

plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.axisbelow': True, 'font.size': 10, 'axes.titlesize': 10.5,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'legend.frameon': False, 'lines.linewidth': 2,
    'lines.markersize': 6, 'hatch.color': SURFACE, 'hatch.linewidth': 1.5,
})


# ----------------------------------------------------------------------------- costs
def costs():
    c = {'target': defaultdict(dict), 'frontier': defaultdict(dict), 'carry': {}, 'dflash': {}, 'draft1b': {}}
    for d in sorted(RUNS.iterdir()):
        s = d/'summary.json'
        if not s.exists():
            continue
        js = json.loads(s.read_text())
        hw = js.get('hardware', {})
        if js.get('status') != 'complete' or float(hw.get('dram_bandwidth', 64.0)) != 64.0 \
                or js.get('probe_layers', 1) != 1 or js.get('precision') not in ('bf16', 'nf4') \
                or '_c1' in d.name or '_c2' in d.name:
            continue
        p, ms = js['precision'], js.get('extrapolated_full_model_ms', js.get('latency_ms'))
        kind = js['kind']
        if kind == 'target':
            c['target'][p][js['tokens']] = ms
        elif kind == 'eagle3_frontier':
            c['frontier'][p][js['tokens']] = ms
        elif kind == 'eagle3_carry':
            c['carry'][p] = ms
        elif kind == 'dflash_block':
            c['dflash'][p] = {'body': ms - js['lm_head_span_ms'], 'head': js['lm_head_span_ms']}
        elif kind == 'draft' and d.name.startswith('draft1b_') and js['tokens'] == 1:
            c['draft1b'][p] = ms
    return c


def target_ms(c, p, n):
    t = c['target'][p]
    if n in t:
        return t[n]
    lo, hi = max(k for k in t if k < n), min(k for k in t if k > n)
    return t[lo] + (t[hi] - t[lo])*(n - lo)/(hi - lo)


# ------------------------------------------------------------------------ acceptance
def truncate(lengths, cap=CAP):
    out, cum = [], 0
    for a in lengths:
        if cum >= cap:
            break
        out.append(min(a, cap - cum))
        cum += a
    return out


def dflash_rounds(rows):
    """Per-round committed tokens; rows=None -> official 12-slot argmax chain (13 rows)."""
    import torch
    recs = torch.load(TOPK, weights_only=True)['records']
    out = []
    for q, e in sorted(recs.items()):
        if e['split'] != 'heldout':
            continue
        block, tokens = e['h12'], e['tokens']
        ids_all, lp_all = block['ids'].tolist(), block['logprobs'].float().tolist()
        offset, lens = 0, []
        while offset < len(tokens):
            tree = chain_tree(12) if rows is None else best_first_tree(lp_all[offset], rows - 1)
            a = accepted_drafts(ids_all[offset], tree, tokens[offset + 1:])
            lens.append(1 + a)
            offset += 1 + a
        out.append(truncate(lens))
    assert {q for q, e in recs.items() if e['split'] == 'heldout'} == HELD
    return out


def eagle_rounds(stage, shape):
    d = json.loads((EAGLE/stage/f'{shape}.json').read_text())
    assert d['precision'] == 'bf16' and not d['oracle_replay'] and d['max_tokens'] >= CAP
    rule = 'typical' if d.get('typical') else 'greedy'
    return rule, [truncate([s['appended'] for s in r['steps']]) for r in d['records'] if r['question_id'] in HELD]


def eagle_all():
    shapes = {}
    for stage in ('typsweep_1', 'typsweep_2', 'typsweep_3', 'typsweep_greedy'):
        for f in sorted((EAGLE/stage).glob('N*_D*_K*.json')):
            rule, rounds = eagle_rounds(stage, f.stem)
            shapes[(rule, f.stem)] = rounds
    return shapes


def sd_rounds(cap=CAP, first_turn=True):
    by = defaultdict(list)
    with open(SD_ROUNDS) as f:
        for r in csv.DictReader(f):
            if r['model'] == 'llama1b' and r['variant'] == 'fixed' and (not first_turn or r['turn_index'] == '1'):
                by[(int(r['question_id']), r['turn_index'])].append(r)
    out = []
    for key in sorted(by):
        lens = [int(r['appended']) for r in sorted(by[key], key=lambda r: int(r['offset']))]
        out.append(truncate(lens, cap) if cap else lens)
    return out


def tpr(answers):
    return sum(map(sum, answers))/sum(map(len, answers))


def shape_of(name):
    n, d, k = name.split('_')[:3]
    return int(n[1:]), int(d[1:]), int(k[1:])


# ---------------------------------------------------------------------------- model
def build():
    c = costs()
    ar = {p: target_ms(c, p, 1) for p, _ in PRECISIONS}
    eagle = eagle_all()
    dflash_tree_n = (8, 10, 13, 16, 24, 32, 40, 50, 60, 64, 96, 128)
    dflash = {n: dflash_rounds(n) for n in dflash_tree_n}
    dflash['chain'] = dflash_rounds(None)

    def price(rows, parts_fn):
        out = {}
        for p, _ in PRECISIONS:
            parts = [('verify', target_ms(c, p, rows))] + parts_fn(p)
            out[p] = {'parts': parts, 'round': sum(ms for _, ms in parts)}
        return out

    def eagle_parts(d, k):
        return lambda p: [(f'{d} frontier passes (width {k})', d*c['frontier'][p][min(w for w in c['frontier'][p] if w >= k)]),
                          ('carry pass', c['carry'][p])]

    dflash_parts = lambda p: [('drafter layers', c['dflash'][p]['body']),  # noqa: E731
                              ('drafter lm_head + log-softmax', c['dflash'][p]['head'])]
    sd_parts = lambda p: [(f'{SD_K} x 1B draft passes', SD_K*c['draft1b'][p])]  # noqa: E731

    n, d, k = shape_of(EAGLE_SHAPE)
    sd_160, sd_512 = sd_rounds(), sd_rounds(cap=None, first_turn=False)
    methods = [
        dict(key='sd', label='Standard SD', detail=f'Llama-3.2-1B draft, k={SD_K}', rows=SD_ROWS, color=SD,
             hatch=None, rounds=sd_160, cost=price(SD_ROWS, sd_parts), lossless=True,
             ref_512=tpr(sd_512)),
        dict(key='dflash_chain', label='DFlash chain', detail='official, block 12', rows=13, color=DFLASH,
             hatch='//', rounds=dflash['chain'], cost=price(13, dflash_parts), lossless=True),
        dict(key='dflash_tree', label='DFlash + DDTree', detail=f'{DFLASH_ROWS} rows, 1 drafter pass',
             rows=DFLASH_ROWS, color=DFLASH, hatch=None, rounds=dflash[DFLASH_ROWS],
             cost=price(DFLASH_ROWS, dflash_parts), lossless=True),
        dict(key='eagle_greedy', label='EAGLE-3, greedy', detail=f'{n} rows, depth {d}, top-{k}', rows=n,
             color=EAGLE_C, hatch=None, rounds=eagle[('greedy', EAGLE_SHAPE)], cost=price(n, eagle_parts(d, k)),
             lossless=True),
        dict(key='eagle_typical', label='EAGLE-3, typical', detail=f'{n} rows, depth {d}, top-{k}; lossy',
             rows=n, color=EAGLE_C, hatch='xx', rounds=eagle[('typical', EAGLE_SHAPE)],
             cost=price(n, eagle_parts(d, k)), lossless=False),
    ]
    for m in methods:
        m['tpr'] = tpr(m['rounds'])
        for p, _ in PRECISIONS:
            cp = m['cost'][p]
            cp['tok_s'] = m['tpr']/cp['round']*1000
            cp['speedup'] = cp['tok_s']*ar[p]/1000
    curves = {
        'dflash_tree': [(r, tpr(dflash[r])) for r in dflash_tree_n],
        'eagle_greedy_d7': [(shape_of(s)[0], tpr(eagle[('greedy', s)])) for s in ('N32_D7_K6', 'N64_D7_K10')],
        'eagle_typical_d7': [(shape_of(s)[0], tpr(eagle[('typical', s)]))
                             for s in ('N16_D7_K4', 'N32_D7_K6', 'N64_D7_K10', 'N96_D7_K10')],
        'eagle_greedy_d5': [(shape_of(s)[0], tpr(eagle[('greedy', s)])) for s in ('N16_D5_K4', 'N32_D5_K10', 'N64_D5_K10')],
        'eagle_typical_d5': [(shape_of(s)[0], tpr(eagle[('typical', s)])) for s in ('N16_D5_K4', 'N32_D5_K10', 'N64_D5_K10')],
    }
    return c, ar, methods, curves


# -------------------------------------------------------------------------- figures
FOOTER = ('Llama-3.1-8B-Instruct. Acceptance: first 160 output tokens per answer, measured with BF16 models, reused for NF4. '
          'DFlash: oracle replay, 16 held-out MT-Bench first turns. EAGLE-3: live A100 run, same 16 questions '
          '(default chat template). Standard SD: MT-Bench Q81-85 first turns (writing), quantized target. '
          'Costs: Voyager db08440, 64x64 array, 64 GB/s, 1024-token prefix.')


def finish(fig, title, bottom=0.12):
    fig.suptitle(title, x=0.01, ha='left', fontweight='bold', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, bottom, 1, 0.95))
    text = textwrap.fill(FOOTER, width=int(fig.get_figwidth()*16.5))
    fig.text(0.01, 0.01, text, fontsize=7.5, color=INK2, ha='left', va='bottom', linespacing=1.4)
    return fig


def fig_acceptance_vs_rows(methods, curves):
    fig, ax = plt.subplots(figsize=(10.5, 5.0))
    by = {m['key']: m for m in methods}

    def line(pts, **kw):
        ax.plot([x for x, _ in pts], [y for _, y in pts], **kw)

    line(curves['dflash_tree'], color=DFLASH, marker='o', label='DFlash + DDTree (greedy)')
    line(curves['eagle_greedy_d7'], color=EAGLE_C, marker='s', label='EAGLE-3 greedy, depth 7')
    line(curves['eagle_typical_d7'], color=EAGLE_C, marker='s', ls=(0, (4, 2)), mfc=SURFACE, mew=2,
         label='EAGLE-3 typical, depth 7 (lossy)')
    ch, sd = by['dflash_chain'], by['sd']
    ax.plot([ch['rows']], [ch['tpr']], marker='o', ms=9, mfc=SURFACE, mec=DFLASH, mew=2, ls='none',
            label='DFlash chain (official)', zorder=5)
    ax.plot([sd['rows']], [sd['tpr']], marker='D', ms=8, color=SD, mec=SURFACE, mew=1.5, ls='none',
            label=f'Standard SD, 1B draft, k={SD_K}', zorder=5)
    ax.plot([sd['rows']], [sd['ref_512']], marker='D', ms=8, mfc=SURFACE, mec=SD, mew=1.5, ls='none', zorder=5)
    ax.annotate(f"Std SD with 512-token, two-turn answers: {sd['ref_512']:.2f}\n(not comparable: longer answers repeat more)",
                (sd['rows'], sd['ref_512']), xytext=(3, 7.2), color=INK2, fontsize=8.5,
                arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
    labels = [(sd['rows'], sd['tpr'], f"Std SD {sd['tpr']:.2f}", (8, -2), 'left'),
              (ch['rows'], ch['tpr'], f"DFlash chain {ch['tpr']:.2f}", (8, -6), 'left'),
              (64, by['dflash_tree']['tpr'], f"{by['dflash_tree']['tpr']:.2f}", (0, -14), 'center'),
              (64, by['eagle_greedy']['tpr'], f"{by['eagle_greedy']['tpr']:.2f}", (14, 0), 'left'),
              (64, by['eagle_typical']['tpr'], f"{by['eagle_typical']['tpr']:.2f}", (-8, 9), 'right')]
    for x, y, text, off, ha in labels:
        ax.annotate(text, (x, y), xytext=off, textcoords='offset points', ha=ha, va='center', color=INK, fontsize=8.5)
    ax.axvline(64, color=INK2, lw=1, ls=(0, (3, 3)), zorder=0.5)
    ax.text(65, 3.45, 'headline configs\nat 64 rows', color=INK2, fontsize=8, va='bottom')
    ax.set_xlim(0, 132); ax.set_ylim(3.3, 7.8)
    ax.set_xlabel('verify rows N (tokens the target checks per round, incl. the root)')
    ax.set_ylabel('output tokens per round')
    ax.legend(loc='lower right', fontsize=8.5, ncol=1)
    return finish(fig, 'Acceptance: output tokens committed per target pass', bottom=0.13)


def fig_length_distribution(methods):
    fig, axes = plt.subplots(1, len(methods), figsize=(12.5, 3.9), sharey=True)
    for ax, m in zip(axes, methods):
        lens = [a for ans in m['rounds'] for a in ans]
        cnt = Counter(lens)
        xs = range(1, max(lens) + 1)
        ys = [100*cnt[x]/len(lens) for x in xs]
        ax.bar(xs, ys, color=m['color'], hatch=m['hatch'], width=0.8, edgecolor=SURFACE, linewidth=1)
        ax.axvline(m['tpr'], color=INK, lw=1.2, ls=(0, (3, 2)))
        ax.set_title(f"{m['label']}\n{m['detail']}\nmean {m['tpr']:.2f} (dashed), {len(lens)} rounds",
                     fontsize=9, loc='left')
        ax.set_xlabel('tokens committed in a round')
        ax.set_xticks([x for x in xs if x == 1 or x % 2 == 0])
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('% of rounds')
    axes[0].set_ylim(0, 52)
    return finish(fig, 'Acceptance: how many tokens each round commits (1 = only the target\'s own token)',
                  bottom=0.13)


def fig_verify_cost(c, methods):
    fig, ax = plt.subplots(figsize=(10.5, 4.6))
    for p, label, color in (('bf16', 'BF16', INK2), ('nf4', 'NF4/INT6 (Sphinx)', DFLASH)):
        ns = sorted(n for n in c['target'][p] if n <= 128)
        ax.plot(ns, [c['target'][p][n] for n in ns], marker='o', color=color, label=f'{label} target')
        ax.annotate(f'{label}', (ns[-1], c['target'][p][ns[-1]]), xytext=(6, 0), textcoords='offset points',
                    va='center', color=INK, fontsize=9)
    t = c['target']['nf4']
    ax.annotate(f"NF4: 1 row {t[1]:.0f} ms -> 2 rows {t[2]:.0f} ms\n(1 row runs on the vector unit, 2+ rows on the matrix unit;\n"
                f"the modeled matrix-unit weight-load rate is still an open question)",
                (2, t[2]), xytext=(14, 30), color=INK, fontsize=8.5, arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
    ax.annotate(f"64 -> 96 rows: +{t[96]-t[64]:.0f} ms (NF4)\ncompute-bound past ~64", (96, t[96]), xytext=(100, 150),
                color=INK, fontsize=8.5, arrowprops=dict(arrowstyle='->', color=INK2, lw=1))
    for rows, name in ((SD_ROWS, 'Std SD'), (13, 'DFlash chain'), (64, 'trees')):
        ax.axvline(rows, color=INK2, lw=1, ls=(0, (2, 3)), zorder=0.5)
        ax.text(rows + 1, 395, name, color=INK2, fontsize=8, rotation=90, va='top')
    ax.set_xlim(0, 140); ax.set_ylim(0, 420)
    ax.set_xlabel('verify rows N'); ax.set_ylabel('target pass, ms (1 layer compiled, x32)')
    return finish(fig, 'Cost: one target verification pass vs. rows checked', bottom=0.13)


def fig_round_breakdown(methods, ar):
    rows = [('Plain decoding', None)] + [(f"{m['label']}\n{m['detail']}", m) for m in methods if m['key'] != 'eagle_typical']
    rows = rows[::-1]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), sharex=True, sharey=True)
    for ax, (p, title) in zip(axes, PRECISIONS):
        for i, (label, m) in enumerate(rows):
            parts = [('verify', ar[p])] if m is None else m['cost'][p]['parts']
            left = 0
            for j, (name, ms) in enumerate(parts):
                color, hatch = (VERIFY, None) if j == 0 else (m['color'], '..' if j == 2 else None)
                ax.barh(i, ms, left=left, color=color, hatch=hatch, height=0.62, edgecolor=SURFACE, linewidth=2)
                left += ms
            if m is None:
                text = f'{left:.1f} ms, 1 token'
            else:
                short = {'drafter layers': 'layers', 'drafter lm_head + log-softmax': 'lm_head',
                         'carry pass': 'carry'}
                draft = ' + '.join(f"{ms:.1f} {short.get(n, 'frontier' if 'frontier' in n else n)}"
                                   for n, ms in parts[1:])
                if m['key'] == 'sd':
                    draft = f"{parts[1][1]:.1f} draft ({SD_K} x {parts[1][1]/SD_K:.1f})"
                tpr_txt = (f"{m['tpr']:.2f} greedy / {next(x for x in methods if x['key'] == 'eagle_typical')['tpr']:.2f} typical"
                           if m['key'] == 'eagle_greedy' else f"{m['tpr']:.2f}")
                text = f'{left:.1f} ms = {parts[0][1]:.1f} verify + {draft}\n{tpr_txt} tokens/round'
            ax.text(left + 5, i, text, va='center', color=INK, fontsize=7.8, linespacing=1.3)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=8.5)
        ax.set_xlim(0, 700); ax.grid(axis='y', visible=False)
        ax.set_title(title, loc='left')
        ax.set_xlabel('ms per round  (gray = target verify; color = drafting)')
    fig.text(0.5, 0.115, 'Drafting segments, left to right: Std SD = 7 one-token passes of the 1B draft. '
             'DFlash = drafter layers, then lm_head + log-softmax (dotted). '
             'EAGLE-3 = 7 frontier passes (width 10), then one carry pass (dotted).',
             ha='center', fontsize=8, color=INK2)
    return finish(fig, 'Cost: where one round goes (EAGLE-3 costs the same per round under greedy and typical)',
                  bottom=0.15)


def fig_speedup(methods, ar):
    order = ['dflash_tree', 'eagle_greedy', 'dflash_chain', 'sd', 'eagle_typical']
    by = {m['key']: m for m in methods}
    ys = {'dflash_tree': 5, 'eagle_greedy': 4, 'dflash_chain': 3, 'sd': 2, 'eagle_typical': 0.4}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharex=True, sharey=True)
    for ax, (p, title) in zip(axes, PRECISIONS):
        for key in order:
            m, y = by[key], ys[key]
            cp = m['cost'][p]
            ax.barh(y, cp['speedup'], color=m['color'], hatch=m['hatch'], height=0.62, edgecolor=SURFACE, linewidth=2)
            text, end = f"{cp['speedup']:.2f}x   {cp['tok_s']:.1f} tok/s", cp['speedup']
            if key == 'sd':
                s512 = m['ref_512']/cp['round']*1000*ar[p]/1000
                ax.plot([s512, s512], [y - 0.31, y + 0.31], color=SD, lw=2.5)
                text += f'\n(tick: {s512:.2f}x with 512-token, two-turn answers)'
                end = max(end, s512)
            ax.text(end + 0.06, y, text, va='center', color=INK, fontsize=9, linespacing=1.3)
        ax.axhline(1.2, color=GRID, lw=1.2)
        ax.text(0.05, 1.05, 'lossy: output differs from greedy decoding', color=INK2, fontsize=8, va='top')
        ax.axvline(1, color=INK2, lw=1, ls=(0, (3, 3)), zorder=0.5)
        ax.text(1.05, 5.62, f'1x = plain decoding, {1000/ar[p]:.1f} tok/s', color=INK2, fontsize=8, va='center')
        ax.set_yticks([ys[k] for k in order], [f"{by[k]['label']}\n{by[k]['detail']}" for k in order], fontsize=8.5)
        ax.set_ylim(-0.2, 5.85); ax.set_xlim(0, 5.6)
        ax.grid(axis='y', visible=False)
        ax.set_title(title, loc='left')
        ax.set_xlabel('speedup over plain decoding at the same precision')
    return finish(fig, 'Total speedup on Sphinx', bottom=0.12)


def write_numbers(methods, ar):
    with open(HERE/'numbers.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['method', 'config', 'verify_rows', 'answers', 'tokens', 'rounds', 'tokens_per_round', 'precision',
                    'verify_ms', 'draft_parts_ms', 'round_ms', 'tok_s', 'plain_tok_s', 'speedup'])
        for m in methods:
            toks, rnds = sum(map(sum, m['rounds'])), sum(map(len, m['rounds']))
            for p, _ in PRECISIONS:
                cp = m['cost'][p]
                w.writerow([m['label'], m['detail'], m['rows'], len(m['rounds']), toks, rnds, round(m['tpr'], 4), p,
                            round(cp['parts'][0][1], 3),
                            '; '.join(f'{n}={ms:.3f}' for n, ms in cp['parts'][1:]), round(cp['round'], 3),
                            round(cp['tok_s'], 3), round(1000/ar[p], 3), round(cp['speedup'], 4)])


def main():
    c, ar, methods, curves = build()
    figs = (('fig1_acceptance_vs_rows.png', fig_acceptance_vs_rows(methods, curves)),
            ('fig2_accept_length_distribution.png', fig_length_distribution(methods)),
            ('fig3_verify_cost_vs_rows.png', fig_verify_cost(c, methods)),
            ('fig4_round_cost_breakdown.png', fig_round_breakdown(methods, ar)),
            ('fig5_speedup.png', fig_speedup(methods, ar)))
    for name, fig in figs:
        fig.savefig(HERE/name, dpi=160)
        plt.close(fig)
        print('wrote', HERE/name)
    write_numbers(methods, ar)
    print('\ncurves:', json.dumps({k: [(x, round(y, 3)) for x, y in v] for k, v in curves.items()}))
    print('\nmethod | rows | answers | tokens/round | precision | verify | draft parts | round | tok/s | speedup')
    for m in methods:
        for p, _ in PRECISIONS:
            cp = m['cost'][p]
            print(f"{m['label']:17s} {m['rows']:3d} {len(m['rounds']):3d} {m['tpr']:.3f} {p:4s} {cp['parts'][0][1]:8.2f} "
                  f"{[round(ms, 2) for _, ms in cp['parts'][1:]]} {cp['round']:8.2f} {cp['tok_s']:6.2f} {cp['speedup']:.3f}")
    print('std SD 512-token two-turn tokens/round:', round(methods[0]['ref_512'], 3))


if __name__ == '__main__':
    main()
