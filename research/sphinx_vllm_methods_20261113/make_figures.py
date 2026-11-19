"""DFlash (chain, DDTree) and EAGLE-3 (greedy, typical) on Sphinx at seven hardware /
quantization bases, plus the vLLM GPU sweep.  Reads saved artifacts only.

Sphinx (compiled Voyager db08440 costs, 64x64 array, 1024-token prefix):
  * acceptance, 16 held-out MT-Bench first turns (qid x2, x3), <=160 tokens:
      DFlash block 13 chain / DDTree     research/dflash_ddtree_opt_20261112/{,nf4_acceptance/}policies.json
      EAGLE-3 greedy, 6 shapes           run_logs/eagle3_matched_heldout16{,_sphinx_20261113} (oracle, user-only)
      EAGLE-3 typical, 2 shapes          run_logs/eagle3_search_20261103/typsweep_* (live BF16, EAGLE system
                                         prompt), first 160 tokens of the same 16 questions
    NF4 bases use NF4/INT6 acceptance: measured for DFlash and EAGLE-3 greedy; for EAGLE-3 typical the
    BF16 value is scaled by the NF4/BF16 ratio measured live on 16 other questions (x7, x8; typval_*),
    so those points are estimates.  INT8 bases reuse BF16 acceptance.
  * cost per round = target(N) + drafting.  DFlash: one drafter pass (layers + lm_head/log-softmax).
    EAGLE-3: depth x frontier(width) + carry; a width without its own compile uses the next compiled
    width (<= 0.5% of a round at 64 GB/s).
  * each method's shape is the fastest of its candidates on these 16 prompts (in-sample, all methods).

vLLM: run_logs/vllm/sweep_20261113-101823 (RTX PRO 6000, vLLM 0.33.0, 5 MT-Bench q x 256 tokens, greedy).

    python research/sphinx_vllm_methods_20261113/make_figures.py
"""
from __future__ import annotations

import ast
import csv
import importlib.util
import json
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
OPTDIR = ROOT/'research/dflash_ddtree_opt_20261112'
FIG2 = ROOT/'research/fig2_sphinx_calibrated_20261103'
EAGLE_LOGS = ROOT/'run_logs/eagle3_search_20261103'
VLLM = ROOT/'run_logs/vllm/sweep_20261113-101823'
HELD = {c + d for c in range(81, 161, 10) for d in (1, 2)}
OTHER16 = {c + d for c in range(81, 161, 10) for d in (6, 7)}      # x7, x8: the NF4 typical control
CAP = 160


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


OPT = module(OPTDIR/'summarize.py', 'opt_summarize')
from tools.dflash_tree_policies import load_costs  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
BLUE, ORANGE, AQUA, VERIFY = '#2a78d6', '#eb6834', '#1baf7a', '#b9b8b2'
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.axisbelow': True, 'font.size': 10, 'axes.titlesize': 10.5,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'legend.frameon': False, 'lines.linewidth': 2,
    'hatch.color': SURFACE, 'hatch.linewidth': 1.5,
})

BASES = [(64.0, 'bf16'), (32.0, 'bf16'), (64.0, 'int8'), (32.0, 'int8'), (64.0, 'nf4'), (32.0, 'nf4'),
         (64.0, 'nf4_feed2')]
BASIS_LABEL = {(64.0, 'bf16'): 'BF16, 64 GB/s', (32.0, 'bf16'): 'BF16, 32 GB/s', (64.0, 'int8'): 'INT8, 64 GB/s',
               (32.0, 'int8'): 'INT8, 32 GB/s', (64.0, 'nf4'): 'NF4, 64 GB/s', (32.0, 'nf4'): 'NF4, 32 GB/s',
               (64.0, 'nf4_feed2'): 'NF4, 64 GB/s, 2x feed*'}
METHODS = [('chain', 'DFlash chain', BLUE, '//'), ('ddtree', 'DFlash + DDTree', BLUE, None),
           ('greedy', 'EAGLE-3 greedy', ORANGE, None), ('typical', 'EAGLE-3 typical (lossy)', ORANGE, 'xx')]


def acc_of(basis):
    return 'nf4' if basis[1].startswith('nf4') else 'bf16'


# ---------------------------------------------------------------------- acceptance
def truncated_tpr(path, qids):
    d = json.loads(path.read_text())
    tok = rnd = 0
    for r in d['records']:
        if r['question_id'] not in qids:
            continue
        cum = 0
        for s in r['steps']:
            if cum >= CAP:
                break
            cum += s['appended']
            rnd += 1
        tok += min(cum, CAP)
    return tok/rnd


def acceptance():
    pol = {'bf16': json.loads((OPTDIR/'policies.json').read_text()),
           'nf4': json.loads((OPTDIR/'nf4_acceptance/policies.json').read_text())}
    out = {}
    for acc, data in pol.items():
        rows = {a['rows']: a['heldout16_tokens_per_round'] for a in data['acceptance']
                if a['horizon'] == 12 and a['rule'] == 'ddtree'}
        chain = next(a for a in data['acceptance'] if a['horizon'] == 12 and a['rule'] == 'chain')
        out[(acc, 'chain')] = [{'label': 'block 13 chain', 'rows': chain['rows'],
                                'tpr': chain['heldout16_tokens_per_round']}]
        out[(acc, 'ddtree')] = [{'label': f'block 13, {n} rows', 'rows': n, 'tpr': t} for n, t in sorted(rows.items())]
        out[(acc, 'greedy')] = [{'label': f"d{c['depth']}/K{c['width']}, {c['rows']} rows", 'rows': c['rows'],
                                 'depth': c['depth'], 'width': c['width'], 'tpr': c['tokens_per_round']}
                                for c in OPT.eagle_matched(acc)]
    typ_shapes = {'N32_D7_K4': 'typsweep_3', 'N64_D7_K10': 'typsweep_1'}
    ratio = {}
    for shape in typ_shapes:
        bf = truncated_tpr(EAGLE_LOGS/'typval_typical'/f'{shape}.json', OTHER16)
        nf = truncated_tpr(EAGLE_LOGS/'typval_nf4_typical'/f'{shape}.json', OTHER16)
        ratio[shape] = nf/bf
    for acc in ('bf16', 'nf4'):
        out[(acc, 'typical')] = []
        for shape, stage in typ_shapes.items():
            n, d, k = (int(x[1:]) for x in shape.split('_'))
            t = truncated_tpr(EAGLE_LOGS/stage/f'{shape}.json', HELD)
            out[(acc, 'typical')].append({'label': f'd{d}/K{k}, {n} rows', 'rows': n, 'depth': d, 'width': k,
                                          'tpr': t*(ratio[shape] if acc == 'nf4' else 1.0),
                                          'estimated': acc == 'nf4', 'ratio': ratio[shape]})
    out['typical_greedy_live'] = truncated_tpr(EAGLE_LOGS/'typsweep_greedy'/'N64_D7_K10.json', HELD)
    return out


# ---------------------------------------------------------------------------- costs
def dflash_split(basis):
    bw, p = basis
    folder = {64.0: FIG2/'runs', 32.0: FIG2/'runs_bw32'}[bw]
    if p == 'nf4_feed2':
        folder, p = FIG2/'runs_feed2', 'nf4'
    js = json.loads((folder/f'dflash_block_{p}_b13_c5'/'summary.json').read_text())
    return [('drafter layers', js['latency_ms'] - js['lm_head_span_ms']), ('lm_head + log-softmax', js['lm_head_span_ms'])]


def price_all(acc_sets):
    costs, ecost = load_costs(), OPT.eagle_costs()
    priced = []
    for basis in BASES:
        tab, acc = costs[basis], acc_of(basis)
        ec = ecost.get(basis, {})
        for key, *_ in METHODS:
            for c in acc_sets[(acc, key)]:
                verify = tab['tn'].get(c['rows'])
                if verify is None:
                    continue
                note = 'estimated NF4 acceptance' if c.get('estimated') else ''
                if key in ('chain', 'ddtree'):
                    parts = dflash_split(basis)
                    assert abs(sum(ms for _, ms in parts) - tab['draft'][13]) < 1e-6
                else:
                    widths = sorted(w for (kind, w) in ec if kind == 'frontier' and w >= c['width'])
                    if not widths or ('carry', 4) not in ec:
                        continue
                    w = widths[0]
                    if w != c['width']:
                        note = '; '.join(filter(None, [note, f'width-{c["width"]} step priced at width {w}']))
                    parts = [(f"{c['depth']} drafting steps", c['depth']*ec[('frontier', w)]), ('carry pass', ec[('carry', 4)])]
                rnd = verify + sum(ms for _, ms in parts)
                priced.append({'basis': basis, 'method': key, 'config': c['label'], 'rows': c['rows'], 'tpr': c['tpr'],
                               'acceptance': acc, 'verify': verify, 'parts': parts, 'round': rnd,
                               'tok_s': c['tpr']/rnd*1000, 'plain_ms': tab['t1'],
                               'speedup': c['tpr']*tab['t1']/rnd, 'note': note})
    best = {}
    for r in priced:
        k = (r['basis'], r['method'])
        if k not in best or r['speedup'] > best[k]['speedup']:
            best[k] = r
    for r in priced:
        r['chosen'] = best[(r['basis'], r['method'])] is r
    return priced, best, costs


# ---------------------------------------------------------------------------- figures
def footer(fig, text, y=0.01):
    fig.text(0.01, y, textwrap.fill(text, int(fig.get_figwidth()*16.5)), fontsize=7.5, color=INK2,
             ha='left', va='bottom', linespacing=1.4)


def fig_acceptance(acc):
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharey=True)
    for ax, (a, title) in zip(axes, (('bf16', 'BF16 target + drafter'), ('nf4', 'NF4/INT6 target + drafter (Sphinx)'))):
        est = '\u2248' if a == 'nf4' else ''          # NF4 typical acceptance is an estimate
        dd = acc[(a, 'ddtree')]
        ax.plot([c['rows'] for c in dd], [c['tpr'] for c in dd], color=BLUE, marker='o', ms=4, label='DFlash + DDTree')
        ch = acc[(a, 'chain')][0]
        ax.plot([ch['rows']], [ch['tpr']], marker='D', ms=8, mfc=SURFACE, mec=BLUE, mew=2, ls='none',
                label='DFlash chain (official)')
        gr = sorted(acc[(a, 'greedy')], key=lambda c: c['rows'])
        d5 = [c for c in gr if c['depth'] == 5]
        ax.plot([c['rows'] for c in d5], [c['tpr'] for c in d5], color=ORANGE, marker='s', ms=5,
                label='EAGLE-3 greedy, depth 5')
        d7 = [c for c in gr if c['depth'] == 7]
        for c in d7:
            ax.plot([c['rows']], [c['tpr']], color=ORANGE, marker='^', ms=9, ls='none', label='EAGLE-3 greedy, depth 7')
        ty = sorted(acc[(a, 'typical')], key=lambda c: c['rows'])
        ax.plot([c['rows'] for c in ty], [c['tpr'] for c in ty], color=ORANGE, marker='s', ms=7, mfc=SURFACE, mew=2,
                ls=(0, (4, 2)), label='EAGLE-3 typical, depth 7 (lossy)')
        # direct labels: above the marker, except the chain point, which sits under the tree curve
        for c in ty:
            ax.annotate(f"{est}{c['tpr']:.2f}", (c['rows'], c['tpr']), xytext=(0, 9), textcoords='offset points',
                        color=INK, fontsize=8.5, ha='center')
        for c in d7 + [dd[-1]]:
            ax.annotate(f"{c['tpr']:.2f}", (c['rows'], c['tpr']), xytext=(0, 9), textcoords='offset points',
                        color=INK, fontsize=8.5, ha='center')
        ax.annotate(f"{ch['tpr']:.2f}\n{ch['rows']} rows", (ch['rows'], ch['tpr']), xytext=(0, -11),
                    textcoords='offset points', color=INK, fontsize=8.5, ha='center', va='top', linespacing=1.25)
        # x: doublings only, so equal steps on the axis are equal factors in rows
        ax.set_xscale('log', base=2)
        ax.set_xlim(3.4, 152)
        ax.set_xticks([4, 8, 16, 32, 64, 128], ['4', '8', '16', '32', '64', '128'])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        # y: whole tokens labelled, half tokens as a fainter grid
        ax.set_ylim(2.5, 7.25)
        ax.set_yticks(range(3, 8))
        ax.set_yticks([2.5 + i for i in range(5)], minor=True)
        ax.grid(which='minor', axis='y', color=GRID, linewidth=0.5, alpha=0.6)
        ax.tick_params(which='both', length=0, labelleft=True)
        ax.set_xlabel('rows verified per step, N (each tick doubles)')
        ax.set_title(title, loc='left')
    axes[0].set_ylabel('accepted tokens per step\n(including the target\'s own token)')
    axes[0].legend(fontsize=8.5, loc='upper left', borderaxespad=0.2)
    fig.suptitle('Accepted tokens per verification step', x=0.01, ha='left', fontweight='bold', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.1, 1, 0.95), w_pad=2.5)
    footer(fig, 'Llama-3.1-8B-Instruct, 16 held-out MT-Bench first turns, first 160 tokens. DFlash and EAGLE-3 greedy: '
                'oracle replay, user-only prompt, each precision scored against its own greedy output. EAGLE-3 typical '
                '(T=0.7, eps=0.09, alpha=0.3): live A100 run with EAGLE\'s system prompt; its same-run greedy control at '
                f'64 rows, depth 7 is {acc["typical_greedy_live"]:.2f}. \u2248 = estimate: NF4 typical is the BF16 value '
                'x the NF4/BF16 typical ratio measured live on 16 other questions (x7, x8).')
    return fig


def fig_cost(best, costs):
    fig, axes = plt.subplots(4, 2, figsize=(13.5, 14.5))
    for ax, basis in zip(axes.flat, BASES):
        rows = [('Plain decoding', None)] + [(f"{lab}\n{best[(basis, k)]['config']}" if (basis, k) in best else lab,
                                              best.get((basis, k))) for k, lab, *_ in METHODS]
        rows = rows[::-1]
        for i, (label, r) in enumerate(rows):
            if r is None and label != 'Plain decoding':
                ax.text(2, i, 'not priced (no compiled target below 16 rows)', va='center', color=INK2, fontsize=8)
                continue
            if r is None:
                ax.barh(i, costs[basis]['t1'], color=VERIFY, height=0.62, edgecolor=SURFACE, linewidth=2)
                ax.text(costs[basis]['t1']*1.02, i, f"{costs[basis]['t1']:.1f} ms, 1 token", va='center', fontsize=7.8,
                        color=INK)
                continue
            m = next(x for x in METHODS if x[0] == r['method'])
            left = r['verify']
            ax.barh(i, left, color=VERIFY, height=0.62, edgecolor=SURFACE, linewidth=2)
            for j, (_, ms) in enumerate(r['parts']):
                ax.barh(i, ms, left=left, color=m[2], hatch=m[3] if j == 0 else '..', height=0.62, edgecolor=SURFACE,
                        linewidth=2)
                left += ms
            draft = ' + '.join(f'{ms:.1f}' for _, ms in r['parts'])
            ax.text(left*1.02, i, f"{left:.0f} ms = {r['verify']:.0f} + {draft}\n{r['tpr']:.2f} tok/step",
                    va='center', fontsize=7.6, color=INK, linespacing=1.25)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=7.8)
        ax.set_xlim(0, max(r['round'] for (b, _), r in best.items() if b == basis)*1.75)
        ax.grid(axis='y', visible=False)
        ax.set_title(BASIS_LABEL[basis], loc='left')
        ax.set_xlabel('ms per step')
    ax = axes.flat[-1]
    ax.axis('off')
    ax.text(0, 0.95, textwrap.fill(
        'Bars: gray = target verification of N rows. Colored = drafting. DFlash: drafter layers, then lm_head + '
        'log-softmax (dotted). EAGLE-3: one drafting step per tree depth, then the carry pass (dotted). '
        'Each method is shown at its fastest shape on that basis; EAGLE-3 greedy and typical cost the same '
        'per step at the same shape.', 60), va='top', fontsize=8.5, color=INK2, linespacing=1.4)
    fig.suptitle('Cost per verification step, by part', x=0.01, ha='left', fontweight='bold', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    footer(fig, 'Compiled Voyager db08440, 64x64 array, 128-lane vector unit, 2 MiB scratchpad, 1024-token prefix, one '
                'target layer x32, complete drafters. *2x feed = hypothetical 2 rows/cycle array fill + 256 B bank port '
                '(env-gated compiler patch, not RTL-calibrated). Controller, tree building and KV gather not costed.')
    return fig


def fig_speedup(best):
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 8.6), sharex=True)
    width = 0.2
    for ax, field, ylabel in ((axes[0], 'speedup', 'speedup vs plain decoding\n(same precision and bandwidth)'),
                              (axes[1], 'tok_s', 'output tokens / s')):
        for j, (key, label, color, hatch) in enumerate(METHODS):
            for i, basis in enumerate(BASES):
                r = best.get((basis, key))
                if not r:
                    continue
                x = i + (j - 1.5)*width
                ax.bar(x, r[field], width*0.92, color=color, hatch=hatch, edgecolor=SURFACE, linewidth=1.5,
                       label=label if i == 0 else None)
                est = '\u2248' if 'estimated' in r['note'] else ''
                ax.text(x, r[field], f"{est}{r[field]:.2f}" if field == 'speedup' else f"{est}{r[field]:.1f}",
                        ha='center', va='bottom', fontsize=7, color=INK)
        ax.set_ylabel(ylabel)
        ax.grid(axis='x', visible=False)
        ax.set_ylim(0, max(r[field] for r in best.values())*1.22)
    for i, basis in enumerate(BASES):
        plain = 1000/next(r for (b, _), r in best.items() if b == basis)['plain_ms']
        axes[1].plot([i - 0.42, i + 0.42], [plain, plain], color=INK2, lw=1.2, ls=(0, (3, 2)))
        axes[1].text(i + 0.42, plain, f' plain\n {plain:.1f}', fontsize=6.8, color=INK2, va='center')
    axes[0].axhline(1, color=INK2, lw=1, ls=(0, (3, 3)))
    axes[1].set_xticks(range(len(BASES)), [BASIS_LABEL[b].replace(', ', '\n', 1) for b in BASES])
    axes[0].legend(fontsize=8.5, ncol=4, loc='upper center')
    fig.suptitle('Total speedup and throughput on Sphinx, by hardware / quantization basis', x=0.01, ha='left',
                 fontweight='bold', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    footer(fig, 'Each method at its fastest shape on that basis (16 held-out prompts, in-sample for every method). '
                'NF4 bases use NF4/INT6 acceptance (\u2248 = EAGLE-3 typical, estimated); INT8 bases reuse BF16 acceptance. '
                'Typical acceptance is lossy and unjudged. INT8 at 32 GB/s: no compiled target below 16 rows, so no '
                'chain. *2x feed is hypothetical hardware.')
    return fig


# ---------------------------------------------------------------------------- vLLM
VLLM_PREC = ['bf16', 'fp8', 'int8', 'nvfp4']
VLLM_LABEL = {'bf16': 'BF16', 'fp8': 'FP8 W8A8', 'int8': 'INT8 W8A8\n(Triton kernels)', 'nvfp4': 'NVFP4'}
VLLM_ALGO = [('baseline', 'plain decoding', VERIFY, None), ('eagle3', 'EAGLE-3, k=5', ORANGE, None),
             ('dflash', 'DFlash, k=9', BLUE, None), ('sd', 'Std SD, Llama-3.2-1B, k=5', AQUA, None)]


def vllm_load():
    rows = {}
    with open(VLLM/'summary.csv') as f:
        for r in csv.DictReader(f):
            rows[(r['precision'], r['algo'])] = r
    pos = {}
    for (p, a) in rows:
        if a == 'baseline':
            continue
        d = json.loads((VLLM/f'{p}_{a}.json').read_text())
        v = d['acceptance_per_position']
        pos[(p, a)] = ast.literal_eval(v) if isinstance(v, str) else v
    return rows, pos


def fig_vllm_speed(rows):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    width = 0.2
    for ax, field, ylabel in ((axes[0], 'decode_tok_s', 'decode tokens / s (batch 1)'),
                              (axes[1], 'speedup', 'speedup vs plain decoding (same precision)')):
        algos = VLLM_ALGO if field == 'decode_tok_s' else VLLM_ALGO[1:]
        off = (len(algos) - 1)/2
        for j, (a, label, color, _) in enumerate(algos):
            for i, p in enumerate(VLLM_PREC):
                v = float(rows[(p, a)][field])
                x = i + (j - off)*width
                ax.bar(x, v, width*0.92, color=color, edgecolor=SURFACE, linewidth=1.5, label=label if i == 0 else None)
                ax.text(x, v, f'{v:.0f}' if field == 'decode_tok_s' else f'{v:.2f}', ha='center', va='bottom',
                        fontsize=7.2, color=INK)
        ax.set_xticks(range(len(VLLM_PREC)), [VLLM_LABEL[p] for p in VLLM_PREC])
        ax.set_ylabel(ylabel)
        ax.grid(axis='x', visible=False)
        top = max(float(rows[(p, a)][field]) for p in VLLM_PREC for a, *_ in algos)
        ax.set_ylim(0, top*1.3)
        ax.legend(fontsize=8, loc='upper right' if field == 'speedup' else 'upper left',
                  ncol=1 if field == 'decode_tok_s' else 3)
    axes[1].axhline(1, color=INK2, lw=1, ls=(0, (3, 3)))
    fig.suptitle('vLLM on a GPU: decode throughput and speedup by target precision', x=0.01, ha='left',
                 fontweight='bold', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    footer(fig, 'Measured, not modeled: vLLM 0.33.0 on one NVIDIA RTX PRO 6000 (Blackwell, SM120), Llama-3.1-8B-Instruct, '
                '5 MT-Bench questions x 256 tokens, greedy, batch 1. Targets: RedHatAI FP8, W8A8 INT8 and NVFP4 '
                'checkpoints; all drafters BF16. INT8 runs use the Triton linear backend (CUTLASS INT8 refuses SM120), '
                'which also slows the BF16 drafters, so INT8 SD is confounded. vLLM drafts chains only (no trees). '
                'Greedy speculation was not bit-identical to greedy plain decoding (0-2 of 5 answers).')
    return fig


def fig_vllm_acceptance(rows, pos):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.9))
    ax = axes[0]
    width = 0.25
    for j, (a, label, color, _) in enumerate(VLLM_ALGO[1:]):
        for i, p in enumerate(VLLM_PREC):
            v = float(rows[(p, a)]['tokens_per_step'])
            x = i + (j - 1)*width
            ax.bar(x, v, width*0.92, color=color, edgecolor=SURFACE, linewidth=1.5, label=label if i == 0 else None)
            ax.text(x, v, f'{v:.2f}', ha='center', va='bottom', fontsize=7.2, color=INK)
    ax.set_xticks(range(len(VLLM_PREC)), [VLLM_LABEL[p] for p in VLLM_PREC])
    ax.set_ylabel('accepted tokens per step (incl. bonus)')
    ax.set_title('Tokens per verification step', loc='left')
    ax.grid(axis='x', visible=False)
    ax.set_ylim(0, 4.7)
    ax.legend(fontsize=8, loc='upper center', ncol=3)
    ax = axes[1]
    for a, label, color, _ in VLLM_ALGO[1:]:
        for p, ls in (('bf16', '-'), ('nvfp4', (0, (4, 2)))):
            v = pos[(p, a)]
            ax.plot(range(1, len(v) + 1), v, color=color, ls=ls, marker='o', ms=4,
                    label=f"{label.split(',')[0]}, {VLLM_LABEL[p].splitlines()[0]}")
    ax.set_xlabel('draft position'); ax.set_ylabel('share of steps that accept this position')
    ax.set_title('Acceptance by draft position (BF16 solid, NVFP4 dashed)', loc='left')
    ax.set_ylim(0, 1); ax.set_xticks(range(1, 10))
    ax.legend(fontsize=7.5, ncol=2, loc='upper right')
    fig.suptitle('vLLM on a GPU: acceptance by method and target precision', x=0.01, ha='left',
                 fontweight='bold', color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    footer(fig, 'Same runs as the throughput figure. Tokens per step = vLLM mean acceptance length (accepted drafts + '
                'the target\'s own token). EAGLE-3 and DFlash read the target\'s hidden states, so they change with '
                'target precision; the SD draft is an independent BF16 model.')
    return fig


# ---------------------------------------------------------------------------- main
def main():
    acc = acceptance()
    priced, best, costs = price_all(acc)
    with open(HERE/'sphinx_numbers.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['basis', 'method', 'config', 'verify_rows', 'acceptance', 'tokens_per_step', 'verify_ms',
                    'draft_parts_ms', 'step_ms', 'tok_s', 'plain_ms', 'speedup', 'chosen', 'note'])
        for r in priced:
            w.writerow([BASIS_LABEL[r['basis']], dict((m[0], m[1]) for m in METHODS)[r['method']], r['config'], r['rows'],
                        r['acceptance'], round(r['tpr'], 4), round(r['verify'], 3),
                        '; '.join(f'{n}={ms:.3f}' for n, ms in r['parts']), round(r['round'], 3), round(r['tok_s'], 3),
                        round(r['plain_ms'], 3), round(r['speedup'], 4), r['chosen'], r['note']])
    rows, pos = vllm_load()
    for name, fig in (('fig1_accepted_tokens_per_step.png', fig_acceptance(acc)),
                      ('fig2_cost_per_step_by_part.png', fig_cost(best, costs)),
                      ('fig3_speedup_by_basis.png', fig_speedup(best)),
                      ('fig4_vllm_throughput_speedup.png', fig_vllm_speed(rows)),
                      ('fig5_vllm_acceptance.png', fig_vllm_acceptance(rows, pos))):
        fig.savefig(HERE/name, dpi=160)
        plt.close(fig)
        print('wrote', HERE/name)
    print('\ntypical NF4/BF16 ratio (x7, x8):', {c['label']: round(c['ratio'], 3) for c in acc[('nf4', 'typical')]})
    print('typical same-run greedy, 64 rows d7:', round(acc['typical_greedy_live'], 3))
    print('\nbasis                     method     config                 tok/step  step ms   tok/s  speedup  note')
    for basis in BASES:
        for key, *_ in METHODS:
            r = best.get((basis, key))
            if r:
                print(f"{BASIS_LABEL[basis]:25s} {key:8s} {r['config']:22s} {r['tpr']:6.3f} {r['round']:8.1f} "
                      f"{r['tok_s']:7.2f} {r['speedup']:6.3f}  {r['note']}")


if __name__ == '__main__':
    main()
