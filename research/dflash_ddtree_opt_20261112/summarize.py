"""Tables + figures for the DFlash + DDTree optimisation (reads policies.json from
tools/dflash_tree_policies.py and the EAGLE-3 reference rows from the cost sweep)."""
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
PRICING = HERE.parent/'dflash_cost_sweep_20261112/dflash_pricing.csv'
MATCHED = HERE.parent/'dflash_tree_replay_20261112/matched.json'

SURFACE, INK, INK2, GRID = '#fcfcfb', '#0b0b0b', '#52514e', '#e4e3df'
SERIES = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
EAGLE = '#eb6834'
plt.rcParams.update({
    'figure.facecolor': SURFACE, 'axes.facecolor': SURFACE, 'savefig.facecolor': SURFACE,
    'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2, 'ytick.color': INK2,
    'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
    'axes.spines.right': False, 'axes.axisbelow': True, 'font.size': 10, 'axes.titlesize': 10.5,
    'axes.titleweight': 'bold', 'axes.titlecolor': INK, 'legend.frameon': False, 'lines.linewidth': 2,
})
RULE_LABEL = {'chain': 'chain (official)', 'ddtree': 'DDTree', 'cal': 'calibrated DDTree',
              'static': 'static tree', 'adaptive': 'calibrated + per-round size'}
BASIS_LABEL = {(64.0, 'bf16'): 'BF16, 64 GB/s', (64.0, 'nf4'): 'NF4, 64 GB/s', (64.0, 'int8'): 'INT8, 64 GB/s',
               (32.0, 'bf16'): 'BF16, 32 GB/s', (32.0, 'nf4'): 'NF4, 32 GB/s', (32.0, 'int8'): 'INT8, 32 GB/s',
               (64.0, 'nf4_feed2'): 'NF4, 64 GB/s, 2x feed*'}
FEED2 = HERE.parent/'fig2_sphinx_calibrated_20261103/runs_feed2'


def load(path):
    return json.loads(Path(path).read_text())


NF4_DIR = HERE/'nf4_acceptance'
NF4_PRECISIONS = ('nf4', 'nf4_feed2')


def merge_nf4(data, nf4):
    """NF4 bases take acceptance measured with the quantized target + drafter (nf4); the rest keep
    BF16 acceptance (INT8 still borrows it). Every entry is tagged with its acceptance source."""
    out = dict(data)
    for key in ('cv', 'adaptive', 'curves'):
        keep = [dict(e, acceptance='bf16') for e in data[key] if e['precision'] not in NF4_PRECISIONS]
        mine = [dict(e, acceptance='nf4') for e in nf4[key] if e['precision'] in NF4_PRECISIONS]
        out[key] = keep + mine
    return out


EAGLE_RUNS = {'bf16': ROOT/'run_logs/eagle3_matched_heldout16_20261112',
              'nf4': ROOT/'run_logs/eagle3_matched_heldout16_sphinx_20261113'}


def eagle_matched(acceptance):
    """EAGLE-3 oracle acceptance on the same 16 held-out prompts (user-only template, <=160
    tokens) at BF16 or Sphinx NF4/INT6 (`sphinx_mixed`), every shape in the run folder."""
    out = []
    for path in sorted(EAGLE_RUNS[acceptance].glob('N*_D*_K*.json')):
        data = json.loads(path.read_text())
        if data.get('status') != 'complete' or data.get('prompt_format') != 'user_only':
            continue
        cfg = data['config']
        tokens = sum(len(r['tokens']) for r in data['records'])
        rounds = sum(len(r['steps']) for r in data['records'])
        out.append({'label': f"EAGLE-3 d{cfg['depth']}/K{cfg['width']}, {cfg['nodes']} rows", 'rows': cfg['nodes'],
                    'depth': cfg['depth'], 'width': cfg['width'], 'tokens_per_round': tokens/rounds,
                    'acceptance': acceptance, 'precision_run': data['precision']})
    return out


def eagle_configs(acceptance='bf16'):
    """Matched-run shapes when available; else the 2026-11-12 sources (depth 5 from matched.json,
    depth 7 from the method-comparison run with the default chat template)."""
    if any(EAGLE_RUNS[acceptance].glob('N*_D*_K*.json')):
        return eagle_matched(acceptance)
    if acceptance != 'bf16':
        return []
    out = []
    for r in json.loads(MATCHED.read_text())['eagle3']:
        n, d, k = (int(x[1:]) for x in r['config'].split('_'))
        out.append({'label': f'EAGLE-3 d{d}/K{k}, {n} rows', 'rows': n, 'depth': d, 'width': k,
                    'tokens_per_round': r['tokens_per_round']})
    with open(PRICING) as f:
        for r in csv.DictReader(f):
            if r['method'].startswith('EAGLE-3 greedy') and r['precision'] == 'bf16' and r['bandwidth'] == '64.0':
                out.append({'label': 'EAGLE-3 d7/K10, 64 rows', 'rows': 64, 'depth': 7, 'width': 10,
                            'tokens_per_round': float(r['tokens_per_round'])})
    return out


def eagle_costs():
    """(bandwidth, precision) -> {('frontier', width) | ('carry', 4): ms}, incl. the 2x-feed basis."""
    sys.path.insert(0, str(ROOT))
    from tools.dflash_tree_policies import cost_sweep_module  # noqa: E402
    _, _, e = cost_sweep_module().load()
    out = {}
    for (bw, p, kind, width), ms in e.items():
        out.setdefault((bw, p), {})[(kind.split('_')[1], width)] = ms
    for name in ('eagle_frontier_nf4_w10', 'eagle_carry_nf4_w4'):
        f = FEED2/name/'summary.json'
        if f.exists() and json.loads(f.read_text()).get('status') == 'complete':
            kind, width = name.split('_')[1], int(name.split('_w')[1])
            out.setdefault((64.0, 'nf4_feed2'), {})[(kind, width)] = json.loads(f.read_text())['latency_ms']
    return out


def eagle_refs(nf4_acceptance=False):
    """Per basis: every EAGLE-3 configuration whose passes are compiled, and the best of them
    (held-out 16 prompts; the best is picked in-sample, which favours EAGLE-3). With
    nf4_acceptance, NF4 bases use EAGLE-3's measured NF4/INT6 acceptance when it exists."""
    sys.path.insert(0, str(ROOT))
    from tools.dflash_tree_policies import load_costs  # noqa: E402
    costs, ecost = load_costs(), eagle_costs()
    shapes = {'bf16': eagle_configs('bf16'), 'nf4': eagle_configs('nf4')}
    out = {}
    for basis, tab in costs.items():
        priced = []
        use = 'nf4' if nf4_acceptance and basis[1] in NF4_PRECISIONS and shapes['nf4'] else 'bf16'
        for c in shapes[use]:
            fr = ecost.get(basis, {}).get(('frontier', c['width']))
            ca = ecost.get(basis, {}).get(('carry', 4))
            t = tab['tn'].get(c['rows'])
            if fr is None or ca is None or t is None:
                continue
            rnd = t + c['depth']*fr + ca
            priced.append({**c, 'round_ms': rnd, 'tok_s': c['tokens_per_round']/rnd*1000,
                           'speedup': c['tokens_per_round']*tab['t1']/rnd})
        if priced:
            out[basis] = {'best': max(priced, key=lambda c: c['speedup']), 'all': priced}
    return out


def table(data):
    plain = {k: v['t1'] for k, v in data['meta']['costs'].items()}
    rows = []
    entries = data['cv'] + data['adaptive']
    for e in entries:
        key = f"{e['bandwidth']:g}_{e['precision']}"
        rows.append({'basis': BASIS_LABEL[(e['bandwidth'], e['precision'])], 'block': e['horizon'] + 1,
                     'acceptance': e.get('acceptance', 'bf16'),
                     'rule': e['rule'], 'rows': ('per round, mean %.1f' % e['mean_rows']) if e['rule'] == 'adaptive'
                     else '/'.join(map(str, sorted(set(e['rows_by_fold'])))),
                     'speedup': round(e['all80_speedup'], 3), 'heldout16_speedup': round(e['heldout16_speedup'], 3),
                     'tok_s': round(e['all80_tok_s'], 2), 'vs_bf16_plain': round(e['all80_vs_bf16_plain'], 3),
                     'plain_ms': round(plain[key], 3)})
    return rows


def best_by_basis(rows):
    best = {}
    for r in rows:
        if r['basis'] not in best or r['speedup'] > best[r['basis']]['speedup']:
            best[r['basis']] = r
    return best


def fig_acceptance(data, path):
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    horizons = data['meta']['horizons']
    for i, h in enumerate(horizons):
        pts = [a for a in data['acceptance'] if a['horizon'] == h and a['rule'] == 'ddtree']
        ax.plot([a['rows'] for a in pts], [a['all80_tokens_per_round'] for a in pts], marker='o', ms=4,
                color=SERIES[i], label=f'block {h + 1} (DDTree)')
        chain = next(a for a in data['acceptance'] if a['horizon'] == h and a['rule'] == 'chain')
        ax.plot([chain['rows']], [chain['all80_tokens_per_round']], marker='o', ms=8, mfc=SURFACE,
                mec=SERIES[i], mew=2, ls='none')
    ax.set_xscale('log', base=2)
    ax.set_xticks([4, 8, 16, 32, 64, 128], ['4', '8', '16', '32', '64', '128'])
    ax.set_xlabel('verify rows N (log scale)')
    ax.set_ylabel('tokens per round (80 prompts, out-of-fold)')
    ax.set_title('A. Acceptance by DFlash block size (hollow = official chain)')
    ax.legend(fontsize=8.5, loc='lower right')
    fig.text(0.01, 0.01, 'BF16 greedy replay vs saved references; block = root + draft slots; top-32 per slot.',
             fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_speedup(data, refs, path):
    bases = [(64.0, 'nf4'), (64.0, 'nf4_feed2'), (32.0, 'nf4'), (64.0, 'bf16'), (32.0, 'bf16'), (64.0, 'int8')]
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 7.4))
    horizons = data['meta']['horizons']
    for ax, (bw, p) in zip(axes.flat, bases):
        for i, h in enumerate(horizons):
            pts = [c for c in data['curves'] if c['bandwidth'] == bw and c['precision'] == p
                   and c['horizon'] == h and c['rule'] == 'ddtree']
            if pts:
                ax.plot([c['rows'] for c in pts], [c['all80_speedup'] for c in pts], marker='o', ms=3.5,
                        color=SERIES[i], label=f'block {h + 1}')
            ad = next((a for a in data['adaptive'] if a['bandwidth'] == bw and a['precision'] == p
                       and a['horizon'] == h), None)
            if ad:
                ax.plot([ad['mean_rows']], [ad['all80_speedup']], marker='*', ms=11, color=SERIES[i],
                        mec=SURFACE, ls='none')
        ref = refs.get((bw, p))
        if ref:
            b = ref['best']
            ax.axhline(b['speedup'], color=EAGLE, lw=1.2, ls='--')
            ax.text(4.2, b['speedup'], f" best EAGLE-3 ({b['label'][8:]}): {b['speedup']:.2f}x, 16 prompts",
                    color=INK2, fontsize=7.5, va='bottom')
        ax.set_xscale('log', base=2)
        ax.set_xticks([4, 8, 16, 32, 64, 128], ['4', '8', '16', '32', '64', '128'])
        ax.set_title(BASIS_LABEL[(bw, p)])
        ax.set_xlabel('verify rows N (log scale)')
        ax.set_ylabel('speedup vs plain decoding')
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, [f'DDTree, {l}' for l in labels], loc='lower center', ncol=len(labels), fontsize=8.5,
               bbox_to_anchor=(0.5, 0.03))
    fig.suptitle('B. DFlash + DDTree speedup on Sphinx (stars = per-round adaptive size at its mean rows)',
                 fontweight='bold', color=INK, fontsize=11)
    fig.text(0.01, 0.01, 'Compiled Voyager costs (db08440); 80 prompts, 5-fold out-of-fold; NF4/INT8 rows borrow '
             'BF16 acceptance. *2x feed = hypothetical 2 rows/cycle fill + 256 B bank port (env-gated compiler '
             'patch); INT8 drafter compiled at block 13 only.', fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_ladder(rows, refs, path):
    """Per basis: official chain -> DDTree block 13 (our first result) -> best found -> EAGLE-3 reference."""
    bases = [(64.0, 'nf4'), (64.0, 'nf4_feed2'), (32.0, 'nf4'), (64.0, 'bf16'), (32.0, 'bf16')]
    fig, ax = plt.subplots(figsize=(10.2, 4.6))
    width = 0.2
    steps = ['DFlash chain, block 13', 'DFlash + DDTree, block 13', 'DFlash + DDTree, best found',
             'best EAGLE-3 shape']
    colors = ['#b9b8b2', '#2a78d6', '#1baf7a', EAGLE]
    for j, (bw, p) in enumerate(bases):
        lab = BASIS_LABEL[(bw, p)]
        mine = [r for r in rows if r['basis'] == lab]
        chain = next(r for r in mine if r['rule'] == 'chain' and r['block'] == 13)
        dd13 = next(r for r in mine if r['rule'] == 'ddtree' and r['block'] == 13)
        best = max(mine, key=lambda r: r['speedup'])          # chosen on the 80-prompt CV score
        ref = refs.get((bw, p), {}).get('best', {}).get('speedup')
        vals = [chain['heldout16_speedup'], dd13['heldout16_speedup'], best['heldout16_speedup'], ref]
        for k, v in enumerate(vals):
            if v is None:
                continue
            x = j + (k - 1.5)*width
            ax.bar(x, v, width*0.92, color=colors[k], label=steps[k] if j == 0 else None)
            ax.text(x, v + 0.03, f'{v:.2f}', ha='center', va='bottom', fontsize=7.5, color=INK)
    ax.set_xticks(range(len(bases)), [BASIS_LABEL[b] for b in bases])
    ax.set_ylabel('speedup vs plain decoding (16 held-out prompts)')
    ax.set_title('C. Official DFlash chain -> best DFlash + DDTree -> best EAGLE-3, same 16 prompts')
    ax.legend(fontsize=8.5, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.1))
    ax.grid(axis='x', visible=False)
    fig.text(0.01, 0.01, 'NF4 groups: both at measured NF4/INT6 acceptance; BF16 groups at BF16. Same user-only prompts. '
             'EAGLE-3 shape picked in-sample. *2x feed is hypothetical.', fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def fig_nf4_acceptance(bf16, nf4, path):
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for i, h in enumerate([h for h in (9, 12) if h in nf4['meta']['horizons']]):
        for src, data, ls in (('BF16', bf16, '-'), ('NF4/INT6', nf4, '--')):
            pts = [a for a in data['acceptance'] if a['horizon'] == h and a['rule'] == 'ddtree']
            ax.plot([a['rows'] for a in pts], [a['all80_tokens_per_round'] for a in pts], ls=ls, marker='o', ms=3.5,
                    color=SERIES[i], label=f'block {h + 1}, {src} target + drafter')
    ax.set_xscale('log', base=2)
    ax.set_xticks([4, 8, 16, 32, 64, 128], ['4', '8', '16', '32', '64', '128'])
    ax.set_xlabel('verify rows N (log scale)')
    ax.set_ylabel('tokens per round (80 prompts, out-of-fold)')
    ax.set_title('D. DFlash + DDTree acceptance: BF16 vs Sphinx NF4/INT6')
    ax.legend(fontsize=8.5, loc='lower right')
    fig.text(0.01, 0.01, 'Each precision is scored against its own greedy target output (lossless for that model). '
             'Fake-quant, floating KV.', fontsize=8, color=INK2)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def write_table(rows, path):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r['basis'], -r['speedup'])))


def main():
    bf16 = load(HERE/'policies.json')
    nf4 = load(NF4_DIR/'policies.json') if (NF4_DIR/'policies.json').exists() else None
    data = merge_nf4(bf16, nf4) if nf4 else bf16
    refs_bf16 = eagle_refs()                                   # both methods at BF16 acceptance
    refs = eagle_refs(nf4_acceptance=bool(nf4))                # NF4 bases: EAGLE-3 NF4 acceptance if measured
    rows = table(data)
    write_table(table(bf16), HERE/'table_bf16_acceptance.csv')
    if nf4:
        fig_nf4_acceptance(bf16, nf4, HERE/'figD_acceptance_bf16_vs_nf4.png')
    with open(HERE/'table.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r['basis'], -r['speedup'])))
    best = best_by_basis(rows)
    for basis, r in best.items():
        print(f"{basis:14s} best: block {r['block']:2d} {r['rule']:9s} rows {r['rows']:>22s} "
              f"{r['speedup']:.3f}x  ({r['tok_s']:.1f} tok/s, {r['vs_bf16_plain']:.2f}x vs BF16 plain)")
    with open(HERE/'eagle3_reference.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['basis', 'acceptance', 'config', 'rows', 'tokens_per_round_heldout16', 'round_ms', 'tok_s',
                    'speedup', 'best'])
        for which, rr in (('bf16', refs_bf16), ('matched', refs)):
            for basis, ref in rr.items():
                if which == 'matched' and ref['best'].get('acceptance', 'bf16') == 'bf16':
                    continue
                for c in ref['all']:
                    w.writerow([BASIS_LABEL[basis], c.get('acceptance', 'bf16'), c['label'], c['rows'],
                                round(c['tokens_per_round'], 4), round(c['round_ms'], 3), round(c['tok_s'], 3),
                                round(c['speedup'], 4), c is ref['best']])
    print()
    like = best_by_basis(table(bf16))
    for basis, ref in refs.items():
        lab = BASIS_LABEL[basis]
        b, b16 = ref['best'], refs_bf16[basis]['best']
        line = (f"{lab:24s} held-out16, BF16 acc.: DFlash {like[lab]['heldout16_speedup']:.3f}x vs "
                f"EAGLE-3 {b16['label'][8:]} {b16['speedup']:.3f}x")
        if b.get('acceptance') == 'nf4':
            line += (f" | NF4 acc.: DFlash {best[lab]['heldout16_speedup']:.3f}x vs "
                     f"EAGLE-3 {b['label'][8:]} {b['speedup']:.3f}x")
        print(line)
    fig_acceptance(data, HERE/'figA_acceptance_by_block.png')
    fig_speedup(data, refs, HERE/'figB_speedup_by_basis.png')
    fig_ladder(rows, refs, HERE/'figC_ladder.png')     # like-for-like: same acceptance precision for both


if __name__ == '__main__':
    main()
