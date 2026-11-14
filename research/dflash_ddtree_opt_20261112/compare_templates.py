"""DFlash + DDTree vs EAGLE-3 on the 16 E43 held-out prompts under both chat templates
(user-only, and EAGLE's default system prompt) at BF16 and Sphinx NF4/INT6 acceptance.

Both methods: greedy oracle replay against their own target's sequential references,
<=160 tokens. Each method's best shape per hardware basis is picked in-sample on these 16
prompts (symmetric). Writes template_comparison.json and prints markdown tables.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from tools.dflash_tree_policies import load_costs  # noqa: E402
from tools.dflash_tree_replay import replay  # noqa: E402

spec = importlib.util.spec_from_file_location('opt_summary', HERE/'summarize.py')
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

RL = ROOT/'run_logs'
DFLASH = {('user', 'bf16'): [RL/'dflash_topk_20261112/topk.pt', RL/'dflash_topk_multi_20261112/topk.pt'],
          ('user', 'nf4'): [RL/'dflash_topk_sphinx_20261113/topk.pt'],
          ('system', 'bf16'): [RL/'dflash_topk_system16_20261113/topk.pt'],
          ('system', 'nf4'): [RL/'dflash_topk_sphinx_system16_20261113/topk.pt']}
EAGLE = {('user', 'bf16'): RL/'eagle3_matched_heldout16_20261112',
         ('user', 'nf4'): RL/'eagle3_matched_heldout16_sphinx_20261113',
         ('system', 'bf16'): RL/'eagle3_matched_heldout16_system_20261113',
         ('system', 'nf4'): RL/'eagle3_matched_heldout16_sphinx_system_20261113'}
HELDOUT = [82, 83, 92, 93, 102, 103, 112, 113, 122, 123, 132, 133, 142, 143, 152, 153]
ROWS = [8, 10, 13, 16, 20, 24, 28, 32, 40, 48, 56, 64]
BASES = {'nf4': [(64.0, 'nf4'), (32.0, 'nf4'), (64.0, 'nf4_feed2')], 'bf16': [(64.0, 'bf16'), (32.0, 'bf16')]}


def dflash_records(paths):
    import torch
    recs = {}
    for p in paths:
        data = torch.load(p, weights_only=True)
        for q, e in data['records'].items():
            if int(q) in HELDOUT:
                r = recs.setdefault(int(q), {'tokens': e['tokens'], 'prompt_ids': None})
                assert r['tokens'] == e['tokens']
                for h in data['horizons']:
                    r[f'h{h}'] = e[f'h{h}']
    assert sorted(recs) == HELDOUT, f'missing questions in {paths}'
    return list(recs.values())


def dflash_acceptance(recs):
    out = []
    for h in (12, 9):
        if f'h{h}' not in recs[0]:
            continue
        chain = replay(recs, h, None)
        out.append({'block': h + 1, 'rule': 'chain', 'rows': h + 1, 'tokens_per_round': chain['tokens_per_round']})
        for n in ROWS:
            out.append({'block': h + 1, 'rule': 'ddtree', 'rows': n,
                        'tokens_per_round': replay(recs, h, n)['tokens_per_round']})
    return out


def eagle_acceptance(folder):
    out, prompts = [], None
    for path in sorted(folder.glob('N*_D*_K*.json')):
        d = json.loads(path.read_text())
        assert d['status'] == 'complete' and d['oracle_replay'] and d['max_tokens'] == 160
        assert sorted(r['question_id'] for r in d['records']) == HELDOUT
        c = d['config']
        t = sum(len(r['tokens']) for r in d['records'])
        n = sum(len(r['steps']) for r in d['records'])
        out.append({'shape': f"d{c['depth']}/K{c['width']}, {c['nodes']} rows", 'rows': c['nodes'],
                    'depth': c['depth'], 'width': c['width'], 'tokens_per_round': t/n,
                    'prompt_format': d.get('prompt_format', 'system'), 'precision': d['precision']})
    base = json.loads((folder/'baselines.json').read_text())
    prompts = {int(q): b['prompt_ids'] for q, b in base.items()}
    return out, prompts


def price(costs, ecost, basis, dfl, eag):
    tab = costs[basis]
    best_d = best_e = None
    for a in dfl:
        t, draft = tab['tn'].get(a['rows']), tab['draft'].get(a['block'])
        if t is None or draft is None:
            continue
        sp = a['tokens_per_round']*tab['t1']/(t + draft)
        if best_d is None or sp > best_d['speedup']:
            best_d = {**a, 'speedup': sp, 'tok_s': a['tokens_per_round']/(t + draft)*1000}
    for a in eag:
        fr, ca = ecost.get(basis, {}).get(('frontier', a['width'])), ecost.get(basis, {}).get(('carry', 4))
        t = tab['tn'].get(a['rows'])
        if fr is None or ca is None or t is None:
            continue
        rnd = t + a['depth']*fr + ca
        sp = a['tokens_per_round']*tab['t1']/rnd
        if best_e is None or sp > best_e['speedup']:
            best_e = {**a, 'speedup': sp, 'tok_s': a['tokens_per_round']/rnd*1000}
    return best_d, best_e


def main():
    costs, ecost = load_costs(), S.eagle_costs()
    results = {}
    for (fmt, prec), paths in DFLASH.items():
        if not all(p.exists() for p in paths) or not EAGLE[(fmt, prec)].exists():
            print(f'skip {fmt}/{prec}: missing inputs')
            continue
        dfl = dflash_acceptance(dflash_records(paths))
        eag, eprompts = eagle_acceptance(EAGLE[(fmt, prec)])
        assert all(a['prompt_format'] == ('user_only' if fmt == 'user' else 'system') for a in eag)
        results[f'{fmt}_{prec}'] = {
            'dflash_acceptance': dfl, 'eagle3_acceptance': eag,
            'best': {S.BASIS_LABEL[b]: dict(zip(('dflash', 'eagle3'), price(costs, ecost, b, dfl, eag)))
                     for b in BASES[prec]}}
    (HERE/'template_comparison.json').write_text(json.dumps(results, indent=1) + '\n')

    print('| template | acceptance | basis | best DFlash + DDTree | best EAGLE-3 | DFlash lead |')
    print('|---|---|---|---|---|---:|')
    for key, r in results.items():
        fmt, prec = key.split('_')
        for basis, b in r['best'].items():
            d, e = b['dflash'], b['eagle3']
            print(f"| {'user-only' if fmt == 'user' else 'system prompt'} | {prec.upper()} | {basis} | "
                  f"{d['speedup']:.2f}x (block {d['block']}, {d['rows']} rows) | {e['speedup']:.2f}x ({e['shape']}) | "
                  f"{(d['speedup']/e['speedup'] - 1)*100:+.0f}% |")
    print('\n| template | acceptance | DFlash DDTree b13: 24 / 32 / 64 rows | EAGLE-3 d5 24 / d5 30 / d5 60 / d7 64 |')
    print('|---|---|---|---|')
    for key, r in results.items():
        fmt, prec = key.split('_')
        dd = {(a['block'], a['rows']): a['tokens_per_round'] for a in r['dflash_acceptance'] if a['rule'] == 'ddtree'}
        ea = {(a['depth'], a['rows']): a['tokens_per_round'] for a in r['eagle3_acceptance']}
        print(f"| {'user-only' if fmt == 'user' else 'system prompt'} | {prec.upper()} | "
              f"{dd[(13, 24)]:.3f} / {dd[(13, 32)]:.3f} / {dd[(13, 64)]:.3f} | "
              f"{ea[(5, 24)]:.3f} / {ea[(5, 30)]:.3f} / {ea[(5, 60)]:.3f} / {ea[(7, 64)]:.3f} |")


def figure(results, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    bases = [('nf4', 'NF4, 64 GB/s'), ('nf4', 'NF4, 64 GB/s, 2x feed*'), ('nf4', 'NF4, 32 GB/s'),
             ('bf16', 'BF16, 64 GB/s'), ('bf16', 'BF16, 32 GB/s')]
    series = [('user', 'dflash', 'DFlash + DDTree, user-only prompt', '#2a78d6', None),
              ('user', 'eagle3', 'EAGLE-3, user-only prompt', '#eb6834', None),
              ('system', 'dflash', 'DFlash + DDTree, system prompt', '#2a78d6', '///'),
              ('system', 'eagle3', 'EAGLE-3, system prompt', '#eb6834', '///')]
    plt.rcParams.update({'figure.facecolor': '#fcfcfb', 'axes.facecolor': '#fcfcfb', 'savefig.facecolor': '#fcfcfb',
                         'axes.edgecolor': '#e4e3df', 'axes.spines.top': False, 'axes.spines.right': False,
                         'axes.grid': True, 'grid.color': '#e4e3df', 'axes.axisbelow': True, 'font.size': 10,
                         'hatch.color': '#fcfcfb', 'hatch.linewidth': 1.2})
    fig, ax = plt.subplots(figsize=(10.4, 4.6))
    w = 0.2
    for j, (prec, basis) in enumerate(bases):
        for k, (fmt, method, label, color, hatch) in enumerate(series):
            v = results[f'{fmt}_{prec}']['best'][basis][method]['speedup']
            x = j + (k - 1.5)*w
            ax.bar(x, v, w*0.92, color=color, hatch=hatch, label=label if j == 0 else None, edgecolor='#fcfcfb')
            ax.text(x, v + 0.03, f'{v:.2f}', ha='center', va='bottom', fontsize=7.5, color='#0b0b0b')
    ax.set_xticks(range(len(bases)), [b for _, b in bases])
    ax.set_ylabel('speedup vs plain decoding (16 held-out prompts)', color='#52514e')
    ax.set_title('E. DFlash + DDTree vs EAGLE-3 under both chat templates (best shape each, matched precision)',
                 fontsize=10.5, fontweight='bold')
    ax.grid(axis='x', visible=False)
    ax.legend(fontsize=8.5, ncol=4, loc='upper center', bbox_to_anchor=(0.5, -0.1), frameon=False)
    fig.text(0.01, 0.01, 'NF4 groups at measured NF4/INT6 acceptance, BF16 groups at BF16; oracle replay, <=160 tokens; '
             'best shapes picked in-sample for both. *2x feed is hypothetical.', fontsize=7.5, color='#52514e')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    main()
    figure(json.loads((HERE/'template_comparison.json').read_text()), HERE/'figE_templates.png')
