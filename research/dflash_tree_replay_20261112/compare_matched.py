"""Matched EAGLE-3 vs DFlash-tree comparison on the 16 E43 held-out prompts.

EAGLE-3: Modal stage `eagle3_matched_heldout16_20261112` (tools/eagle3_search.py
--oracle --precision bf16 --prompt-format user_only --max-tokens 160), downloaded to
run_logs/eagle3_matched_heldout16_20261112/. DFlash: replay.json in this folder.
Both are greedy oracle-feature replays against sequential BF16 target references.

Checks first that EAGLE-3's own greedy references equal the E43 references (same
prompts, same continuations), then prices EAGLE-3 exactly as Fig 2 does:
target(N) + depth x frontier(width) + carry(4), from fig2_panel_b/c.csv.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG2 = ROOT/'research/fig2_sphinx_calibrated_20261103'
EAGLE_DIR = ROOT/'run_logs/eagle3_matched_heldout16_20261112'
TOPK = ROOT/'run_logs/dflash_topk_20261112/topk.pt'


def panel(path, keep):
    with open(path) as f:
        return [r for r in csv.DictReader(f) if keep(r)]


def main():
    import torch
    e43 = {qid: e['tokens'] for qid, e in torch.load(TOPK, weights_only=True)['records'].items()
           if e['split'] == 'heldout'}
    baselines = json.loads((EAGLE_DIR/'baselines.json').read_text())
    same = {int(q): baselines[str(q)]['tokens'] == e43[int(q)] for q in e43}
    prefix = {}
    for q, ref in e43.items():
        mine = baselines[str(q)]['tokens']
        n = 0
        while n < min(len(ref), len(mine)) and ref[n] == mine[n]:
            n += 1
        prefix[q] = (n, len(ref), len(mine))
    target = {(r['precision'], int(r['N'])): float(r['target_ms'])
              for r in panel(FIG2/'fig2_panel_b.csv', lambda r: float(r['bandwidth']) == 64.0)}
    seq = {p: 1000/target[(p, 1)] for p in ('nf4', 'bf16')}
    draft = {}
    for r in panel(FIG2/'fig2_panel_c.csv', lambda r: r['method'] == 'eagle3' and r['precision'] in ('nf4', 'bf16')):
        draft[(r['precision'], int(r['width']))] = (float(r['draft_ms']), float(r['carry_ms']))
    replay = json.loads((HERE/'replay.json').read_text())
    dflash = {r['rows']: r for r in replay['runs'] if r['split'] == 'heldout' and r['tree'] == 'ddtree'}

    rows = []
    for path in sorted(EAGLE_DIR.glob('N*_D*_K*.json'), key=lambda p: int(p.stem.split('_')[0][1:])):
        data = json.loads(path.read_text())
        cfg = data['config']
        assert data['oracle_replay'] and data['precision'] == 'bf16' and data['max_tokens'] == 160
        assert data.get('prompt_format') == 'user_only'
        assert {r['question_id'] for r in data['records']} == set(e43)
        tokens = sum(len(r['tokens']) for r in data['records'])
        rounds = sum(len(r['steps']) for r in data['records'])
        depths = {s['depth'] for r in data['records'] for s in r['steps']}
        row = {'method': 'eagle3', 'config': cfg['name'], 'rows': cfg['nodes'], 'tokens': tokens, 'rounds': rounds,
               'tokens_per_round': tokens/rounds, 'depths_seen': sorted(depths)}
        for p in ('nf4', 'bf16'):
            d, c = draft[(p, cfg['width'])]
            round_ms = target[(p, cfg['nodes'])] + d + c
            row[p] = {'round_ms': round(round_ms, 3), 'tok_s': round(row['tokens_per_round']/round_ms*1000, 3),
                      'speedup_vs_ar': round(row['tokens_per_round']/round_ms*1000/seq[p], 4)}
        dl = dflash.get(cfg['nodes'])
        if dl:
            row['dflash_tokens_per_round'] = dl['tokens_per_round']
            row['dflash_nf4_speedup'] = dl['nf4']['speedup_vs_ar'] if dl['nf4'] else None
            row['dflash_bf16_speedup'] = dl['bf16']['speedup_vs_ar'] if dl['bf16'] else None
        rows.append(row)

    # Exact subset: questions whose two greedy references are token-identical.
    sys.path.insert(0, str(ROOT))
    from tools.dflash_tree_replay import replay as dflash_replay
    records = torch.load(TOPK, weights_only=True)['records']
    identical = sorted(q for q, ok in same.items() if ok)
    for row in rows:
        data = json.loads((EAGLE_DIR/f"{row['config']}.json").read_text())
        sub = [r for r in data['records'] if r['question_id'] in identical]
        tokens = sum(len(r['tokens']) for r in sub)
        rounds = sum(len(r['steps']) for r in sub)
        d = dflash_replay([records[q] for q in identical], 12, row['rows'])
        row['identical_subset'] = {'questions': identical, 'tokens': tokens, 'eagle3_rounds': rounds,
                                   'eagle3_tokens_per_round': tokens/rounds, 'dflash_rounds': d['rounds'],
                                   'dflash_tokens_per_round': d['tokens_per_round']}

    out = {'references_identical': sum(same.values()), 'questions': len(same),
           'reference_prefix_match': {str(q): v for q, v in prefix.items()}, 'eagle3': rows,
           'pricing': 'EAGLE-3 = target(N) + 5 x frontier(width) + carry(4) from fig2_panel_c; '
                      'DFlash = target(N) + compiled block pass (replay.json)'}
    (HERE/'matched.json').write_text(json.dumps(out, indent=2)+'\n')
    print(f"references identical to E43: {out['references_identical']}/{out['questions']}")
    for q, (n, a, b) in prefix.items():
        if n < max(a, b):
            print(f'  q{q}: match {n} of E43 {a} / EAGLE {b} tokens')
    print('config       rows  E3 tok/rnd  DFlash tok/rnd | NF4 E3  DFlash | BF16 E3  DFlash')
    for r in rows:
        print(f"{r['config']:12s} {r['rows']:4d}  {r['tokens_per_round']:.3f}       "
              f"{r.get('dflash_tokens_per_round', float('nan')):.3f}        | {r['nf4']['speedup_vs_ar']:.2f}x  "
              f"{r.get('dflash_nf4_speedup') or float('nan'):.2f}x | {r['bf16']['speedup_vs_ar']:.2f}x  "
              f"{r.get('dflash_bf16_speedup') or float('nan'):.2f}x   depths {r['depths_seen']}")
    print(f'identical-reference subset {identical}:')
    for r in rows:
        s = r['identical_subset']
        print(f"  {r['config']:12s} EAGLE-3 {s['eagle3_tokens_per_round']:.3f}  DFlash {s['dflash_tokens_per_round']:.3f}")
    return 0


if __name__ == '__main__':
    sys.exit(main())
