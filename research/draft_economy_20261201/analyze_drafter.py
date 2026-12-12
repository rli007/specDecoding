#!/usr/bin/env python3
"""Tables for card H10, mechanisms (d) thin drafter FFN and (e) low-rank head preview.  CPU, no model, seconds.

Reads drafter/q*.json (written by modal_draft.py): for each prompt and drafter variant, the rounds a 24-row or
64-row DDTree needs to reproduce the target's saved answer.  Prices each variant's drafter pass from the
kernel groups in anatomy.json and reports the paired gain over the unchanged drafter on the same prompts.

    python research/draft_economy_20261201/analyze_drafter.py            validation prompts (ids ending 5)
    python research/draft_economy_20261201/analyze_drafter.py --test     also the test prompts (ids ending 2, 6), once
"""
from __future__ import annotations

import argparse
import csv
import json

from common import BASIS, HERE, ROWS, bootstrap, price

VOCAB = 128256
HIDDEN = 4096
SLOTS = 12


def split_of(qid):
    return 'validation' if qid % 10 == 5 else 'test'


def draft_ms(name, anatomy, base):
    """(ms of the drafter pass under this variant, note)."""
    ffn, head = anatomy['ffn_ms'], anatomy['head_ms']
    attention = (anatomy['ms']['attention_q_o'] + anatomy['ms']['attention_k_v'])/5      # one layer's attention projections
    if name == 'control':
        return base, ''
    if name.startswith('gate@'):
        f = float(name.split('@')[1])
        return base - ffn*(1 - (1/3 + 2*f/3)), 'gate projection in full, the rest by neuron'
    if name.startswith(('oracle@', 'static@')):
        return base - ffn*(1 - float(name.split('@')[1])), 'needs a selector that costs nothing' if name.startswith('oracle') else 'fixed set'
    if name.startswith('noffn'):
        return base - ffn/5, 'one layer has no FFN'
    if name.startswith('noattn'):
        return base - attention, 'one layer streams no attention projections (upper bound on the saving)'
    kind, rank, top = name.split()[1].split('/')
    rank, top = int(rank), int(top)
    exact_rows = min(VOCAB, SLOTS*top)                              # no overlap between slots assumed: the dearest case
    share = (rank*VOCAB + rank*HIDDEN + exact_rows*HIDDEN)/(VOCAB*HIDDEN)
    return base - head*(1 - min(1.0, share)), f'preview {100*rank/HIDDEN:.1f}% of the head plus up to {exact_rows} exact rows'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true')
    args = ap.parse_args()
    anatomy = json.loads((HERE/'anatomy.json').read_text())
    recs = [json.loads(p.read_text()) for p in sorted((HERE/'drafter').glob('q*.json'))]
    if not recs:
        raise SystemExit('no drafter results')
    verify = price.verify_ms(BASIS, ROWS)[0]
    base_draft = price.dflash_draft_ms(BASIS, 13)[0]
    splits = ['validation'] + (['test'] if args.test else [])
    rows, per_prompt = [], []
    for split in splits:
        mine = [r for r in recs if split_of(r['question_id']) == split]
        if not mine:
            continue

        def rate(items, d):
            return 1000*sum(t for t, _ in items)/(sum(n for _, n in items)*(verify + d))

        base = [(r['answer_tokens'], r['rounds']['control']['24']) for r in mine]
        match = sum(r['control_top1_matches_archive'][0] for r in mine)/sum(r['control_top1_matches_archive'][1] for r in mine)
        for name in mine[0]['rounds']:
            got = [(r['answer_tokens'], r['rounds'][name]['24']) for r in mine]
            d, note = draft_ms(name, anatomy, base_draft)
            tpr, tpr0 = sum(t for t, _ in got)/sum(n for _, n in got), sum(t for t, _ in base)/sum(n for _, n in base)
            paired = list(zip(got, base))
            lo, hi = bootstrap(paired, lambda items: 100*(sum(a[0] for a, _ in items)/sum(a[1] for a, _ in items)
                                                         / (sum(b[0] for _, b in items)/sum(b[1] for _, b in items)) - 1), resamples=4000)
            glo, ghi = bootstrap(paired, lambda items, d=d: 100*(rate([a for a, _ in items], d)/rate([b for _, b in items], base_draft) - 1), resamples=4000)
            row = {'split': split, 'variant': name, 'prompts': len(mine), 'tokens_per_round_24': round(tpr, 4),
                   'tokens_per_round_change_pct': round(100*(tpr/tpr0 - 1), 2), 'tpr_lo95': round(lo, 2), 'tpr_hi95': round(hi, 2),
                   'tokens_per_round_64': round(sum(r['answer_tokens'] for r in mine)/sum(r['rounds'][name]['64'] for r in mine), 4),
                   'chain_tokens_per_round': round(sum(r['answer_tokens'] for r in mine)/sum(r['rounds'][name]['0'] for r in mine), 4),
                   'draft_ms': round(d, 3), 'gain_pct': round(100*(rate(got, d)/rate(base, base_draft) - 1), 2),
                   'gain_lo95': round(glo, 2), 'gain_hi95': round(ghi, 2), 'price_note': note}
            if name.startswith('preview'):
                rc = [r['preview_recall'][name] for r in mine]
                row['exact_top1_kept_pct'] = round(100*sum(x['exact_top1_kept'] for x in rc)/sum(x['slots'] for x in rc), 2)
                row['exact_top10_kept_pct'] = round(100*sum(x['exact_top10_kept'] for x in rc)/(10*sum(x['slots'] for x in rc)), 2)
            else:
                row['exact_top1_kept_pct'] = row['exact_top10_kept_pct'] = ''
            rows.append(row)
            per_prompt += [{'split': split, 'prompt_id': r['question_id'], 'arm': name, 'tokens': r['answer_tokens'], 'rounds': r['rounds'][name]['24']} for r in mine]
        print(f'\n[{split}] {len(mine)} prompts; batched control reproduces the archived top choice on {100*match:.1f}% of slots')
        print('  variant                    tok/round  change% [95%]            draft ms   gain% [95%]')
        for r in rows:
            if r['split'] == split:
                print(f'  {r["variant"]:26s} {r["tokens_per_round_24"]:.3f}   {r["tokens_per_round_change_pct"]:+6.2f} [{r["tpr_lo95"]:+.2f}, {r["tpr_hi95"]:+.2f}]   '
                      f'{r["draft_ms"]:7.2f}   {r["gain_pct"]:+6.2f} [{r["gain_lo95"]:+.2f}, {r["gain_hi95"]:+.2f}]  {r["exact_top10_kept_pct"]}')
    for name, out in (('drafter.csv', rows), ('drafter_per_prompt.csv', per_prompt)):
        with (HERE/name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(out[0]))
            w.writeheader()
            w.writerows(out)
    valid = [r for r in rows if r['split'] == 'validation' and not r['variant'].startswith('oracle') and r['variant'] != 'control']
    summary = {'basis': BASIS.label, 'rows': ROWS, 'baseline_draft_ms': base_draft,
               'best_deployable_on_validation': max(valid, key=lambda r: r['gain_pct']) if valid else None}
    if args.test and summary['best_deployable_on_validation']:
        summary['best_scored_on_test'] = next(r for r in rows if r['split'] == 'test' and r['variant'] == summary['best_deployable_on_validation']['variant'])
    (HERE/'drafter_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('\nbest deployable on validation:', summary['best_deployable_on_validation'])
    if 'best_scored_on_test' in summary:
        print('scored once on test:', summary['best_scored_on_test'])


if __name__ == '__main__':
    main()


def combo():
    """The two survivors together (combo_q*.json), with the head's exact rows as measured, not bounded."""
    anatomy = json.loads((HERE/'anatomy.json').read_text())
    recs = [json.loads(p.read_text()) for p in sorted((HERE/'drafter').glob('combo_q*.json'))]
    if not recs:
        return
    verify = price.verify_ms(BASIS, ROWS)[0]
    base_draft = price.dflash_draft_ms(BASIS, 13)[0]
    ffn, head = anatomy['ffn_ms'], anatomy['head_ms']
    rows = []
    for split in ('validation', 'test'):
        mine = [r for r in recs if split_of(r['question_id']) == split]
        if not mine:
            continue
        base = [(r['answer_tokens'], r['rounds']['control']['24']) for r in mine]

        def rate(items, d):
            return 1000*sum(t for t, _ in items)/(sum(n for _, n in items)*(verify + d))

        for name in mine[0]['rounds']:
            d, exact_rows = base_draft, ''
            if 'gate@0.5' in name:
                d -= ffn*(1 - (1/3 + 2*0.5/3))
            if 'preview' in name:
                rank = int(name.split('/')[1])
                exact_rows = sum(r['mean_exact_head_rows'][str(rank)]*r['answer_tokens'] for r in mine)/sum(r['answer_tokens'] for r in mine)
                d -= head*(1 - (rank*VOCAB + rank*HIDDEN + exact_rows*HIDDEN)/(VOCAB*HIDDEN))
            got = [(r['answer_tokens'], r['rounds'][name]['24']) for r in mine]
            paired = list(zip(got, base))
            tpr, tpr0 = sum(t for t, _ in got)/sum(n for _, n in got), sum(t for t, _ in base)/sum(n for _, n in base)
            lo, hi = bootstrap(paired, lambda items, d=d: 100*(rate([a for a, _ in items], d)/rate([b for _, b in items], base_draft) - 1), resamples=4000)
            rows.append({'split': split, 'variant': name, 'prompts': len(mine), 'tokens_per_round_24': round(tpr, 4),
                         'tokens_per_round_change_pct': round(100*(tpr/tpr0 - 1), 2),
                         'mean_exact_head_rows': '' if exact_rows == '' else round(exact_rows, 1), 'draft_ms': round(d, 3),
                         'round_ms': round(verify + d, 3), 'gain_pct': round(100*(rate(got, d)/rate(base, base_draft) - 1), 2),
                         'gain_lo95': round(lo, 2), 'gain_hi95': round(hi, 2)})
    with (HERE/'drafter_combo.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('\nthe two survivors together (head rows as measured):')
    for r in rows:
        print(f'  [{r["split"]:10s}] {r["variant"]:38s} tok/round {r["tokens_per_round_change_pct"]:+5.2f}%  exact head rows {r["mean_exact_head_rows"]}  '
              f'draft {r["draft_ms"]:6.2f} ms  gain {r["gain_pct"]:+5.2f}% [{r["gain_lo95"]:+.2f}, {r["gain_hi95"]:+.2f}]')


if __name__ == '__main__':
    combo()
