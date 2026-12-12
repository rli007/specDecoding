#!/usr/bin/env python3
"""Tables for card H01 from the saved runs.  CPU, no model, seconds.

Reads runs/*.json (written by modal_exact.py) and, for the bfloat16 version of the repeated-step control, the
per-prompt traces of research/weight_sparse_verify_20261201 (same prompts, same quantized target).

    python research/exact_tree_verify_20261201/summarize.py
"""
from __future__ import annotations

import csv
import json
import statistics
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BF16_TRACES = ROOT/'run_logs/weight_sparse_verify_20261201/target_v2'
DECODERS = ('packed', 'row_local', 'row_local_one_at_a_time')
EDGES = (0.1, 0.25, 0.5, 1.0, 2.0)


def free_running():
    rows = []
    for path in sorted((HERE/'runs').glob('*_free_q*.json')):
        rec = json.loads(path.read_text())
        precision = path.name.split('_')[0]
        for name in DECODERS:
            if name not in rec:
                continue
            got = rec[name]
            rows.append({'intermediates': precision, 'question_id': rec['question_id'], 'decoder': name, 'tokens': len(rec['sequential']['tokens']),
                         'same_as_sequential': got['same_as_sequential'], 'first_difference': '' if got['first_difference'] is None else got['first_difference'],
                         'sequential_top_two_margin_there': '' if got['sequential_margin_there'] is None else got['sequential_margin_there'],
                         'rounds': got['rounds'], 'emitted_tokens': len(got['tokens']), 'most_rows_evaluated_together': got.get('most_rows_evaluated_together', 24)})
    return rows


def bins(pairs):
    """pairs: (sequential top-two margin, same choice).  Share of changed choices by margin."""
    edges = (0.0,) + EDGES + (float('inf'),)
    out = []
    for lo, hi in zip(edges, edges[1:]):
        inside = [same for margin, same in pairs if lo < margin <= hi or (lo == 0.0 and margin <= hi)]
        out.append({'margin_up_to': hi if hi != float('inf') else 'more', 'steps': len(inside), 'changed': sum(not s for s in inside)})
    return out


def repeated_steps():
    """The same decode step again, alone and as 32 identical rows, in bfloat16 and in float32."""
    out = {}
    recs = [json.loads(p.read_text()) for p in sorted(BF16_TRACES.glob('q*.json'))]
    if recs:
        for key in ('alone', 'batched'):
            pairs, change = [], []
            for r in recs:
                probes = r['packing_probes']
                for j, same, moved in zip(probes['positions'], probes[f'{key}_matches'], probes[f'{key}_max_logit_change']):
                    top = r['sequential_top_logits'][j]
                    pairs.append((top[0] - top[1], same == '1'))
                    change.append(moved)
            out[f'bf16_{key}'] = {'prompts': len(recs), 'steps': len(pairs), 'changed_choice_pct': round(100*sum(not s for _, s in pairs)/len(pairs), 3),
                                  'median_largest_logit_change': round(statistics.median(change), 4), 'by_margin': bins(pairs)}
    recs = [json.loads(p.read_text()) for p in sorted((HERE/'runs').glob('fp32_forced_q*.json'))]
    if recs:
        for key in ('alone', 'batched'):
            pairs, change = [], []
            for r in recs:
                again = r['same_step_again']
                for j, (same, moved, _kl) in zip(again['steps'], again[key]):
                    pairs.append((r['sequential_margin'][j], bool(same)))
                    change.append(moved)
            out[f'fp32_{key}'] = {'prompts': len(recs), 'steps': len(pairs), 'changed_choice_pct': round(100*sum(not s for _, s in pairs)/len(pairs), 3),
                                  'median_largest_logit_change': round(statistics.median(change), 5), 'by_margin': bins(pairs)}
        for key in ('windows', 'whole_sequence'):
            items = [x[-3:] for r in recs for x in r[key]]
            out[f'fp32_{key}'] = {'prompts': len(recs), 'positions': len(items), 'changed_choice_pct': round(100*sum(not same for same, _, _ in items)/len(items), 3),
                                  'mean_kl_nats': round(statistics.fmean(kl for _, _, kl in items), 6),
                                  'changed_choice_pct_by_prompt': {str(r['question_id']): round(100*sum(not x[-3] for x in r[key])/len(r[key]), 2) for r in recs}}
        tokens = sum(r['answer_tokens'] for r in recs)
        out['fp32_choices_equal_to_bf16_archive_pct'] = round(100*sum(r['choices_equal_to_archive'] for r in recs)/tokens, 3)
    return out


def main():
    rows = free_running()
    if rows:
        with (HERE/'decoders.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    table = {}
    for precision in ('bf16', 'fp32'):
      for name in DECODERS:
        mine = [r for r in rows if r['decoder'] == name and r['intermediates'] == precision]
        if not mine:
            continue
        margins = [r['sequential_top_two_margin_there'] for r in mine if r['sequential_top_two_margin_there'] != '']
        table[f'{precision}_{name}'] = {'prompts': len(mine), 'same_as_sequential': sum(r['same_as_sequential'] for r in mine),
                       'largest_margin_at_a_first_difference': max(margins) if margins else None,
                       'first_differences_at_margin_0_5_or_more': sum(m >= 0.5 for m in margins),
                       'first_differences_at_margin_0_1_or_more': sum(m >= 0.1 for m in margins),
                       'emitted_tokens': sum(r['emitted_tokens'] for r in mine), 'rounds': sum(r['rounds'] for r in mine),
                       'tokens_per_round': round(sum(r['emitted_tokens'] for r in mine)/sum(r['rounds'] for r in mine), 4)}
    out = {'free_running': table, 'repeated_steps': repeated_steps()}
    (HERE/'summary.json').write_text(json.dumps(out, indent=2) + '\n')
    for r in rows:
        print(r)
    print(json.dumps(table, indent=1))
    for key, value in out['repeated_steps'].items():
        print(key, value)


if __name__ == '__main__':
    main()
