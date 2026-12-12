#!/usr/bin/env python3
"""Where does the drafter miss?  At the decisions where the quantized target departs from the unquantized one?

CPU, saved lists, under a minute, one thread.  (card H18, follow-up; prediction in the card's Log.)

The drafter was trained against the unquantized target.  For every decision of every answer the GPU run saved
whether the quantized target's choice equals the unquantized target's choice on the same prefix
(`bf16.same_choice`), and the drafter's top-32 list for that decision from every block that covers it.

This script
  1. splits the drafter's hit rate by that flag;
  2. replays DDTree with one change: at decisions where the two targets differ, the true token is moved to the
     top of the drafter's list (inserted if absent).  That is a ceiling for a drafter adapted to the quantized
     target: it grants perfect knowledge of every departure and changes nothing else.
  3. as a control, promotes the true token at the same number of randomly chosen decisions where the targets agree.

Lists: run_logs/target_input_bits_20261201/lists/q*.pt (from the results volume, see README).

    OMP_NUM_THREADS=1 python research/target_input_bits_20261201/disagreement.py
"""
from __future__ import annotations

import csv
import heapq
import json
import random
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LISTS = ROOT/'run_logs/target_input_bits_20261201/lists'
RESAMPLES = 4000
HORIZON = 12
SETS = {'test40': lambda q: q % 10 in (0, 2, 6, 7, 9), 'validation8': lambda q: q % 10 == 5}


def best_tree(ids, lp, budget):
    """Verbatim from research/row_pilots_20261130/gpu_pilot.py (the DDTree every replay here uses)."""
    heap = [(-lp[0][0], (0,))]
    nodes = {}
    while len(nodes) < budget and heap:
        cost, path = heapq.heappop(heap)
        depth = len(path)
        nodes[tuple(ids[i][j] for i, j in enumerate(path))] = -cost
        if depth < len(ids):
            heapq.heappush(heap, (cost - lp[depth][0], path + (0,)))
        j = path[-1]
        if j + 1 < len(ids[depth - 1]):
            heapq.heappush(heap, (cost + lp[depth - 1][j] - lp[depth - 1][j + 1], path[:-1] + (j + 1,)))
    return nodes


def accepted(tree, tokens):
    k = 0
    while k < len(tokens) and tuple(tokens[:k + 1]) in tree:
        k += 1
    return 1 + k


def rounds(tokens, lists, rows):
    offset, count = 0, 0
    while offset < len(tokens):
        ids, lp = lists[offset]
        offset += accepted(best_tree(ids, lp, rows - 1), tokens[offset + 1:])
        count += 1
    return count


def promote(lists, tokens, where):
    """Move the true token to the top of the list at every decision index in `where` (insert it if absent)."""
    out = []
    for offset, (ids, lp) in enumerate(lists):
        new = []
        for d, row in enumerate(ids):
            j = offset + 1 + d
            if j < len(tokens) and j in where and row[0] != tokens[j]:
                rest = [t for t in row if t != tokens[j]]
                row = [tokens[j]] + rest[:len(row) - 1]
            new.append(row)
        out.append((new, lp))                                   # the list keeps its log-probabilities by rank
    return out


def bootstrap(items, stat, seed=20261201):
    rng = random.Random(seed)
    n = len(items)
    values = sorted(stat([items[rng.randrange(n)] for _ in range(n)]) for _ in range(RESAMPLES))
    return values[int(0.025*RESAMPLES)], values[int(0.975*RESAMPLES) - 1]


def main():
    torch.set_num_threads(1)
    runs = {}
    for path in sorted((HERE/'runs_gpu').glob('q*.json')):
        js = json.loads(path.read_text())
        runs[js['question_id']] = js
    table, summary = [], {'resamples': RESAMPLES, 'by_set': {}}
    per = {}                                                    # (q, arm) -> everything computed once
    # The lists were stored with float16 log-probabilities; near-ties can order a few tree nodes differently from the
    # GPU run's float32 replay.  Count how often the stored lists reproduce it; the paired comparison below uses the
    # stored lists for the baseline and for every variant, so it is consistent either way.
    reproduced = {rows: [0, 0] for rows in (24, 32, 64)}
    for q, js in runs.items():
        saved = torch.load(LISTS/f'q{q}.pt', weights_only=True)
        for arm in ('T0', 'T1'):
            r = js['arms'][arm]
            tokens = r['tokens']
            n = len(tokens)
            assert saved[f'{arm}/tokens'].tolist() == tokens
            ids = saved[f'{arm}/D0']['ids'].tolist()
            lp = saved[f'{arm}/D0']['lp'].float().tolist()
            lists = list(zip(ids, lp))
            same = r['bf16']['same_choice']
            differ = {j for j in range(n) if same[j] == '0'}
            rng = random.Random(1000*q + (arm == 'T1'))
            agree = [j for j in range(1, n) if j not in differ]
            control = set(rng.sample(agree, min(len(agree), len([j for j in differ if j >= 1]))))
            # A control matched on corrected misses: as many agreeing decisions as there are departures that the promotion
            # actually changes at the first slot, drawn only from agreeing decisions where the first-slot top-1 is wrong.
            first_wrong = lambda j: ids[j - 1][0][0] != tokens[j]
            fixed = [j for j in differ if j >= 1 and first_wrong(j)]
            agree_miss = [j for j in agree if first_wrong(j)]
            control_miss = set(rng.sample(agree_miss, min(len(agree_miss), len(fixed))))
            stats = {'decisions': 0, 'differ': 0, 'hit_agree': 0, 'n_agree': 0, 'hit_differ': 0, 'n_differ': 0,
                     'all_hit_agree': 0, 'all_n_agree': 0, 'all_hit_differ': 0, 'all_n_differ': 0,
                     'in_list_differ': 0, 'runner_up_differ': 0, 'miss_differ': 0,
                     'differ_margin_under_half': 0, 'differ_margin_under_one': 0, 'differ_all': 0,
                     'agree_margin_under_half': 0, 'agree_margin_under_one': 0, 'agree_all': 0}
            for j in range(1, n):                                   # the quantized target's own top-two margin at each decision
                key = 'differ' if j in differ else 'agree'
                stats[f'{key}_all'] += 1
                stats[f'{key}_margin_under_half'] += r['margins'][j] < 0.5
                stats[f'{key}_margin_under_one'] += r['margins'][j] < 1.0
            for offset in range(n):
                for d in range(HORIZON):
                    j = offset + 1 + d
                    if j >= n:
                        break
                    hit = ids[offset][d][0] == tokens[j]
                    key = 'differ' if j in differ else 'agree'
                    stats[f'all_hit_{key}'] += hit
                    stats[f'all_n_{key}'] += 1
                    if d == 0:
                        stats['decisions'] += 1
                        stats[f'hit_{key}'] += hit
                        stats[f'n_{key}'] += 1
                        if key == 'differ':
                            stats['differ'] += 1
                            stats['in_list_differ'] += tokens[j] in ids[offset][d]
                            if not hit:
                                stats['miss_differ'] += 1
                                stats['runner_up_differ'] += ids[offset][d][0] == r['top_two'][j][1]
            replay = {}
            for rows in (24, 32, 64):
                base = rounds(tokens, lists, rows)
                reproduced[rows][0] += base == r['rounds']['D0'][str(rows)]
                reproduced[rows][1] += 1
                replay[rows] = {'base': base, 'adapted': rounds(tokens, promote(lists, tokens, differ), rows),
                                'control': rounds(tokens, promote(lists, tokens, control), rows),
                                'control_miss': rounds(tokens, promote(lists, tokens, control_miss), rows)}
            stats['fixed_first_slot_misses'] = len(fixed)
            stats['control_miss_decisions'] = len(control_miss)
            per[q, arm] = {'tokens': n, 'stats': stats, 'replay': replay}

    for name, member in SETS.items():
        prompts = [q for q in sorted(runs) if member(q)]
        entry = {'prompts': len(prompts)}
        for arm in ('T0', 'T1'):
            items = [per[q, arm] for q in prompts]
            s = {k: sum(i['stats'][k] for i in items) for k in items[0]['stats']}
            row = {'prompt_set': name, 'prompts': len(prompts), 'target': arm, 'first_slot_decisions': s['decisions'],
                   'targets_differ_pct': round(100*s['differ']/s['decisions'], 2),
                   'first_slot_hit_where_targets_agree_pct': round(100*s['hit_agree']/s['n_agree'], 2),
                   'first_slot_hit_where_targets_differ_pct': round(100*s['hit_differ']/s['n_differ'], 2),
                   'all_slots_hit_where_agree_pct': round(100*s['all_hit_agree']/s['all_n_agree'], 2),
                   'all_slots_hit_where_differ_pct': round(100*s['all_hit_differ']/s['all_n_differ'], 2),
                   'share_of_first_slot_misses_at_differences_pct': round(100*s['miss_differ']/(s['decisions'] - s['hit_agree'] - s['hit_differ']), 2),
                   'true_token_in_top32_where_differ_pct': round(100*s['in_list_differ']/s['n_differ'], 2),
                   'drafter_top1_is_targets_runner_up_at_those_misses_pct': round(100*s['runner_up_differ']/max(1, s['miss_differ']), 2)}
            for rows in (24, 32, 64):
                tok = sum(i['tokens'] for i in items)
                base = tok/sum(i['replay'][rows]['base'] for i in items)
                for kind in ('adapted', 'control', 'control_miss'):
                    got = tok/sum(i['replay'][rows][kind] for i in items)
                    lo, hi = bootstrap(items, lambda xs, rows=rows, kind=kind: 100*(sum(x['replay'][rows]['base'] for x in xs)/sum(x['replay'][rows][kind] for x in xs) - 1))
                    row.update({f'tokens_per_round_{rows}': round(base, 4), f'{kind}_tokens_per_round_{rows}': round(got, 4),
                                f'{kind}_gain_pct_{rows}': round(100*(got/base - 1), 2), f'{kind}_gain_lo95_{rows}': round(lo, 2), f'{kind}_gain_hi95_{rows}': round(hi, 2)})
            row['hit_gap_points'] = round(row['first_slot_hit_where_targets_agree_pct'] - row['first_slot_hit_where_targets_differ_pct'], 2)
            row['departures_fixed_at_first_slot'] = s['fixed_first_slot_misses']
            row['control_miss_decisions'] = s['control_miss_decisions']
            row['margin_under_half_where_differ_pct'] = round(100*s['differ_margin_under_half']/s['differ_all'], 2)
            row['margin_under_one_where_differ_pct'] = round(100*s['differ_margin_under_one']/s['differ_all'], 2)
            row['margin_under_half_where_agree_pct'] = round(100*s['agree_margin_under_half']/s['agree_all'], 2)
            row['margin_under_one_where_agree_pct'] = round(100*s['agree_margin_under_one']/s['agree_all'], 2)
            row['departures_per_100_tokens'] = round(100*s['differ_all']/(s['differ_all'] + s['agree_all']), 2)
            row['excess_over_control_24_points'] = round(row['adapted_gain_pct_24'] - row['control_gain_pct_24'], 2)
            table.append(row)
            entry[arm] = row
        summary['by_set'][name] = entry
    summary['stored_lists_reproduce_gpu_replay'] = {str(rows): {'equal': m, 'of': n} for rows, (m, n) in reproduced.items()}
    with (HERE/'disagreement.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    (HERE/'disagreement.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('stored lists reproduce the GPU replay (prompt x target cells):', summary['stored_lists_reproduce_gpu_replay'])
    for r in table:
        print(f'{r["prompt_set"]:12s} {r["target"]}: targets differ at {r["targets_differ_pct"]}% of decisions; first-slot hit {r["first_slot_hit_where_targets_agree_pct"]}% where they agree, '
              f'{r["first_slot_hit_where_targets_differ_pct"]}% where they differ ({r["share_of_first_slot_misses_at_differences_pct"]}% of all first-slot misses; true token in top-32 {r["true_token_in_top32_where_differ_pct"]}%; '
              f'drafter top-1 is the target\'s runner-up at {r["drafter_top1_is_targets_runner_up_at_those_misses_pct"]}% of those misses)')
        for rows in (24, 64):
            print(f'      {rows} rows: {r[f"tokens_per_round_{rows}"]} -> adapted ceiling {r[f"adapted_tokens_per_round_{rows}"]} ({r[f"adapted_gain_pct_{rows}"]:+.2f}% [{r[f"adapted_gain_lo95_{rows}"]:+.2f}, {r[f"adapted_gain_hi95_{rows}"]:+.2f}]); '
                  f'control {r[f"control_gain_pct_{rows}"]:+.2f}% [{r[f"control_gain_lo95_{rows}"]:+.2f}, {r[f"control_gain_hi95_{rows}"]:+.2f}]; '
                  f'miss-matched control {r[f"control_miss_gain_pct_{rows}"]:+.2f}% [{r[f"control_miss_gain_lo95_{rows}"]:+.2f}, {r[f"control_miss_gain_hi95_{rows}"]:+.2f}] '
                  f'({r["departures_fixed_at_first_slot"]} departures fixed, {r["control_miss_decisions"]} control misses)')


if __name__ == '__main__':
    main()
