#!/usr/bin/env python3
"""Score the 6-bit-input target against today's 16-level target (card H18).  CPU, seconds, no model.

Reads runs_gpu/q*.json (written by modal_bits.py) and cost.json (written by compile.py).  Prices through
lab/price.py: the reference verify pass, drafter pass and plain step come from there; the 6-bit-input target
adds the compiled difference at the same row count.

Writes tokens.csv (tokens per round and tokens/s by prompt set, target arm, drafter and tree size),
noise.csv (repeated-step probes, distance from the BF16 target, live decoder against sequential),
per_prompt.csv and summary.json.

    python research/target_input_bits_20261201/analyze.py
"""
from __future__ import annotations

import csv
import json
import random
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402

RESAMPLES = 4000
SETS = {'test40': lambda q: q % 10 in (0, 2, 6, 7, 9), 'validation8': lambda q: q % 10 == 5, 'ids_ending_0_or_5': lambda q: q % 10 in (0, 5)}
BINS = ((0.0, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 1e9))


def load():
    out = {}
    for path in sorted((HERE/'runs_gpu').glob('q*.json')):
        js = json.loads(path.read_text())
        out[js['question_id']] = js
    return out


def bootstrap(items, stat, seed=20261201):
    rng = random.Random(seed)
    n = len(items)
    values = sorted(stat([items[rng.randrange(n)] for _ in range(n)]) for _ in range(RESAMPLES))
    return values[int(0.025*RESAMPLES)], values[int(0.975*RESAMPLES) - 1]


def pooled(pairs):
    """pairs = [(tokens, rounds)] -> tokens per round."""
    return sum(t for t, _ in pairs)/sum(r for _, r in pairs)


def main():
    data = load()
    cost = json.loads((HERE/'cost.json').read_text())
    added = {int(n): row['added_ms'] for n, row in cost['by_rows'].items()}
    ref = price.REFERENCE
    draft_ms = price.dflash_draft_ms(ref, 13)[0]
    plain = {'T0': price.plain_ms(ref), 'T1': price.plain_ms(ref) + added[1]}

    def verify(arm, rows):
        return price.verify_ms(ref, rows)[0] + (added[rows] if arm == 'T1' else 0.0)

    tokens_rows, noise_rows, per_prompt = [], [], []
    summary = {'basis': 'Llama-3.1-8B-Instruct with the frozen DFlash drafter (block 13), NF4 weights, 32 GB/s, 64x64 array, Voyager db08440, '
                        '1,024-token prefix; MT-Bench first turns, 160 tokens, user-only prompt; oracle replay against each arm\'s own greedy answer',
               'prompts_scored': len(data), 'bootstrap_resamples': RESAMPLES, 'cost': cost, 'by_set': {}}
    for q, js in data.items():
        for arm, r in js['arms'].items():
            flips = sum(1 - int(x[1]) for x in r['probe']['batched'])
            per_prompt.append({'prompt_id': q, 'arm': arm, 'answer_tokens': r['answer_tokens'], 'same_as_archive': r['same_as_archive'],
                               **{f'rounds_{d}_{rows}': r['rounds'][d][str(rows)] for d in ('D0', 'D1') for rows in (0, 24, 32, 64)},
                               'batched_probes': len(r['probe']['batched']), 'batched_flips': flips,
                               'mean_kl_to_bf16': round(statistics.fmean(r['bf16']['kl']), 5),
                               'same_choice_as_bf16': r['bf16']['same_choice'].count('1'),
                               'packed_same_as_sequential': r['packed']['same_as_sequential'], 'packed_first_difference': r['packed']['first_difference'],
                               'packed_rounds': r['packed']['rounds'], 'packed_tokens': r['packed']['tokens'], 'seconds': r['seconds']})

    for name, member in SETS.items():
        prompts = [q for q in sorted(data) if member(q)]
        if not prompts:
            continue
        arms = [a for a in ('T0', 'T1', 'T2') if all(a in data[q]['arms'] for q in prompts)]
        entry = {'prompts': len(prompts), 'arms': arms, 'tokens': {}, 'noise': {}}

        def cell(q, arm, d, rows):
            r = data[q]['arms'][arm]
            return r['answer_tokens'], r['rounds'][d][str(rows)]

        base_rate = {}
        for rows in (0, 24, 32, 64):
            base = [cell(q, 'T0', 'D0', rows) for q in prompts]
            base_tpr = pooled(base)
            base_ms = verify('T0', rows) + draft_ms if rows else None
            if rows:
                base_rate[rows] = 1000*base_tpr/base_ms
            for arm in arms:
                for d in ('D0', 'D1'):
                    got = [cell(q, arm, d, rows) for q in prompts]
                    tpr = pooled(got)
                    paired = list(zip(got, base))
                    lo, hi = bootstrap(paired, lambda items: 100*(pooled([a for a, _ in items])/pooled([b for _, b in items]) - 1))
                    row = {'prompt_set': name, 'prompts': len(prompts), 'target': arm, 'drafter': d, 'tree_rows': rows or 'chain',
                           'tokens': sum(t for t, _ in got), 'rounds': sum(r for _, r in got), 'tokens_per_round': round(tpr, 4),
                           'tokens_per_round_gain_pct': round(100*(tpr/base_tpr - 1), 2), 'gain_lo95': round(lo, 2), 'gain_hi95': round(hi, 2),
                           'round_ms': '', 'tokens_per_s': '', 'tokens_per_s_gain_pct': '', 'tokens_per_s_gain_lo95': '', 'tokens_per_s_gain_hi95': '',
                           'speedup_over_own_plain': ''}
                    if rows and arm in ('T0', 'T1') and d == 'D0':                      # only these have a compiled price
                        ms = verify(arm, rows) + draft_ms
                        factor = base_ms/ms
                        row.update(round_ms=round(ms, 3), tokens_per_s=round(1000*tpr/ms, 3),
                                   tokens_per_s_gain_pct=round(100*(tpr/base_tpr*factor - 1), 2),
                                   tokens_per_s_gain_lo95=round(100*((1 + lo/100)*factor - 1), 2), tokens_per_s_gain_hi95=round(100*((1 + hi/100)*factor - 1), 2),
                                   speedup_over_own_plain=round(tpr*plain[arm]/ms, 3))
                    tokens_rows.append(row)
                    entry['tokens'][f'{arm}_{d}_{rows or "chain"}'] = row
        for arm in ('T0', 'T1'):
            if arm in arms:
                best = max((24, 32, 64), key=lambda rows: entry['tokens'][f'{arm}_D0_{rows}']['tokens_per_s'])
                entry[f'best_rows_{arm}'] = best
        if 'T1' in arms:
            top = entry['tokens'][f'T1_D0_{entry["best_rows_T1"]}']['tokens_per_s']
            entry['T1_best_tree_against_T0_best_tree_pct'] = round(100*(top/entry['tokens'][f'T0_D0_{entry["best_rows_T0"]}']['tokens_per_s'] - 1), 2)

        for arm in arms:
            runs = [data[q]['arms'][arm] for q in prompts]
            probes = [x for r in runs for x in r['probe']['batched']]
            flips = [1 - int(x[1]) for x in probes]
            per = [(sum(1 - int(x[1]) for x in r['probe']['batched']), len(r['probe']['batched'])) for r in runs]
            lo, hi = bootstrap(per, lambda items: 100*sum(f for f, _ in items)/sum(n for _, n in items))
            margins = [m for r in runs for m in r['margins']]
            by_bin = {}
            for low, high in BINS:
                inside = [(1 - int(x[1])) for r in runs for x in r['probe']['batched'] if low <= r['margins'][x[0]] < high]
                by_bin[f'{low:g}+' if high > 100 else f'{low:g}-{high:g}'] = [sum(inside), len(inside)]
            alone = [x for r in runs for x in r['probe']['alone']]
            kl = [k for r in runs for k in r['bf16']['kl']]
            same = sum(r['bf16']['same_choice'].count('1') for r in runs)
            packed_same = sum(r['packed']['same_as_sequential'] for r in runs)
            firsts = [r['packed']['first_difference'] for r in runs if r['packed']['first_difference'] is not None]
            row = {'prompt_set': name, 'prompts': len(prompts), 'target': arm, 'decisions': len(margins),
                   'batched_probes': len(probes), 'batched_flips': sum(flips), 'batched_flip_pct': round(100*sum(flips)/len(probes), 2),
                   'flip_lo95': round(lo, 2), 'flip_hi95': round(hi, 2),
                   'batched_mean_kl': round(statistics.fmean(x[3] for x in probes), 5),
                   'batched_median_largest_logit_change': round(statistics.median(x[2] for x in probes), 4),
                   'alone_probes': len(alone), 'alone_identical': sum(1 for x in alone if x[2] == 0.0),
                   'flips_by_margin': json.dumps(by_bin),
                   'margin_under_0.5_pct': round(100*sum(m < 0.5 for m in margins)/len(margins), 2),
                   'margin_under_1_pct': round(100*sum(m < 1.0 for m in margins)/len(margins), 2),
                   'median_margin': round(statistics.median(margins), 4),
                   'mean_kl_to_bf16': round(statistics.fmean(kl), 5), 'median_kl_to_bf16': round(statistics.median(kl), 5),
                   'same_choice_as_bf16_pct': round(100*same/len(kl), 2),
                   'answers_same_as_archive': sum(r['same_as_archive'] for r in runs),
                   'packed_same_as_sequential': packed_same, 'packed_median_first_difference': statistics.median(firsts) if firsts else '',
                   'packed_tokens_per_round': round(sum(r['packed']['tokens'] for r in runs)/sum(r['packed']['rounds'] for r in runs), 4),
                   'top1_slot1_D0_pct': round(100*sum(r['top1_by_slot']['D0'][0] for r in runs)/sum(r['decisions_by_slot'][0] for r in runs), 2),
                   'top1_slot1_D1_pct': round(100*sum(r['top1_by_slot']['D1'][0] for r in runs)/sum(r['decisions_by_slot'][0] for r in runs), 2)}
            noise_rows.append(row)
            entry['noise'][arm] = {**row, 'flips_by_margin': by_bin,
                                   'flips_margin_under_half': by_bin['0-0.5'][0], 'probes_margin_under_half': by_bin['0-0.5'][1],
                                   'flips_margin_half_to_one': by_bin['0.5-1'][0], 'probes_margin_half_to_one': by_bin['0.5-1'][1],
                                   'flips_margin_above_one': by_bin['1-2'][0] + by_bin['2+'][0], 'probes_margin_above_one': by_bin['1-2'][1] + by_bin['2+'][1]}
        # Today's live decoder (all 24 rows in one pass) under each arm: tokens per round against T0, paired by prompt.
        live = {arm: [(data[q]['arms'][arm]['packed']['tokens'], data[q]['arms'][arm]['packed']['rounds']) for q in prompts] for arm in arms}
        entry['live_decoder'] = {}
        for arm in arms:
            lo, hi = bootstrap(list(zip(live[arm], live['T0'])), lambda items: 100*(pooled([a for a, _ in items])/pooled([b for _, b in items]) - 1))
            differ = [data[q]['arms'][arm]['packed']['first_difference'] for q in prompts if data[q]['arms'][arm]['packed']['first_difference'] is not None]
            entry['live_decoder'][arm] = {'tokens_per_round': round(pooled(live[arm]), 4),
                                          'gain_over_T0_pct': round(100*(pooled(live[arm])/pooled(live['T0']) - 1), 2), 'lo95': round(lo, 2), 'hi95': round(hi, 2),
                                          'answers_differing_from_sequential': len(differ),
                                          'median_first_difference_over_differing_answers': statistics.median(differ) if differ else None}
        if 'T1' in arms:
            a, b = entry['noise']['T0'], entry['noise']['T1']
            entry['flip_share_change_pct'] = round(100*(b['batched_flip_pct']/a['batched_flip_pct'] - 1), 1) if a['batched_flip_pct'] else None
            entry['kl_to_bf16_change_pct'] = round(100*(b['mean_kl_to_bf16']/a['mean_kl_to_bf16'] - 1), 1)
            entry['batched_kl_change_pct'] = round(100*(b['batched_mean_kl']/a['batched_mean_kl'] - 1), 1) if a['batched_mean_kl'] else None
            entry['flip_share_reduction_pct'] = None if entry['flip_share_change_pct'] is None else -entry['flip_share_change_pct']
            entry['kl_to_bf16_reduction_pct'] = -entry['kl_to_bf16_change_pct']
        summary['by_set'][name] = entry

    # Cross-check: on prompts whose regenerated T0 answer equals the saved one, the T0/D0 replay must equal the saved replay.
    saved = {}
    with (ROOT/'research/conditional_blocks_20261201/per_prompt.csv').open(newline='') as f:
        for r in csv.DictReader(f):
            if r['arm'] == 'ddtree_24':
                saved[int(r['prompt_id'])] = (int(r['tokens']), int(r['rounds']))
    same = [q for q in data if data[q]['arms']['T0']['same_as_archive']]
    match = sum(saved[q] == (data[q]['arms']['T0']['answer_tokens'], data[q]['arms']['T0']['rounds']['D0']['24']) for q in same)
    summary['cross_check'] = {'T0_answers_same_as_archive': len(same), 'of_prompts': len(data),
                              'of_those_T0_D0_24_row_replay_equals_saved_replay': match,
                              'saved_tokens_per_round_24_rows_on_these_prompts': round(pooled([saved[q] for q in data]), 4)}
    checks = [js['switch_check'] for js in data.values()]
    summary['switch_checks_all_pass'] = all(c['T0_reproduces_installed_target'] and c['T1_changes_logits'] and c['drafter_attention_quantization_is_live'] for c in checks)
    summary['gpu_seconds'] = round(sum(r['seconds'] for js in data.values() for r in js['arms'].values()), 1)

    for name, rows in (('tokens.csv', tokens_rows), ('noise.csv', noise_rows), ('per_prompt.csv', per_prompt)):
        if rows:
            with (HERE/name).open('w', newline='') as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
    (HERE/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')

    for name, entry in summary['by_set'].items():
        print(f'== {name}: {entry["prompts"]} prompts, arms {entry["arms"]}')
        for key, row in entry['tokens'].items():
            if row['tree_rows'] in (24, 64):
                priced = f'  {row["tokens_per_s"]} tok/s ({row["tokens_per_s_gain_pct"]:+.2f}% [{row["tokens_per_s_gain_lo95"]:+.2f}, {row["tokens_per_s_gain_hi95"]:+.2f}]), {row["speedup_over_own_plain"]}x' if row['tokens_per_s'] != '' else ''
                print(f'   {key:12s} {row["tokens_per_round"]:.3f} tok/round ({row["tokens_per_round_gain_pct"]:+.2f}% [{row["gain_lo95"]:+.2f}, {row["gain_hi95"]:+.2f}]){priced}')
        for arm, row in entry['noise'].items():
            print(f'   {arm}: batched flips {row["batched_flips"]}/{row["batched_probes"]} = {row["batched_flip_pct"]}% [{row["flip_lo95"]}, {row["flip_hi95"]}], KL {row["batched_mean_kl"]}, '
                  f'by margin {row["flips_by_margin"]}; KL to BF16 {row["mean_kl_to_bf16"]}, same choice {row["same_choice_as_bf16_pct"]}%; '
                  f'packed == sequential on {row["packed_same_as_sequential"]}/{row["prompts"]}; margin<0.5 {row["margin_under_0.5_pct"]}%; slot-1 top-1 D0 {row["top1_slot1_D0_pct"]}% D1 {row["top1_slot1_D1_pct"]}%')
    print('cross-check', summary['cross_check'], 'switch checks pass', summary['switch_checks_all_pass'])


if __name__ == '__main__':
    main()
