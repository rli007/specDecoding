#!/usr/bin/env python3
"""Turn the raw per-prompt traces of cards H13 and H15 into the tables the README quotes.  CPU, no model, seconds.

Reads run_logs/weight_sparse_verify_20261201/target_v2/q*.json (written by modal_run.py) and the saved DFlash
lists.  Writes, next to this file: curves.csv, noise.json, zeros.csv, head_preview.csv, schedule.csv,
schedule_per_prompt.csv, budget.csv and summary.json.

Every choice (rule, kept fraction, schedule length) is made on the validation prompts (ids ending 5).  The
test prompts (ids ending 0, 2, 6) are scored once for the chosen configuration: `--test`.

    python research/weight_sparse_verify_20261201/analyze.py            validation only
    python research/weight_sparse_verify_20261201/analyze.py --test     also score the test prompts
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent/'draft_economy_20261201'))
sys.path.insert(0, str(HERE))
import bound  # noqa: E402
import common  # noqa: E402
from common import BASIS, ROWS, baseline_rounds, bootstrap, load, price  # noqa: E402

RAW = ROOT/'run_logs/weight_sparse_verify_20261201/target_v2'
WEIGHT_SHARE = {'resid_attn': 16777216 + 2*4194304, 'attn_out': 16777216, 'resid_mlp': 2*58720256, 'ffn_hidden': 58720256}   # weights behind each input
FFN_WEIGHTS = 3*58720256
PREVIEW_UP = (256*14336 + 256*4096)/FFN_WEIGHTS            # one projection previewed through 256 directions, plus the directions
PREVIEW_BOTH = (2*256*14336 + 256*4096)/FFN_WEIGHTS
MARGIN_BINS = (0.25, 0.5, 1.0, 2.0, 4.0)
SCHEDULES = (1, 2, 3, 4)
BUDGET = 1.5                                                # card H15: divergence allowed, as a multiple of the packing-noise divergence


def split_of(qid):
    return 'validation' if qid % 10 == 5 else 'test' if qid % 10 in (0, 2, 6, 7, 9) else 'fit'


def read_raw():
    out = {}
    for path in sorted(RAW.glob('q*.json')):
        rec = json.loads(path.read_text())
        out[rec['question_id']] = rec
    return out


def weight_fraction(name):
    """Share of the model's FFN weights a thinned pass streams, or None when it is not an FFN saving."""
    kind, _, value = name.partition('@')
    value = float(value)
    if kind in ('gate_tok', 'gate_win'):
        return 1/3 + 2*value/3
    if kind == 'lr_u':
        return 1/3 + PREVIEW_UP + 2*value/3
    if kind == 'lr_gu':
        return PREVIEW_BOTH + value
    if kind in ('oracle', 'prefix_all', 'prompt', 'static', 'prefix_all_blk'):
        return value
    if kind == 'skipffn':
        return 1 - value/32
    return None


def round_ms(name, parts):
    """(ms of a round with this variant, note).  Attention removal is priced as the whole attention side of a layer: an upper bound on the saving."""
    full, attn, half, rest, draft = parts
    kind, _, value = name.partition('@')
    if kind == 'skipattn':
        k = float(value)
        ffn_only = full - attn                                   # nothing compiled without attention; grant the whole attention side
        return (price.LAYERS - k)*full + k*ffn_only + rest + draft, 'upper bound: attention side removed entirely'
    fraction = weight_fraction(name)
    if kind == 'skipffn':
        k = float(value)
        return (price.LAYERS - k)*full + k*attn + rest + draft, 'compiled attention-only layer'
    return price.LAYERS*(attn + bound.ffn_ms(fraction, full, attn, half)) + rest + draft, 'straight line through the compiled FFN points'


def pooled(records, getter):
    ones = total = 0
    for rec in records:
        for w in rec['windows']:
            s = getter(w)
            ones += s.count('1')
            total += len(s)
    return (ones/total if total else None), total


def curves(raw, split, parts):
    recs = [r for q, r in raw.items() if split_of(q) == split]
    rows = []
    if not recs:
        return rows
    base_ms = price.LAYERS*parts[0] + parts[3] + parts[4]
    for name in recs[0]['variants']:
        agree, n = pooled(recs, lambda w: w['agree'][name])
        early, _ = pooled(recs, lambda w: w['agree'][name][:6])
        late, _ = pooled(recs, lambda w: w['agree'][name][6:])
        kls = [v for r in recs for w in r['windows'] for v in w['kl'][name]]
        ratios = [v for r in recs for w in r['windows'] for v in w['ratio'][name]]
        big = sum(1 for r in recs for w in r['windows'] for ok, m in zip(w['agree'][name], w['control_margin']) if ok == '0' and m > 1.0)
        firsts = []
        for r in recs:
            for w in r['windows']:
                if w['length'] == 12:
                    s = w['agree'][name]
                    firsts.append(s.index('0') if '0' in s else 12)
        whole = whole_kl = None
        if name in recs[0]['whole']['agree']:
            whole = sum(r['whole']['agree'][name].count('1') for r in recs)/sum(len(r['whole']['agree'][name]) for r in recs)
            whole_kl = statistics.fmean(v for r in recs for v in r['whole']['kl'][name])
        fraction = weight_fraction(name)
        ms, note = round_ms(name, parts)
        rows.append({'split': split, 'variant': name, 'rule': name.partition('@')[0], 'value': float(name.partition('@')[2]),
                     'ffn_weight_fraction': '' if fraction is None else round(fraction, 4),
                     'round_ms': round(ms, 2), 'gain_pct_if_acceptance_unchanged': round(100*(base_ms/ms - 1), 2), 'price_note': note,
                     'agreement_with_full_target': round(agree, 5), 'disagreement_pct': round(100*(1 - agree), 3), 'positions': n,
                     'disagreement_pct_offsets_0_5': round(100*(1 - early), 3), 'disagreement_pct_offsets_6_11': round(100*(1 - late), 3),
                     'mean_kl_nats': round(statistics.fmean(kls), 5), 'median_kl_nats': round(statistics.median(kls), 5),
                     'flips_at_margin_above_1_pct': round(100*big/n, 3),
                     'choice_at_least_half_as_likely_pct': round(100*sum(v >= 0.5 for v in ratios)/len(ratios), 3),
                     'windows_of_12': len(firsts), 'windows_with_no_disagreement_pct': round(100*sum(f == 12 for f in firsts)/len(firsts), 2),
                     'whole_answer_agreement': '' if whole is None else round(whole, 5),
                     'whole_answer_mean_kl_nats': '' if whole_kl is None else round(whole_kl, 5)})
    return rows


def noise(raw, split):
    recs = [r for q, r in raw.items() if split_of(q) == split]
    if not recs:
        return {}
    ctrl, n = pooled(recs, lambda w: w['control_matches_sequential'])
    ctrl_float, _ = pooled(recs, lambda w: w['control_matches_sequential_float'])
    whole = sum(r['whole']['control_matches_sequential'].count('1') for r in recs)/sum(len(r['whole']['control_matches_sequential']) for r in recs)
    bf16 = sum(r['bf16']['matches_sequential'].count('1') for r in recs)/sum(len(r['bf16']['matches_sequential']) for r in recs)
    tokens = sum(r['answer_tokens'] for r in recs)
    kls = [v for r in recs for w in r['windows'] for v in w['kl_sequential_to_control']]
    # How likely the sequential pass finds the windowed pass's choice, relative to its own (from the saved top 16).
    ratios, big = [], 0
    edges = (0.0,) + MARGIN_BINS + (float('inf'),)
    bins = [[0, 0] for _ in range(len(edges) - 1)]
    for r in recs:
        for w in r['windows']:
            for i, (choice, ok, margin) in enumerate(zip(w['control'], w['control_matches_sequential_float'], w['control_margin'])):
                ids, logits = r['sequential_top_ids'][w['start'] + 1 + i], r['sequential_top_logits'][w['start'] + 1 + i]
                ratios.append(math.exp(logits[ids.index(choice)] - logits[0]) if choice in ids else 0.0)
                gap = logits[0] - logits[1]
                k = next(j for j in range(len(edges) - 1) if gap <= edges[j + 1])
                bins[k][0] += ok == '0'
                bins[k][1] += 1
                big += ok == '0' and gap > 1.0
    probes = {}
    for key in ('alone', 'batched'):
        flags = ''.join(r['packing_probes'][f'{key}_matches'] for r in recs)
        change = [v for r in recs for v in r['packing_probes'][f'{key}_max_logit_change']]
        probes[key] = {'steps': len(flags), 'same_choice_as_sequential': round(flags.count('1')/len(flags), 5),
                       'median_largest_logit_change': round(statistics.median(change), 4), 'largest_logit_change': round(max(change), 4)}
    return {'split': split, 'prompts': len(recs), 'window_positions': n,
            'sequential_rerun_matches_archive': round(sum(r['sequential_matches_archive'] for r in recs)/tokens, 5),
            'sequential_float_logits_match_archive': round(sum(r['sequential_float_matches_archive'] for r in recs)/tokens, 5),
            'full_target_in_windows_matches_archive': round(ctrl, 5),
            'full_target_in_windows_matches_sequential': round(ctrl_float, 5),
            'packing_flips_pct': round(100*(1 - ctrl_float), 3),
            'packing_flips_at_margin_above_1_pct': round(100*big/n, 3),
            'packing_choice_at_least_half_as_likely_pct': round(100*sum(v >= 0.5 for v in ratios)/len(ratios), 3),
            'full_target_whole_sequence_matches_archive': round(whole, 5),
            'bf16_target_matches_archive': round(bf16, 5),
            'packing_mean_kl_nats': round(statistics.fmean(kls), 5), 'packing_median_kl_nats': round(statistics.median(kls), 5),
            'whole_sequence_mean_kl_nats': round(statistics.fmean(v for r in recs for v in r['whole']['kl_sequential_to_control']), 5),
            'bf16_mean_kl_nats': round(statistics.fmean(v for r in recs for v in r['bf16']['kl_sequential_to_bf16']), 5),
            'same_step_again': probes,
            'packing_flips_by_sequential_margin': [{'margin_up_to': edges[k + 1] if edges[k + 1] != float('inf') else 'more', 'flips': b[0], 'positions': b[1]}
                                                   for k, b in enumerate(bins)]}


def zeros(raw, split):
    recs = [r for q, r in raw.items() if split_of(q) == split]
    rows = []
    if not recs:
        return rows, {}
    table = {}
    for kind in recs[0]['exact_zero_share']:
        for window in recs[0]['exact_zero_share'][kind]:
            per_layer = []
            for layer in range(32):
                values = [r['exact_zero_share'][kind][window][layer] for r in recs if r['exact_zero_share'][kind][window][layer] is not None]
                per_layer.append(statistics.fmean(values) if values else None)
            mean = statistics.fmean(v for v in per_layer if v is not None)
            table[(kind, window)] = mean
            rows.append({'split': split, 'input': kind, 'rows_in_pass': int(window), 'zero_for_every_row_share': round(mean, 5),
                         'lowest_layer_share': round(min(v for v in per_layer if v is not None), 5),
                         'highest_layer_share': round(max(v for v in per_layer if v is not None), 5)})
    total = sum(WEIGHT_SHARE.values())
    skippable = {w: round(sum(WEIGHT_SHARE[k]*table[(k, w)] for k in WEIGHT_SHARE)/total, 5) for w in ('1', '4', '12', '24')}
    return rows, skippable


def head_preview(raw, split):
    recs = [r for q, r in raw.items() if split_of(q) == split]
    rows = []
    for kind in (recs[0]['head_preview_rank_of_winner'] if recs else {}):
        for rank in recs[0]['head_preview_rank_of_winner'][kind]:
            ranks = [x for r in recs for x in r['head_preview_rank_of_winner'][kind][rank]]
            row = {'split': split, 'basis': kind, 'directions': int(rank), 'decisions': len(ranks)}
            for top in (1, 8, 64, 256, 1024, 4096):
                row[f'winner_in_preview_top_{top}_pct'] = round(100*sum(x < top for x in ranks)/len(ranks), 3)
            row['worst_rank'] = max(ranks)
            rows.append(row)
    return rows


def flags(rec, name):
    out = {}
    for w in rec['windows']:
        for i, c in enumerate(w['agree'][name]):
            out.setdefault(w['start'] + i, {})[i] = c == '1'
    return out


def simulate(rec, rounds_at, name, m):
    """One prompt under `m` provisional rounds per full round.  Returns (tokens, provisional rounds, [rows of each full round])."""
    n = len(rec['archive'])
    ok = flags(rec, name)
    provisional, full_rows, o = 0, [], 0
    while o < n:
        x, wrong = o, None
        for _ in range(m):
            if x >= n:
                break
            a = rounds_at[x]
            provisional += 1
            if wrong is None:
                for j in range(x, min(x + a + 1, n - 1)):          # predictions this round commits: tokens x+1 .. x+a+1
                    seen = ok.get(j)
                    if seen is None:
                        continue
                    offset = min(seen, key=lambda k: abs(k - (j - o)))
                    if not seen[offset]:
                        wrong = j
                        break
            x = min(n, x + 1 + a)                                  # the (possibly wrong) provisional stream moves on
        carried = (wrong + 1 - o) if wrong is not None else (x - o)
        full_rows.append(ROWS + max(1, carried))
        if wrong is not None:
            o = wrong + 1                                          # the full pass supplies its own token there
        elif x >= n:
            o = n
        else:
            o = min(n, x + 1 + rounds_at[x])                       # the full round's own tree counts
    return n, provisional, full_rows


def schedule(raw, lists, split, parts):
    recs = [raw[q] for q in sorted(raw) if split_of(q) == split]
    if not recs:
        return [], []
    draft = parts[4]
    verify = price.verify_ms(BASIS, ROWS)[0]
    per_prompt, rows, accepts, base = [], [], {}, {}
    for rec in recs:
        q = rec['question_id']
        assert lists[q]['tokens'] == rec['archive'], f'saved lists and trace disagree on the answer of {q}'
        table = {}
        for offset in range(len(rec['archive'])):
            tree = common.dtr.best_first_tree(lists[q]['lp'][offset], ROWS - 1)
            table[offset] = common.dtr.accepted_drafts(lists[q]['ids'][offset], tree, rec['archive'][offset + 1:])
        accepts[q] = table
        base[q] = (len(rec['archive']), len(baseline_rounds(lists[q]))*(verify + draft))
        per_prompt.append({'split': split, 'prompt_id': q, 'arm': 'baseline', 'm': 0, 'tokens': base[q][0], 'ms': round(base[q][1], 3)})

    def rate(items):
        return 1000*sum(t for t, _ in items)/sum(ms for _, ms in items)

    for name in recs[0]['variants']:
        if weight_fraction(name) is None:
            continue
        provisional_ms, _ = round_ms(name, parts)
        for m in SCHEDULES:
            got = {}
            for rec in recs:
                q = rec['question_id']
                n, provisional, full_rows = simulate(rec, accepts[q], name, m)
                ms = provisional*provisional_ms + sum(price.verify_ms(BASIS, min(64, r))[0] + draft for r in full_rows)
                got[q] = (n, ms)
                per_prompt.append({'split': split, 'prompt_id': q, 'arm': name, 'm': m, 'tokens': n, 'ms': round(ms, 3)})
            paired = [(got[q], base[q]) for q in sorted(got)]
            gain = 100*(rate([a for a, _ in paired])/rate([b for _, b in paired]) - 1)
            lo, hi = bootstrap(paired, lambda items: 100*(rate([a for a, _ in items])/rate([b for _, b in items]) - 1), resamples=2000)
            rows.append({'split': split, 'variant': name, 'provisional_rounds_per_full': m,
                         'provisional_round_ms': round(provisional_ms, 2), 'tokens_per_s': round(rate([a for a, _ in paired]), 3),
                         'baseline_tokens_per_s': round(rate([b for _, b in paired]), 3), 'gain_pct': round(gain, 2),
                         'gain_lo95': round(lo, 2), 'gain_hi95': round(hi, 2), 'prompts': len(paired),
                         'deployable': name.partition('@')[0] != 'oracle'})
    return rows, per_prompt


def budget(curve_rows, noise_by_split):
    """Card H15: each variant's divergence as a multiple of the packing-noise divergence of the same prompts."""
    rows = []
    for r in curve_rows:
        floor = noise_by_split[r['split']]
        rows.append({'split': r['split'], 'variant': r['variant'], 'deployable': r['rule'] != 'oracle',
                     'mean_kl_nats': r['mean_kl_nats'], 'packing_mean_kl_nats': floor['packing_mean_kl_nats'],
                     'kl_over_packing_kl': round(r['mean_kl_nats']/floor['packing_mean_kl_nats'], 3),
                     'disagreement_pct': r['disagreement_pct'], 'packing_flips_pct': floor['packing_flips_pct'],
                     'flips_at_margin_above_1_pct': r['flips_at_margin_above_1_pct'],
                     'packing_flips_at_margin_above_1_pct': floor['packing_flips_at_margin_above_1_pct'],
                     'within_budget': r['mean_kl_nats'] <= BUDGET*floor['packing_mean_kl_nats'],
                     'round_ms': r['round_ms'], 'gain_pct_if_acceptance_unchanged': r['gain_pct_if_acceptance_unchanged'], 'price_note': r['price_note']})
    return rows


def union(split):
    """The supplementary run: how much of the FFN the rows of one pass need between them, and what one shared set costs."""
    recs = [json.loads(p.read_text()) for p in sorted(RAW.glob('union_q*.json'))]
    recs = [r for r in recs if split_of(r['question_id']) == split]
    share_rows, shared_rows = [], []
    if not recs:
        return share_rows, shared_rows
    for name in recs[0]['union_share']:
        row = {'split': split, 'variant': name, 'prompts': len(recs)}
        for group in recs[0]['union_share'][name]:
            row[f'neurons_needed_by_{group}_rows_pct'] = round(100*statistics.fmean(r['union_share'][name][group] for r in recs), 2)
        share_rows.append(row)
    for rows_in_pass in ('12', '4'):
        floor = statistics.fmean(v for r in recs for w in r['passes'][rows_in_pass] for v in w['kl_sequential_to_control'])
        flips = [c for r in recs for w in r['passes'][rows_in_pass] for c in w['control_matches_sequential_float']]
        for name in recs[0]['variants']:
            agree = [c for r in recs for w in r['passes'][rows_in_pass] for c in w['agree'][name]]
            kls = statistics.fmean(v for r in recs for w in r['passes'][rows_in_pass] for v in w['kl'][name])
            shared_rows.append({'split': split, 'rows_in_pass': int(rows_in_pass), 'variant': name, 'one_set_for_the_pass': name.partition('@')[0].endswith('_win'),
                                'disagreement_pct': round(100*agree.count('0')/len(agree), 3), 'mean_kl_nats': round(kls, 5),
                                'packing_mean_kl_nats': round(floor, 5), 'kl_over_packing_kl': round(kls/floor, 3),
                                'packing_flips_pct': round(100*flips.count('0')/len(flips), 3), 'positions': len(agree)})
    return share_rows, shared_rows


def write(name, rows):
    if not rows:
        return
    with (HERE/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true', help='also score the test prompts (once per card)')
    args = ap.parse_args()
    raw = read_raw()
    if not raw:
        raise SystemExit(f'no traces in {RAW}')
    splits = ['validation'] + (['test'] if args.test else [])
    lists = {r['question_id']: r for r in load()}
    full, attn, half = bound.layer_points()
    parts = (full, attn, half, price.PARTS[BASIS][ROWS][1], price.dflash_draft_ms(BASIS, 13)[0])
    all_curves, all_zeros, all_preview, all_schedule, all_prompts = [], [], [], [], []
    summary = {'basis': BASIS.label, 'prompts': {s: sorted(q for q in raw if split_of(q) == s) for s in splits}, 'noise': {}, 'skippable_weight_share': {}}
    for split in splits:
        all_curves += curves(raw, split, parts)
        summary['noise'][split] = noise(raw, split)
        z, skippable = zeros(raw, split)
        all_zeros += z
        summary['skippable_weight_share'][split] = skippable
        all_preview += head_preview(raw, split)
        s, p = schedule(raw, lists, split, parts)
        all_schedule += s
        all_prompts += p
    all_budget = budget(all_curves, summary['noise'])
    all_union, all_shared = [], []
    for split in splits:
        u, s = union(split)
        all_union += u
        all_shared += s
    write('union.csv', all_union)
    write('shared_set.csv', all_shared)
    for name, rows in (('curves.csv', all_curves), ('zeros.csv', all_zeros), ('head_preview.csv', all_preview), ('schedule.csv', all_schedule),
                       ('schedule_per_prompt.csv', all_prompts), ('budget.csv', all_budget)):
        write(name, rows)
    (HERE/'noise.json').write_text(json.dumps(summary['noise'], indent=2) + '\n')
    # Card H13, lossless arm: the best deployable schedule, chosen on validation.
    valid = [r for r in all_schedule if r['split'] == 'validation' and r['deployable']]
    if valid:
        best = max(valid, key=lambda r: r['gain_pct'])
        summary['h13_best_schedule_on_validation'] = best
        if args.test:
            summary['h13_best_schedule_scored_on_test'] = next(r for r in all_schedule if r['split'] == 'test' and r['variant'] == best['variant']
                                                               and r['provisional_rounds_per_full'] == best['provisional_rounds_per_full'])
    half_rows = [r for r in all_curves if r['split'] == 'validation' and r['ffn_weight_fraction'] != '' and r['value'] <= 0.5
                 and r['rule'] not in ('oracle', 'skipffn')]
    if half_rows:
        summary['h13_best_deployable_at_half_or_fewer_neurons_validation'] = min(half_rows, key=lambda r: r['disagreement_pct'])
        whole = [r for r in half_rows if r['whole_answer_agreement'] != '']
        if whole:
            summary['h13_best_whole_answer_at_half_or_fewer_neurons_validation'] = max(whole, key=lambda r: r['whole_answer_agreement'])
    # Card H15: the cheapest deployable variant inside the noise budget, chosen on validation.
    inside = [r for r in all_budget if r['split'] == 'validation' and r['deployable'] and r['within_budget']]
    summary['h15_budget_multiple'] = BUDGET
    summary['h15_inside_budget_validation'] = sorted(inside, key=lambda r: -r['gain_pct_if_acceptance_unchanged'])
    if inside:
        best = max(inside, key=lambda r: r['gain_pct_if_acceptance_unchanged'])
        summary['h15_chosen_on_validation'] = best
        if args.test:
            summary['h15_chosen_scored_on_test'] = next(r for r in all_budget if r['split'] == 'test' and r['variant'] == best['variant'])
    (HERE/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    for split in splits:
        nz = summary['noise'][split]
        print(f'\n[{split}] {nz["prompts"]} prompts, {nz["window_positions"]} window positions.')
        print(f'  packing noise (windowed full target vs sequential): flips {nz["packing_flips_pct"]:.2f}%, at margin > 1: {nz["packing_flips_at_margin_above_1_pct"]:.2f}%, '
              f'KL mean {nz["packing_mean_kl_nats"]:.4f} median {nz["packing_median_kl_nats"]:.4f}; BF16 vs NF4 KL {nz["bf16_mean_kl_nats"]:.4f}, BF16 matches archive {100*nz["bf16_target_matches_archive"]:.2f}%')
        print('  the same step again:', nz['same_step_again'])
        print('  exact-zero weight share skippable, by rows in the pass:', summary['skippable_weight_share'][split])
        print('  variant              FFN wts  round ms  gain%   disagree%  >1 margin%  KL mean  KL/floor  half-likely%  whole agree')
        for r, b in zip([c for c in all_curves if c['split'] == split], [x for x in all_budget if x['split'] == split]):
            print(f'  {r["variant"]:20s} {str(r["ffn_weight_fraction"]):>7s}  {r["round_ms"]:7.2f}  {r["gain_pct_if_acceptance_unchanged"]:+6.2f}   {r["disagreement_pct"]:7.2f}   {r["flips_at_margin_above_1_pct"]:7.2f}   '
                  f'{r["mean_kl_nats"]:7.4f}  {b["kl_over_packing_kl"]:7.2f}   {r["choice_at_least_half_as_likely_pct"]:7.2f}      {r["whole_answer_agreement"]}')
    for r in all_union:
        print('union', r)
    for r in all_shared:
        if r['one_set_for_the_pass']:
            print(f'  one set for a pass of {r["rows_in_pass"]:2d} rows: {r["variant"]:16s} disagree {r["disagreement_pct"]:6.2f}%  KL {r["mean_kl_nats"]:.4f}  = {r["kl_over_packing_kl"]:.2f} x floor ({r["packing_mean_kl_nats"]:.4f})')
    for key in ('h13_best_schedule_on_validation', 'h13_best_schedule_scored_on_test', 'h15_chosen_on_validation', 'h15_chosen_scored_on_test'):
        if key in summary:
            print(f'\n{key}: {summary[key]}')


if __name__ == '__main__':
    main()
