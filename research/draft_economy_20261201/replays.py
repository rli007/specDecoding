#!/usr/bin/env python3
"""Three offline tests of cheaper drafting on the saved NF4 top-32 lists (card H10).  CPU, about a minute.

  (a) forecast rows   how often does a round end at a preselected (end node, correction token) pair?
  (b) reuse           after a correction, build the next tree from the previous block's remaining positions
                      and skip the drafter pass for that round
  (c) shortlist       score only a shortlist of tokens in the drafter's output head

Baseline in every test: DFlash + DDTree with 24 rows on the same prompts, in this script.  Prices come from
lab/price.py on the reference system (NF4, 32 GB/s).  Tokens per round are pooled (total tokens / total rounds).

    OMP_NUM_THREADS=1 python research/draft_economy_20261201/replays.py
"""
from __future__ import annotations

import csv
import heapq
import json
import math
from collections import Counter

from common import BASIS, HERE, ROWS, baseline_rounds, bootstrap, dtr, fold, load, price, prices

VOCAB = 128256
FORECAST_PAIRS = (1, 3, 6, 12, 24)
SHORTLISTS = (2000, 4000, 8000, 16000, 32000)
GATES = (0.0, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)      # expected accepted drafts of the reused tree's best chain


# ---------------------------------------------------------------- (a) forecast rows

def forecast_pairs(rec, offset, tree, most):
    """The `most` likeliest (node, rank at the next slot) pairs that are NOT tree edges, by the drafter's own scores."""
    lp = rec['lp'][offset]
    heap = []
    for node in [()] + sorted(tree):
        d = len(node)
        if d >= len(lp):
            continue
        base = dtr.path_score(lp, node)
        for r in range(len(lp[d])):
            if node + (r,) in tree:
                continue
            heap.append((base + lp[d][r], node, r))
            break                                   # ranks are sorted: the first non-edge rank is this node's best pair;
    # expand lazily so that a node can contribute several pairs in score order
    heap = [(-s, node, r) for s, node, r in heap]
    heapq.heapify(heap)
    out = []
    while heap and len(out) < most:
        neg, node, r = heapq.heappop(heap)
        out.append((node, r))
        d = len(node)
        nxt = r + 1
        while nxt < len(lp[d]) and node + (nxt,) in tree:
            nxt += 1
        if nxt < len(lp[d]):
            heapq.heappush(heap, (-(dtr.path_score(lp, node) + lp[d][nxt]), node, nxt))
    return out


def forecast(records):
    hits, rounds, in_list = Counter(), 0, 0
    per_prompt = []
    for rec in records:
        tokens = rec['tokens']
        mine = Counter()
        n_rounds = 0
        for offset, a in baseline_rounds(rec):
            end = offset + 1 + a                      # index of the correction token
            if end >= len(tokens) or a >= len(rec['ids'][offset]):
                continue                              # the answer ended, or the path used every slot
            n_rounds += 1
            tree = dtr.best_first_tree(rec['lp'][offset], ROWS - 1)
            ids = rec['ids'][offset]
            node = tuple(ids[d].index(tokens[offset + 1 + d]) for d in range(a))
            slot = ids[a]
            if tokens[end] not in slot:
                continue
            in_list += 1
            rank = slot.index(tokens[end])
            pairs = forecast_pairs(rec, offset, tree, max(FORECAST_PAIRS))
            for k in FORECAST_PAIRS:
                if (node, rank) in pairs[:k]:
                    mine[k] += 1
        rounds += n_rounds
        hits.update(mine)
        per_prompt.append((n_rounds, dict(mine)))
    verify, draft, _ = prices()
    rows_out = []
    for k in FORECAST_PAIRS:
        coverage = hits[k]/rounds
        lo, hi = bootstrap(per_prompt, lambda items, k=k: sum(m.get(k, 0) for _, m in items)/max(1, sum(n for n, _ in items)))
        for per_forecast in (4, 12):                  # rows one forecast needs: 4 is generous, 12 is a whole block
            rows = ROWS + k*per_forecast
            v, note = price.verify_ms(BASIS, rows)
            if v is None:
                gain = None
            else:
                # Grant a covered round a free, full-quality next draft and unchanged tokens per round.
                gain = 100*((verify + draft)/(v + draft*(1 - coverage)) - 1)
            rows_out.append({'pairs': k, 'coverage_of_rounds': round(coverage, 4), 'coverage_lo95': round(lo, 4), 'coverage_hi95': round(hi, 4),
                             'rows_per_forecast': per_forecast, 'total_rows': rows, 'verify_ms': None if v is None else round(v, 2),
                             'gain_pct_if_forecasts_were_perfect': None if gain is None else round(gain, 2), 'price_note': note})
    return {'rounds_with_a_correction': rounds, 'correction_in_top32_share': round(in_list/rounds, 4), 'table': rows_out}


# ---------------------------------------------------------------- (b) reuse instead of redraft

def chain_expectation(lp):
    """Expected accepted drafts of the best chain under the drafter's own probabilities."""
    total, running = 0.0, 0.0
    for slot in lp:
        running += slot[0]
        total += math.exp(running)
    return total


def reuse_replay(rec, gate):
    """gate=None: never reuse (baseline).  Else reuse whenever the reused chain's expectation is at least `gate`."""
    tokens, offset = rec['tokens'], 0
    fresh = reused = reused_tokens = 0
    source = None                                     # (block offset, first unused slot) of the last fresh block
    while offset < len(tokens):
        use = None
        if gate is not None and source is not None:
            block, first = source
            lp = rec['lp'][block][first:]
            if lp and chain_expectation(lp) >= gate:
                use = (rec['ids'][block][first:], lp)
        if use is None:
            ids, lp = rec['ids'][offset], rec['lp'][offset]
            block, first = offset, 0
            fresh += 1
        else:
            ids, lp = use
            reused += 1
        tree = dtr.best_first_tree(lp, ROWS - 1)
        a = dtr.accepted_drafts(ids, tree, tokens[offset + 1:])
        if use is not None:
            reused_tokens += 1 + a
        first += 1 + a                                # slots consumed: the accepted drafts and the correction's slot
        source = (block, first) if first < len(rec['ids'][block]) else None
        offset += 1 + a
    return {'tokens': len(tokens), 'fresh': fresh, 'reused': reused, 'reused_tokens': reused_tokens}


def reuse(records):
    verify, draft, _ = prices()

    def rate(items):
        tokens = sum(i['tokens'] for i in items)
        return 1000*tokens/(sum(i['fresh'] for i in items)*(verify + draft) + sum(i['reused'] for i in items)*verify)

    base = [reuse_replay(r, None) for r in records]
    table, runs = [], {}
    for gate in GATES:
        runs[gate] = [reuse_replay(r, gate) for r in records]
        got = runs[gate]
        n_reused = sum(i['reused'] for i in got)
        paired = list(zip(got, base))
        lo, hi = bootstrap(paired, lambda items: 100*(rate([a for a, _ in items])/rate([b for _, b in items]) - 1))
        table.append({'gate_expected_drafts': gate, 'reused_rounds': n_reused, 'fresh_rounds': sum(i['fresh'] for i in got),
                      'tokens_per_reused_round': round(sum(i['reused_tokens'] for i in got)/n_reused, 3) if n_reused else None,
                      'tokens_per_s': round(rate(got), 3), 'gain_pct': round(100*(rate(got)/rate(base) - 1), 2),
                      'gain_lo95': round(lo, 2), 'gain_hi95': round(hi, 2)})
    # Out of fold: choose the gate on the other four folds, score the fifth.
    chosen, held = {}, []
    for f in range(5):
        fit = [i for i, r in enumerate(records) if fold(r['question_id']) != f]
        best = max(GATES, key=lambda g: rate([runs[g][i] for i in fit])/rate([base[i] for i in fit]))
        chosen[f] = best
        held += [(runs[best][i], base[i]) for i, r in enumerate(records) if fold(r['question_id']) == f]
    gain = 100*(rate([a for a, _ in held])/rate([b for _, b in held]) - 1)
    lo, hi = bootstrap(held, lambda items: 100*(rate([a for a, _ in items])/rate([b for _, b in items]) - 1))
    base_tokens = sum(i['tokens'] for i in base)/sum(i['fresh'] for i in base)
    return {'baseline_tokens_per_round': round(base_tokens, 4), 'baseline_tokens_per_s': round(rate(base), 3),
            'break_even_tokens_in_a_reused_round': round(base_tokens*verify/(verify + draft), 3),
            'table': table, 'gate_chosen_per_fold': chosen, 'out_of_fold_gain_pct': round(gain, 2),
            'out_of_fold_lo95': round(lo, 2), 'out_of_fold_hi95': round(hi, 2)}


# ---------------------------------------------------------------- (c) head shortlist

def list_counts(rec):
    c = Counter()
    for block in rec['ids']:
        for slot in block:
            c.update(slot)
    return c


def shortlist_replay(rec, frequent):
    """Drop every candidate outside `frequent` + tokens this answer has already committed.  Returns (tokens, rounds, mean shortlist size)."""
    tokens, offset, rounds = rec['tokens'], 0, 0
    seen, sizes = set(), 0
    while offset < len(tokens):
        seen.update(tokens[:offset + 1])
        ids, lp = [], []
        for slot_ids, slot_lp in zip(rec['ids'][offset], rec['lp'][offset]):
            kept = [(t, p) for t, p in zip(slot_ids, slot_lp) if t in frequent or t in seen]
            kept += [(-1, float('-inf'))]*(len(slot_ids) - len(kept))        # keep the lists rectangular
            ids.append([t for t, _ in kept])
            lp.append([p for _, p in kept])
        tree = dtr.best_first_tree(lp, ROWS - 1)
        a = dtr.accepted_drafts(ids, tree, tokens[offset + 1:])
        sizes += len(frequent | seen)
        offset += 1 + a
        rounds += 1
    return len(tokens), rounds, sizes/rounds


def shortlist(records, head_ms):
    verify, draft, _ = prices()
    counts = [list_counts(r) for r in records]
    base = [(len(r['tokens']), len(baseline_rounds(r))) for r in records]
    table = []
    per_prompt_csv = [{'prompt_id': r['question_id'], 'arm': 'ddtree24', 'tokens': t, 'rounds': n} for r, (t, n) in zip(records, base)]
    for size in SHORTLISTS:
        got = [None]*len(records)
        for f in range(5):
            pool = Counter()
            for r, c in zip(records, counts):
                if fold(r['question_id']) != f:
                    pool.update(c)                  # frequency table from the other four folds only
            frequent = {t for t, _ in pool.most_common(size)}
            for i, r in enumerate(records):
                if fold(r['question_id']) == f:
                    got[i] = shortlist_replay(r, frequent)
        mean_size = sum(g[2]*g[1] for g in got)/sum(g[1] for g in got)
        draft_short = draft - head_ms*(1 - mean_size/VOCAB)

        def rate(items, d):
            return 1000*sum(t for t, _ in items)/(sum(n for _, n in items)*(verify + d))

        mine = [(g[0], g[1]) for g in got]
        paired = list(zip(mine, base))
        gain = 100*(rate(mine, draft_short)/rate(base, draft) - 1)
        lo, hi = bootstrap(paired, lambda items: 100*(rate([a for a, _ in items], draft_short)/rate([b for _, b in items], draft) - 1))
        tpr, tpr_base = sum(t for t, _ in mine)/sum(n for _, n in mine), sum(t for t, _ in base)/sum(n for _, n in base)
        table.append({'frequent_tokens': size, 'mean_shortlist_size': round(mean_size, 1), 'tokens_per_round': round(tpr, 4),
                      'baseline_tokens_per_round': round(tpr_base, 4), 'tokens_per_round_change_pct': round(100*(tpr/tpr_base - 1), 2),
                      'draft_ms': round(draft_short, 3), 'gain_pct': round(gain, 2), 'gain_lo95': round(lo, 2), 'gain_hi95': round(hi, 2)})
        per_prompt_csv += [{'prompt_id': r['question_id'], 'arm': f'shortlist{size}', 'tokens': g[0], 'rounds': g[1]} for r, g in zip(records, got)]
    with (HERE/'shortlist_per_prompt.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(per_prompt_csv[0]))
        w.writeheader()
        w.writerows(per_prompt_csv)
    distinct = len(set().union(*counts))
    return {'distinct_tokens_in_all_saved_lists': distinct, 'head_ms': head_ms, 'table': table,
            'note': 'the frequency table is counted on four folds of 16 prompts; a corpus table would be larger. Prompt tokens are not in the shortlist here.'}


def main():
    records = load()
    anatomy = json.loads((HERE/'anatomy.json').read_text())
    out = {'basis': BASIS.label, 'rows': ROWS, 'prompts': len(records), 'source': 'run_logs/dflash_topk_sphinx_20261113/topk.pt',
           'forecast': forecast(records), 'reuse': reuse(records), 'shortlist': shortlist(records, anatomy['head_ms'])}
    (HERE/'replays.json').write_text(json.dumps(out, indent=2) + '\n')
    for name in ('forecast', 'reuse', 'shortlist'):
        with (HERE/f'{name}.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(out[name]['table'][0]))
            w.writeheader()
            w.writerows(out[name]['table'])
    fc = out['forecast']
    print(f'(a) forecast: {fc["rounds_with_a_correction"]} rounds; correction in the top-32 list {100*fc["correction_in_top32_share"]:.1f}%')
    for r in fc['table']:
        print(f'    {r["pairs"]:2d} pairs x {r["rows_per_forecast"]:2d} rows: coverage {100*r["coverage_of_rounds"]:5.1f}%  rows {r["total_rows"]:3d}  '
              f'gain if perfect {r["gain_pct_if_forecasts_were_perfect"]}%')
    ru = out['reuse']
    print(f'(b) reuse: baseline {ru["baseline_tokens_per_round"]} tokens/round; a reused round must commit {ru["break_even_tokens_in_a_reused_round"]}')
    for r in ru['table']:
        print(f'    gate {r["gate_expected_drafts"]:3.1f}: {r["reused_rounds"]:5d} reused rounds, {r["tokens_per_reused_round"]} tokens each, gain {r["gain_pct"]:+.2f}% [{r["gain_lo95"]:+.2f}, {r["gain_hi95"]:+.2f}]')
    print(f'    out of fold: {ru["out_of_fold_gain_pct"]:+.2f}% [{ru["out_of_fold_lo95"]:+.2f}, {ru["out_of_fold_hi95"]:+.2f}], gates {ru["gate_chosen_per_fold"]}')
    sl = out['shortlist']
    print(f'(c) shortlist: {sl["distinct_tokens_in_all_saved_lists"]} distinct tokens appear in any saved list')
    for r in sl['table']:
        print(f'    {r["frequent_tokens"]:6d} frequent: mean size {r["mean_shortlist_size"]:8.1f}  tokens/round {r["tokens_per_round_change_pct"]:+.2f}%  gain {r["gain_pct"]:+.2f}% [{r["gain_lo95"]:+.2f}, {r["gain_hi95"]:+.2f}]')


if __name__ == '__main__':
    main()
