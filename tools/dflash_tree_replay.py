"""Offline DDTree-style replay of DFlash draft trees from precomputed top-k lists.

Input is `topk.pt` from `tools/future_feature_probe.py --phase topk` (one frozen
DFlash block pass per reference position, top-k ids + log-probs per block slot).

Protocol matches experiment E43: greedy replay against sequential BF16 target
references. A round's appended tokens = the known root + the longest tree path
whose tokens equal the reference continuation; the next root is the reference
token after that path. This is an oracle-feature replay (the drafter always
sees sequential reference features), not a live decoder.

Tree rule follows DDTree (Ringel & Romano, arXiv 2604.12989): the drafter's
per-position distributions are treated as independent marginals; nodes are
taken best-first by summed log-probability until the node budget is spent.
One drafter pass per round; no parent conditioning. `rows` below counts the
root, so rows = draft nodes + 1 = the target verification width N.

Sphinx pricing joins acceptance to the calibrated Voyager target costs
(research/fig2_sphinx_calibrated_20261103/fig2_panel_b.csv, db08440,
Llama-3.1-8B, 64 GB/s). The DFlash drafter pass comes from
`profile_dflash_drafter.py` beside that table (runs/dflash_block_<p>_b13_c5,
complete drafter + shared lm_head + log-softmax, block 13, carry 5). If a
compile is missing, the labelled pre-compile estimate is used instead.
Top-k lists from another target's drafter (tools/sd_targets.py) are replayed
for acceptance only: there are no cost tables for them yet.
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIG2 = ROOT/'research/fig2_sphinx_calibrated_20261103'
PANEL_B = FIG2/'fig2_panel_b.csv'

# Pre-compile estimate (fallback only): (1.049B drafter + 0.525B shared lm_head) x the
# calibrated target's ms per streamed B params at N=16.
DRAFT_ESTIMATE_MS = {'nf4': 28.7, 'bf16': 54.8}


def load_draft_ms():
    out = {}
    for p, estimate in DRAFT_ESTIMATE_MS.items():
        path = FIG2/f'runs/dflash_block_{p}_b13_c5/summary.json'
        s = json.loads(path.read_text()) if path.exists() else {}
        out[p] = ((s['latency_ms'], f'compiled:{path.relative_to(ROOT)}') if s.get('status') == 'complete'
                  else (estimate, 'estimate'))
    return out


DRAFT = load_draft_ms()
DRAFT_MS = {p: v[0] for p, v in DRAFT.items()}
# Calibrated EAGLE-3 rows from the same summary (different prompts; context only).
EAGLE3 = {'nf4': {24: (178.259, 4.292), 60: (190.482, 4.703)},
          'bf16': {24: (341.884, 4.325), 60: (360.413, 4.772)}}


def path_score(logprobs, path):
    return sum(logprobs[d][r] for d, r in enumerate(path))


def best_first_tree(logprobs, nodes):
    """Top-`nodes` rank paths by summed log-prob over independent sorted marginals.

    logprobs[d] is depth d's top-k log-probs, sorted descending. Each path is pushed
    exactly once (as a parent's first child or a node's next sibling), scores never
    increase along either move, so pops are in score order and the set is prefix-closed.
    """
    if nodes <= 0:
        return set()
    depth, width = len(logprobs), len(logprobs[0])
    heap = [(-logprobs[0][0], (0,))]
    chosen = set()
    while heap and len(chosen) < nodes:
        _, path = heapq.heappop(heap)
        chosen.add(path)
        if len(path) < depth:
            child = path + (0,)
            heapq.heappush(heap, (-path_score(logprobs, child), child))
        if path[-1] + 1 < width:
            sibling = path[:-1] + (path[-1] + 1,)
            heapq.heappush(heap, (-path_score(logprobs, sibling), sibling))
    return chosen


def chain_tree(depth):
    return {(0,)*d for d in range(1, depth+1)}


def accepted_drafts(ids, tree, continuation):
    """Draft tokens accepted: walk the reference continuation down the tree."""
    path = ()
    for d, token in enumerate(continuation[:len(ids)]):
        try:
            r = ids[d].index(token)
        except ValueError:
            break
        if path + (r,) not in tree:
            break
        path += (r,)
    return len(path)


def replay_record(entry, horizon, rows):
    """rows=None -> argmax chain over all `horizon` slots (E43 native control)."""
    block = entry[f'h{horizon}']
    ids_all, lp_all = block['ids'].tolist(), block['logprobs'].float().tolist()
    tokens = entry['tokens']
    offset, rounds, depths = 0, 0, []
    while offset < len(tokens):
        ids, logprobs = ids_all[offset], lp_all[offset]
        tree = chain_tree(horizon) if rows is None else best_first_tree(logprobs, rows-1)
        a = accepted_drafts(ids, tree, tokens[offset+1:])
        depths.append(max(len(p) for p in tree) if tree else 0)
        offset += 1 + a
        rounds += 1
    return {'tokens': len(tokens), 'rounds': rounds, 'max_tree_depth': max(depths) if depths else 0}


def replay(records, horizon, rows):
    parts = [replay_record(e, horizon, rows) for e in records]
    tokens, rounds = sum(p['tokens'] for p in parts), sum(p['rounds'] for p in parts)
    return {'tokens': tokens, 'rounds': rounds, 'tokens_per_round': tokens/rounds,
            'max_tree_depth': max(p['max_tree_depth'] for p in parts)}


def target_ms(precision, n, table):
    points = sorted(table[precision].items())
    for (n0, t0), (n1, t1) in zip(points, points[1:]):
        if n0 <= n <= n1:
            return t0 + (t1-t0)*(n-n0)/(n1-n0)
    return None


def load_panel_b(path=PANEL_B):
    table = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            if float(row['bandwidth']) == 64.0:
                table.setdefault(row['precision'], {})[int(row['N'])] = float(row['target_ms'])
    return table


def price(tokens_per_round, rows, precision, table):
    t = target_ms(precision, rows, table)
    if t is None:
        return None
    round_ms = t + DRAFT_MS[precision]
    tok_s = tokens_per_round/round_ms*1000
    return {'target_ms': round(t, 3), 'draft_ms': DRAFT_MS[precision], 'draft_source': DRAFT[precision][1], 'round_ms': round(round_ms, 3),
            'tok_s': round(tok_s, 3), 'speedup_vs_ar': round(tok_s/(1000/table[precision][1]), 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('topk', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rows', default='8,10,13,16,24,30,32,40,50,60,64,96,128')
    args = parser.parse_args()
    import sys
    import torch
    sys.path.insert(0, str(ROOT))
    from tools.sd_targets import DEFAULT, TARGETS
    data = torch.load(args.topk, weights_only=True)
    records = data['records']
    # The cost tables are compiled for the Llama-3.1-8B target and its drafter only:
    # top-k lists from another target's drafter get acceptance, never a borrowed price.
    llama = TARGETS[DEFAULT].dflash
    priced = data.get('draft', llama) == llama
    if not priced:
        print(f"UNPRICED {data['draft']}: no Sphinx cost tables for this target; acceptance only", flush=True)
    splits = {'heldout': [e for e in records.values() if e['split'] == 'heldout'],
              'all80': list(records.values())}
    table = load_panel_b()
    rows_list = [int(r) for r in args.rows.split(',')]
    results, csv_rows = {'k': data['k'], 'horizons': data['horizons'], 'draft_ms': {p: {'ms': v[0], 'source': v[1]} for p, v in DRAFT.items()},
                         'eagle3_context': {p: {str(n): v for n, v in d.items()} for p, d in EAGLE3.items()},
                         'runs': []}, []
    if not priced:
        results.update(draft=data['draft'], draft_ms=None, eagle3_context=None)
    for split, recs in splits.items():
        for h in data['horizons']:
            for rows in [None] + rows_list:
                r = replay(recs, h, rows)
                n = h+1 if rows is None else rows
                run = {'split': split, 'horizon': h, 'tree': 'chain' if rows is None else 'ddtree',
                       'rows': n, **r}
                for precision in ('nf4', 'bf16'):
                    run[precision] = price(r['tokens_per_round'], n, precision, table) if priced else None
                results['runs'].append(run)
                csv_rows.append({k: run[k] for k in ('split', 'horizon', 'tree', 'rows', 'tokens', 'rounds',
                                                     'tokens_per_round', 'max_tree_depth')}
                                | {f'{p}_{k}': (run[p] or {}).get(k) for p in ('nf4', 'bf16')
                                   for k in ('round_ms', 'tok_s', 'speedup_vs_ar')})
                print(json.dumps(csv_rows[-1]), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/'replay.json').write_text(json.dumps(results, indent=2)+'\n')
    with open(args.output/'replay.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0]))
        writer.writeheader(); writer.writerows(csv_rows)


if __name__ == '__main__':
    main()
