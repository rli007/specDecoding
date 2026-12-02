"""The same question for DFlash + DDTree: what would a perfect row selector commit?

No model, no new runs.  Reads the saved top-32 lists (one DFlash block pass per reference
position) and replays them with tools/dflash_tree_replay.py's own functions.

DDTree treats the block's positions as independent, so a path exists for the target's
continuation whenever the right token is in each position's saved top-32 list.  "Perfect
selection" therefore accepts the longest run of positions whose right token is in the list:
the ceiling for any exact tree rule on the same single drafter pass.
"""
from __future__ import annotations

import csv
import importlib.util
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('dtr', ROOT/'tools/dflash_tree_replay.py')
dtr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dtr)

SOURCES = {'bf16': 'run_logs/dflash_topk_20261112/topk.pt',
           'nf4': 'run_logs/dflash_topk_sphinx_20261113/topk.pt'}
ROWS = [24, 32, 64, 128]


def replay(entry, horizon, rows, top=None):
    """rows=None -> perfect selection within the top-`top` lists.  Returns (tokens, rounds, stop reasons)."""
    block = entry[f'h{horizon}']
    ids_all, lp_all = block['ids'].tolist(), block['logprobs'].float().tolist()
    tokens = entry['tokens']
    offset, rounds, reasons = 0, 0, Counter()
    while offset < len(tokens):
        ids, logprobs = ids_all[offset], lp_all[offset]
        cont = tokens[offset + 1:]
        tree = None if rows is None else dtr.best_first_tree(logprobs, rows - 1)
        path, reason = (), None
        for d in range(len(ids)):
            if d >= len(cont):
                reason = 'ended'
                break
            listed = ids[d] if top is None else ids[d][:top]
            if cont[d] not in listed:
                reason = 'miss'
                break
            step = path + (listed.index(cont[d]),)
            if tree is not None and step not in tree:
                reason = 'budget'
                break
            path = step
        reasons[reason or 'depth'] += 1
        offset += 1 + len(path)
        rounds += 1
    return len(tokens), rounds, reasons


def summarise(records, horizon, rows, top=None):
    tokens = rounds = 0
    reasons = Counter()
    for e in records:
        t, r, c = replay(e, horizon, rows, top)
        tokens, rounds = tokens + t, rounds + r
        reasons.update(c)
    return tokens/rounds, rounds, reasons


def main():
    out = []
    for precision, rel in SOURCES.items():
        data = torch.load(ROOT/rel, weights_only=True)
        horizon = 12 if 12 in data['horizons'] else data['horizons'][0]     # 12 slots = block 13
        for split, records in (('heldout16', [e for e in data['records'].values() if e['split'] == 'heldout']),
                               ('all80', list(data['records'].values()))):
            cases = [(f'ddtree_{n}', n, None) for n in ROWS] + [('perfect_top10', None, 10), ('perfect_top32', None, None)]
            base = None
            for name, rows, top in cases:
                tpr, rounds, reasons = summarise(records, horizon, rows, top)
                if name == 'ddtree_64':
                    base = tpr
                out.append({'precision': precision, 'split': split, 'block': horizon + 1, 'selection': name,
                            'questions': len(records), 'rounds': rounds, 'tokens_per_round': round(tpr, 3),
                            'max_depth_pct': round(100*reasons['depth']/rounds, 1),
                            'cut_by_rows_pct': round(100*reasons['budget']/rounds, 1),
                            'not_in_list_pct': round(100*reasons['miss']/rounds, 1),
                            'answer_ended_pct': round(100*reasons['ended']/rounds, 1)})
            for row in out:
                if row['precision'] == precision and row['split'] == split:
                    row['vs_ddtree_64_pct'] = round(100*(row['tokens_per_round']/base - 1), 1)
        cover = coverage(list(data['records'].values()), horizon)
        with (HERE/f'dflash_coverage_{precision}.csv').open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(cover[0]))
            w.writeheader()
            w.writerows(cover)
        print(f'\n== {precision}: is the right token in the list, by block position (all 80 prompts, every reference offset)')
        print(' | '.join(cover[0]))
        for row in cover:
            print(' | '.join(str(v) for v in row.values()))
        print(f'== {precision}: where a 64-row DDTree loses the path', missed_ranks(list(data['records'].values()), horizon, 64))
    with (HERE/'dflash_bound.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print()
    print(' | '.join(out[0]))
    for row in out:
        print(' | '.join(str(v) for v in row.values()))


def coverage(records, horizon):
    """Share of (reference offset, block position) pairs whose right token is in the top-1/3/10/32."""
    hit = {d: Counter() for d in range(horizon)}
    for e in records:
        ids_all, tokens = e[f'h{horizon}']['ids'].tolist(), e['tokens']
        for offset in range(len(tokens)):
            for d in range(horizon):
                if offset + 1 + d >= len(tokens):
                    break
                listed = ids_all[offset][d]
                rank = listed.index(tokens[offset + 1 + d]) if tokens[offset + 1 + d] in listed else 99
                hit[d]['n'] += 1
                for k in (1, 3, 10, 32):
                    hit[d][k] += rank < k
    return [{'position': d + 1, 'cases': hit[d]['n'], **{f'top{k}_pct': round(100*hit[d][k]/hit[d]['n'], 1) for k in (1, 3, 10, 32)}}
            for d in range(horizon)]


def missed_ranks(records, horizon, rows):
    """For rounds a `rows`-row DDTree stops on a row cut: depth of the stop and rank of the right token there."""
    depth, rank = [], Counter()
    for e in records:
        block = e[f'h{horizon}']
        ids_all, lp_all, tokens = block['ids'].tolist(), block['logprobs'].float().tolist(), e['tokens']
        offset = 0
        while offset < len(tokens):
            ids, cont = ids_all[offset], tokens[offset + 1:]
            tree = dtr.best_first_tree(lp_all[offset], rows - 1)
            path = ()
            for d in range(min(len(ids), len(cont))):
                if cont[d] not in ids[d]:
                    break
                step = path + (ids[d].index(cont[d]),)
                if step not in tree:
                    r = step[-1] + 1
                    depth.append(d + 1)
                    rank['rank 1' if r == 1 else 'rank 2' if r == 2 else 'rank 3-5' if r <= 5 else 'rank 6-10' if r <= 10 else 'rank 11-32'] += 1
                    break
                path = step
            offset += 1 + len(path)
    n = len(depth)
    return {'row_cut_rounds': n, 'mean_position': round(sum(depth)/n, 2),
            **{k: f'{100*v/n:.0f}%' for k, v in sorted(rank.items())}}


if __name__ == '__main__':
    main()
