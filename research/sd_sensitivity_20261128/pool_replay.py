"""Re-score saved EAGLE-3 candidate pools at a different tree size, depth or width.  No model, no new runs.

Why this works.  Each round the EAGLE-3 drafter builds a candidate POOL:
  level 1            top-K next tokens of the root                    K candidates
  level 2..D+1       the K best nodes of the level above (the
                     "frontier"), each expanded to its top-K children K*K candidates per level
so the pool has K + D*K*K candidates, each with a cumulative log-probability.
Only then does it keep the best N-1 as the tree that the target verifies.

  * N only enters at that last "keep the best N-1" step   -> any N can be re-scored
  * level d never looks at level d+1                       -> a shallower depth D' <= D is the first
                                                              K + D'*K*K candidates
  * a narrower width K' < K keeps the top-K' children of each node and expands the K' best per
    level.  Those nodes were almost always expanded by the saved K=10 run too, so their children
    are on disk; `incomplete` counts the rounds where one was not (then it is treated as a leaf).
  * a wider width than the saved one cannot be re-scored (nothing beyond K=10 was drafted).

`tools/eagle3_tree_replay.py` saved the whole pool for every round, so the re-score is exact AT THE
ROUND STARTS THE SAVED RUN VISITED.  The one approximation: a different tree would have started its
rounds at slightly different positions.  `validate()` measures that error against every exact
free-run replay on disk.
"""
from __future__ import annotations

import csv
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


@lru_cache(maxsize=None)
def load_rounds(run_dir: str):
    """[(question_id, K, D, round), ...] for one saved replay directory."""
    out = []
    for path in sorted((ROOT/run_dir).glob('q*.json')):
        q = json.loads(path.read_text())
        k, d = q['config']['width'], q['config']['depth']
        for r in q['rounds_detail']:
            children = {}
            for i, p in enumerate(r['pool_parent']):
                children.setdefault(p, []).append(i)        # in rank order: best child first
            out.append((q['question_id'], k, d, {
                'tokens': r['pool_tokens'], 'parent': r['pool_parent'], 'logp': r['pool_logp'],
                'children': children, 'reference': r['reference_next'], 'appended': r['appended']}))
    return out


def best(indices, logp, count):
    """The `count` best-scoring pool indices; ties go to the lower index (matches torch.topk here)."""
    return sorted(indices, key=lambda i: (-logp[i], i))[:count]


def appended(r, k, n, depth, width=None):
    """(tokens committed, incomplete) for an N-row tree with `depth` expansion levels and `width` frontier.

    Counts the root (the target's own token, always correct) plus every drafted token on the
    longest path that matches the target's greedy continuation.
    """
    logp, children = r['logp'], r['children']
    incomplete = False
    if width is None or width == k:
        pool = range(k + depth*k*k)                          # candidates that exist at this depth
    else:
        assert width < k, 'cannot re-score a wider frontier than the saved one'
        level = children[-1][:width]                         # level 1: top-K' tokens of the root
        pool, frontier = list(level), list(level)
        for _ in range(depth):
            level = []
            for node in frontier:
                if node not in children:                     # the saved run never expanded this node
                    incomplete = True
                    continue
                level += children[node][:width]
            pool += level
            frontier = best(level, logp, width)
    chosen = set(best(pool, logp, n - 1))
    ref, tokens, parent = r['reference'], r['tokens'], r['parent']
    count, at = 1, -1                                        # at = pool index of the last accepted node
    while count < len(ref) and count <= depth + 1:
        nxt = next((i for i in chosen if parent[i] == at and tokens[i] == ref[count]), None)
        if nxt is None:
            break
        at, count = nxt, count + 1
    return count, incomplete


def tokens_per_round(run_dir: str, n: int, depth: int, width=None):
    """(tokens/round, per-question {qid: (tokens, rounds)}, incomplete rounds) on a saved run's round starts."""
    per_q, incomplete = {}, 0
    for qid, k, d, r in load_rounds(run_dir):
        w = k if width is None else width
        assert depth <= d, f'{run_dir} only drafted {d} levels'
        assert n - 1 <= w + depth*w*w, f'N={n} needs more candidates than K={w}, D={depth} produce'
        count, flag = appended(r, k, n, depth, width)
        t, c = per_q.get(qid, (0, 0))
        per_q[qid] = (t + count, c + 1)
        incomplete += flag
    total = sum(v[0] for v in per_q.values())
    rounds = sum(v[1] for v in per_q.values())
    return total/rounds, per_q, incomplete


def exact_runs():
    """{(basis, N, D, K): directory} for every exact free-run replay on disk."""
    runs = {}
    for root in ('run_logs/eagle3_tree_replay_20261103', 'run_logs/eagle3_depth_sweep_20261119',
                 'run_logs/eagle3_sensitivity_20261128'):
        for path in sorted((ROOT/root).glob('*/summary.json')):
            s = json.loads(path.read_text())
            if s['free_run']:
                c = s['config']
                runs[(path.parent.name[0], c['nodes'], c['depth'], c['width'])] = str(path.parent.relative_to(ROOT))
    return runs


def exact(run_dir: str):
    t = json.loads((ROOT/run_dir/'summary.json').read_text())['totals']
    return t['appended']/t['rounds']


def validate():
    """Re-score each saved K=10 run at every other exact replay's (N, D, K) and compare."""
    runs = exact_runs()
    rows = []
    for (basis, n, d, k), src in sorted(runs.items()):
        if k != 10:
            continue
        rounds = load_rounds(src)
        same = sum(appended(r, k, n, d)[0] == r['appended'] for _, _, _, r in rounds)
        rows.append({'basis': basis, 'source': f'N{n}/D{d}/K{k}', 'target': 'self', 'kind': 'self',
                     'rounds_exact': f'{same}/{len(rounds)}'})
        for (b2, n2, d2, k2), dst in sorted(runs.items()):
            if b2 != basis or (n2, d2, k2) == (n, d, k) or d2 > d or k2 > k:
                continue
            est, _, incomplete = tokens_per_round(src, n2, d2, None if k2 == k else k2)
            truth = exact(dst)
            kind = 'width' if k2 != k else 'N only' if d2 == d else 'depth'
            rows.append({'basis': basis, 'source': f'N{n}/D{d}/K{k}', 'target': f'N{n2}/D{d2}/K{k2}', 'kind': kind,
                         'estimate': round(est, 3), 'exact': round(truth, 3),
                         'error_pct': round(100*(est/truth - 1), 2), 'incomplete_rounds': incomplete})
    return rows


if __name__ == '__main__':
    rows = validate()
    selfs = [r['rounds_exact'].split('/') for r in rows if r['kind'] == 'self']
    print(f'self check: {sum(int(a) for a, _ in selfs)}/{sum(int(b) for _, b in selfs)} rounds reproduced exactly '
          f'over {len(selfs)} saved runs')
    print('\nerror of the re-score vs an exact replay of the same tree (tokens per round):')
    print(f"{'basis':6s} {'what changed vs the saved run':32s} {'cases':>5s} {'mean':>7s} {'mean |e|':>9s} {'worst':>7s}")
    for basis in 'AB':
        for kind, label in (('N only', 'tree size, same depth and width'), ('depth', 'depth (shallower target)'),
                            ('width', 'width (narrower target)')):
            e = [r['error_pct'] for r in rows if r['basis'] == basis and r['kind'] == kind]
            if e:
                print(f'{basis:6s} {label:32s} {len(e):5d} {sum(e)/len(e):+6.2f}% {sum(map(abs, e))/len(e):8.2f}% '
                      f'{max(e, key=abs):+6.2f}%')
    print('\nwidth cases at the same depth and nearest tree size:')
    for r in rows:
        if r['kind'] == 'width' and r['source'].split('/')[1] == r['target'].split('/')[1]:
            ns, nt = int(r['source'].split('/')[0][1:]), int(r['target'].split('/')[0][1:])
            if abs(ns - nt) <= 6:
                print(f"  {r['basis']} {r['source']:12s} -> {r['target']:11s} estimate {r['estimate']:.3f} "
                      f"exact {r['exact']:.3f} ({r['error_pct']:+.2f}%), incomplete rounds {r['incomplete_rounds']}")
    with (Path(__file__).parent/'pool_replay_validation.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['basis', 'source', 'target', 'kind', 'estimate', 'exact', 'error_pct',
                                          'incomplete_rounds', 'rounds_exact'])
        w.writeheader()
        w.writerows(rows)
