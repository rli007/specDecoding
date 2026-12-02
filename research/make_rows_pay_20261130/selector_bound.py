"""How many tokens could a 64-row EAGLE-3 tree commit if the rows were chosen perfectly?

No model, no new runs.  Re-scores the candidate pools that tools/eagle3_tree_replay.py saved
(see research/sd_sensitivity_20261128/pool_replay.py for the pool layout and its validation).

Each round the drafter scores a POOL of K + D*K*K candidates and keeps the best N-1 by
cumulative log-probability.  Three levels are compared on the same round starts:

  actual(N)        keep the best N-1 by drafter score (what runs today)
  perfect select   keep whichever pool candidates lie on the target's own continuation.
                   This is the ceiling for ANY exact row-selection rule on the same pool.
  stop reasons     why the accepted path ended, under each of the two

A perfect selector only needs the path itself, so its yield does not depend on N.  What it
cannot fix: tokens the drafter never proposed (not in a node's top-K), nodes the drafter
never expanded (outside the K-wide frontier), and the depth limit.

Limits: scored at the round starts the saved run visited (pool_replay.py measures that
error at about 1% for tree size); 12 questions on the NF4 basis, 6 on the BF16 basis.
"""
from __future__ import annotations

import csv
import importlib.util
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sens = module(ROOT/'research/sd_sensitivity_20261128/sensitivity.py', 'sens')
pr = sens.pool_replay
PRECISION = {'A': 'nf4', 'B': 'bf16'}
N_AXIS = [8, 16, 24, 32, 48, 64, 96, 128, 192, 256]


def walk(r, k, depth, chosen):
    """(tokens committed, stop reason, info about the node that was needed next).

    chosen=None means every pool candidate is verified (perfect selection)."""
    logp, children, ref, tokens = r['logp'], r['children'], r['reference'], r['tokens']
    count, at = 1, -1
    while True:
        if count == depth + 2:
            return count, 'depth', None
        if count >= len(ref):
            return count, 'ended', None
        if at != -1 and at not in children:
            return count, 'beam', None                      # drafter never expanded this node
        match = next((i for i in children.get(at, []) if tokens[i] == ref[count]), None)
        if match is None:
            return count, 'miss', None                      # right token not in the node's top-K
        if chosen is not None and match not in chosen:
            local_rank = children[at].index(match) + 1      # 1 = the node's top-1 child
            return count, 'budget', (count, local_rank, match)
        at, count = match, count + 1


def score(run_dir, depth, n):
    """Per-round results for actual(N) and perfect selection on one saved K=10 run."""
    rows = []
    for qid, k, d, r in pr.load_rounds(run_dir):
        assert d == depth and k == 10
        pool = range(k + depth*k*k)
        order = sorted(pool, key=lambda i: (-r['logp'][i], i))
        rank_of = {i: j + 1 for j, i in enumerate(order)}   # 1 = best-scored candidate in the pool
        chosen = set(order[:n - 1])
        a_count, a_reason, a_info = walk(r, k, depth, chosen)
        p_count, p_reason, _ = walk(r, k, depth, None)
        need = None
        if a_info:
            level, local_rank, match = a_info
            need = (level, local_rank, rank_of[match])
        rows.append((qid, a_count, a_reason, p_count, p_reason, need))
    return rows


def per_q(rows, column):
    out = {}
    for row in rows:
        t, c = out.get(row[0], (0, 0))
        out[row[0]] = (t + row[column], c + 1)
    return out


def mean(pq):
    return sum(v[0] for v in pq.values())/sum(v[1] for v in pq.values())


def bootstrap(pq_a, pq_b, seed=0, draws=2000):
    """95% interval of mean(b)/mean(a), resampling questions (paired)."""
    rng = random.Random(seed)
    qids = sorted(pq_a)
    ratios = []
    for _ in range(draws):
        s = [rng.choice(qids) for _ in qids]
        a = sum(pq_a[q][0] for q in s)/sum(pq_a[q][1] for q in s)
        b = sum(pq_b[q][0] for q in s)/sum(pq_b[q][1] for q in s)
        ratios.append(b/a)
    ratios.sort()
    return ratios[int(0.025*draws)], ratios[int(0.975*draws) - 1]


def main():
    runs = pr.exact_runs()
    out, reasons_out, need_out, curve_out = [], [], [], []
    for basis in 'AB':
        p = PRECISION[basis]
        for depth in (5, 7, 9):
            run_dir = runs[(basis, 64, depth, 10)]
            rows = score(run_dir, depth, 64)
            actual, perfect = per_q(rows, 1), per_q(rows, 3)
            lo, hi = bootstrap(actual, perfect)
            rec = {'basis': p, 'depth': depth, 'questions': len(actual), 'rounds': len(rows),
                   'actual_64': round(mean(actual), 3), 'perfect_select': round(mean(perfect), 3),
                   'gain_pct': round(100*(mean(perfect)/mean(actual) - 1), 1),
                   'gain_lo_pct': round(100*(lo - 1), 1), 'gain_hi_pct': round(100*(hi - 1), 1)}
            for bw in (32.0, 64.0):
                ms, _, _ = sens.eagle_round_ms(p, bw, 64, depth, 10)
                plain = sens.TARGET[(bw, p)][1]
                rec[f'speedup_actual_{int(bw)}'] = round(mean(actual)*plain/ms, 3)
                rec[f'speedup_perfect_{int(bw)}'] = round(mean(perfect)*plain/ms, 3)
            out.append(rec)
            for label, col in (('actual_64', 2), ('perfect_select', 4)):
                c = Counter(row[col] for row in rows)
                reasons_out.append({'basis': p, 'depth': depth, 'selection': label, 'rounds': len(rows),
                                    'max_depth_pct': round(100*c['depth']/len(rows), 1),
                                    'cut_by_rows_pct': round(100*c['budget']/len(rows), 1),
                                    'not_in_top_k_pct': round(100*c['miss']/len(rows), 1),
                                    'never_expanded_pct': round(100*c['beam']/len(rows), 1),
                                    'answer_ended_pct': round(100*c['ended']/len(rows), 1)})
            needs = [row[5] for row in rows if row[5]]
            if needs:
                ranks = sorted(x[2] for x in needs)
                local = Counter(min(x[1], 4) for x in needs)
                need_out.append({'basis': p, 'depth': depth, 'budget_cut_rounds': len(needs),
                                 'local_rank_1_pct': round(100*local[1]/len(needs), 1),
                                 'local_rank_2_pct': round(100*local[2]/len(needs), 1),
                                 'local_rank_3_pct': round(100*local[3]/len(needs), 1),
                                 'local_rank_4plus_pct': round(100*local[4]/len(needs), 1),
                                 'pool_rank_median': ranks[len(ranks)//2],
                                 'pool_rank_p90': ranks[int(0.9*len(ranks))],
                                 'within_128_pct': round(100*sum(x <= 127 for x in ranks)/len(ranks), 1),
                                 'mean_level': round(sum(x[0] for x in needs)/len(needs), 2)})
            for n in N_AXIS:
                if n - 1 <= 10 + depth*100:
                    pq = per_q(score(run_dir, depth, n), 1)
                    curve_out.append({'basis': p, 'depth': depth, 'N': n, 'tokens_per_round': round(mean(pq), 3)})
    for name, table in (('selector_bound.csv', out), ('stop_reasons.csv', reasons_out),
                        ('budget_cut_nodes.csv', need_out), ('rows_curve.csv', curve_out)):
        with (HERE/name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        print(f'\n== {name}')
        print(' | '.join(table[0]))
        for row in table:
            print(' | '.join(str(v) for v in row.values()))


if __name__ == '__main__':
    main()
