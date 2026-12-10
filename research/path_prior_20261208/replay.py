#!/usr/bin/env python3
"""DForkTree-style path priors on the saved NF4 DFlash lists (card H06 pilot).  CPU, one thread, minutes.

Counts: unigram, bigram and trigram counts over the target-generated answers written by generate.py.
Score (DForkTree Eqs. 3 to 5, as read from arXiv 2611.12356v2 Sections 4.1 to 4.3):
  T(a,b,c) = log(P(c|a,b) / P(c)), clipped to [-10, 10], with interpolated estimates
      P1(c)     = (n(c) + 1) / (N + V)
      P2(c|b)   = (n(b,c) + B2 * P1(c)) / (n(b,.) + B2)
      P3(c|a,b) = (n(a,b,c) + B3 * P2(c|b)) / (n(a,b,.) + B3)
  q~_k(c) = q_k(c) exp(lam T(u_{k-2}, u_{k-1}, c)) / (rho_k + sum_{z in C_k} q_k(z) exp(lam T(u_{k-2}, u_{k-1}, z)))
      C_k = the top M candidates of position k, rho_k = 1 - sum_{z in C_k} q_k(z) (the tail, T = 0);
      lam = LAM_A while every earlier draft token is its position's top-1 (the spine), LAM_P after a fork;
      the first draft position is left unchanged (q~_1 = q_1).
  Path score Q~ = product of q~ along the path; the tree is the best (rows - 1) prefixes by Q~.
The root of each block is the token the verifier committed; u_0 = root, and position 2 uses (root, u_1).

Arms, each replayed against the target's saved NF4 answer on the 80 MT-Bench first turns:
  ddtree       today's DDTree (tools/dflash_tree_replay.py best_first_tree on all 32 candidates): the baseline
  q32_lam0     this file's tree with M = 32 and lam = 0: should match ddtree on every prompt (a check of the code;
               ties in path score may break differently)
  q16_lam0     M = 16, no prior: separates the candidate cut from the prior
  paper        M = 16, LAM_A = 0.3, LAM_P = 0.6 (the paper's constants; nothing fitted)
  paper_ctx1   the same, and the first position also rescored from (committed token before the root, root)
  tuned        lam pair chosen on four folds (fold = (id % 10) // 2), scored on the fifth
Smoothing constants B2 = 20, B3 = 60 come from the page's appendix summary, which was not read verbatim.

    OMP_NUM_THREADS=1 python research/path_prior_20261208/replay.py [--answers run_logs/path_prior_20261208/answers_10000.npz]
"""
from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'research/draft_economy_20261201'))
from common import dtr, fold, load, price  # noqa: E402

V = 128256
B2, B3 = 20.0, 60.0
SLOTS = 12
ROWS = (24, 32, 64)
GRID_A = (0.0, 0.15, 0.3, 0.45, 0.6)
GRID_P = (0.0, 0.3, 0.6, 0.9, 1.2)
SCORER_MS = 0.5                      # charged per round for the lookups and the tree build (card H06)
RESAMPLES = 4000


class Prior:
    def __init__(self, path):
        z = np.load(path)
        ids, offsets = z['ids'].astype(np.int64), z['offsets']
        self.answers, self.tokens = len(offsets) - 1, int(ids.size)
        uni = np.bincount(ids, minlength=V).astype(np.float64)
        self.N = float(ids.size)
        self.p1 = (uni + 1.0)/(self.N + V)
        bi, tri = [], []
        for s, e in zip(offsets[:-1], offsets[1:]):
            seq = ids[s:e]
            if len(seq) >= 2:
                bi.append(seq[:-1]*V + seq[1:])
            if len(seq) >= 3:
                tri.append((seq[:-2]*V + seq[1:-1])*V + seq[2:])
        self.bk, self.bn = np.unique(np.concatenate(bi), return_counts=True)
        self.tk, self.tn = np.unique(np.concatenate(tri), return_counts=True)
        # context counts: n(b, .) and n(a, b, .)
        self.b_ctx = np.bincount(self.bk//V, weights=self.bn, minlength=V)
        self.t_ctx_k, inv = np.unique(self.tk//V, return_inverse=True)
        self.t_ctx_n = np.bincount(inv, weights=self.tn)
        self.cache = {}

    @staticmethod
    def _get(keys, counts, query):
        i = np.searchsorted(keys, query)
        i = np.minimum(i, len(keys) - 1)
        return np.where(keys[i] == query, counts[i], 0).astype(np.float64)

    def T(self, a, b, cands):
        """T(a, b, c) for an array of candidate ids c, cached per (a, b, candidate tuple)."""
        key = (a, b, cands.tobytes())
        got = self.cache.get(key)
        if got is not None:
            return got
        c = cands.astype(np.int64)
        p1 = self.p1[c]
        n2 = self._get(self.bk, self.bn, b*V + c)
        p2 = (n2 + B2*p1)/(self.b_ctx[b] + B2)
        ab = a*V + b
        j = np.searchsorted(self.t_ctx_k, ab)
        ctx = self.t_ctx_n[j] if j < len(self.t_ctx_k) and self.t_ctx_k[j] == ab else 0.0
        n3 = self._get(self.tk, self.tn, ab*V + c)
        p3 = (n3 + B3*p2)/(ctx + B3)
        t = np.clip(np.log(p3) - np.log(p1), -10.0, 10.0)
        if len(self.cache) > 2_000_000:
            self.cache.clear()
        self.cache[key] = t
        return t


def tree(prior, ids, lp, budget, m, lam_a, lam_p, before_root, root, ctx1=False):
    """Best `budget` prefixes by the path score.  Returns {token tuple} as DDTree's replay expects."""
    cand = [np.array(ids[k][:m], dtype=np.int64) for k in range(SLOTS)]
    q = [np.exp(np.array(lp[k][:m], dtype=np.float64)) for k in range(SLOTS)]

    def children(k, a, b, on_spine):
        """(log q~, candidate rank) for position k (0-based), sorted best first."""
        lam = lam_a if on_spine else lam_p
        if lam == 0.0 or a is None or (k == 0 and not ctx1):
            qt = q[k]                                       # unchanged: no prior, no context, or the first position
        else:
            w = q[k]*np.exp(lam*prior.T(a, b, cand[k]))
            qt = w/(max(1.0 - q[k].sum(), 0.0) + w.sum())   # the tail keeps T = 0 (Eq. 4)
        order = np.argsort(-qt, kind='stable')
        return [(math.log(max(qt[r], 1e-300)), int(r)) for r in order]

    chosen, heap = set(), []
    first = children(0, before_root, root, True)
    heapq.heappush(heap, (-first[0][0], (), (), 0, first))
    while heap and len(chosen) < budget:
        neg, ptoks, pranks, idx, sib = heapq.heappop(heap)
        logq, r = sib[idx]
        toks, ranks = ptoks + (int(cand[len(ptoks)][r]),), pranks + (r,)
        chosen.add(toks)
        parent_score = -neg - logq                          # the path score of the parent, in logs
        if idx + 1 < len(sib):
            heapq.heappush(heap, (-(parent_score + sib[idx + 1][0]), ptoks, pranks, idx + 1, sib))
        k = len(toks)
        if k < SLOTS:
            a = toks[-2] if k >= 2 else root
            kids = children(k, a, toks[-1], all(x == 0 for x in ranks))
            heapq.heappush(heap, (-(-neg + kids[0][0]), toks, ranks, 0, kids))
    return chosen


def accepted(chosen, truth):
    k = 0
    while k < len(truth) and tuple(truth[:k + 1]) in chosen:
        k += 1
    return 1 + k


def replay(prior, rec, rows, arm):
    tokens, offset, rounds = rec['tokens'], 0, 0
    while offset < len(tokens):
        ids, lp = rec['ids'][offset], rec['lp'][offset]
        if arm[0] == 'ddtree':
            t = dtr.best_first_tree(lp, rows - 1)
            a = 1 + dtr.accepted_drafts(ids, t, tokens[offset + 1:])
        else:
            _, m, lam_a, lam_p, ctx1 = arm
            before = tokens[offset - 1] if offset >= 1 else None
            chosen = tree(prior, ids, lp, rows - 1, m, lam_a, lam_p, before, tokens[offset], ctx1)
            a = accepted(chosen, tokens[offset + 1:offset + 1 + SLOTS])
        offset += a
        rounds += 1
    return len(tokens), rounds


def bootstrap(pairs, scale=1.0, seed=20261208):
    """95% interval of the % gain of an arm over a base, both as summed tokens over summed rounds,
    resampling prompts with replacement.  pairs = [((tokens, rounds) arm, (tokens, rounds) base)];
    scale multiplies the ratio (the base round time over the arm's, for a tokens-per-second gain)."""
    rng, n = random.Random(seed), len(pairs)

    def stat(items):
        arm = sum(a[0] for a, _ in items)/sum(a[1] for a, _ in items)
        base = sum(b[0] for _, b in items)/sum(b[1] for _, b in items)
        return 100*(scale*arm/base - 1)
    v = sorted(stat([pairs[rng.randrange(n)] for _ in range(n)]) for _ in range(RESAMPLES))
    return v[int(0.025*(RESAMPLES - 1))], v[int(0.975*(RESAMPLES - 1))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--answers', default=str(ROOT/'run_logs/path_prior_20261208/answers_10000.npz'))
    ap.add_argument('--quick', action='store_true', help='fixed arms only, no lambda grid')
    args = ap.parse_args()
    prior = Prior(args.answers)
    records = load()
    R = price.REFERENCE
    draft = price.dflash_draft_ms(R, 13)[0]
    fixed = {'ddtree': ('ddtree',), 'q32_lam0': ('t', 32, 0.0, 0.0, False), 'q16_lam0': ('t', 16, 0.0, 0.0, False),
             'paper': ('t', 16, 0.3, 0.6, False), 'paper_ctx1': ('t', 16, 0.3, 0.6, True)}
    runs = {}
    for rows in ROWS:
        for name, arm in fixed.items():
            runs[name, rows] = [replay(prior, r, rows, arm) for r in records]
            print(rows, name, round(sum(t for t, _ in runs[name, rows])/sum(n for _, n in runs[name, rows]), 4), flush=True)
    if not args.quick:
        for rows in ROWS:
            for la in GRID_A:
                for lp_ in GRID_P:
                    runs[('grid', la, lp_), rows] = [replay(prior, r, rows, ('t', 16, la, lp_, False)) for r in records]
            # out of fold: for each held-out fold, pick the pair best on the other four folds
            tuned, picks = [None]*len(records), {}
            for f in range(5):
                train = [i for i, r in enumerate(records) if fold(r['question_id']) != f]
                best = max(((la, lp_) for la in GRID_A for lp_ in GRID_P),
                           key=lambda g: sum(runs[('grid',) + g, rows][i][0] for i in train)/sum(runs[('grid',) + g, rows][i][1] for i in train))
                picks[f] = best
                for i, r in enumerate(records):
                    if fold(r['question_id']) == f:
                        tuned[i] = runs[('grid',) + best, rows][i]
            runs['tuned', rows] = tuned
            runs['tuned_picks', rows] = picks
            print(rows, 'tuned', picks, round(sum(t for t, _ in tuned)/sum(n for _, n in tuned), 4), flush=True)
    base_tpr = sum(t for t, _ in runs['ddtree', 24])/sum(n for _, n in runs['ddtree', 24])
    base_rate = 1000*base_tpr/(price.verify_ms(R, 24)[0] + draft)
    table = []
    names = list(fixed) + ([] if args.quick else ['tuned'])
    for rows in ROWS:
        verify = price.verify_ms(R, rows)[0]
        for name in names:
            got, base = runs[name, rows], runs['ddtree', rows]
            tpr = sum(t for t, _ in got)/sum(n for _, n in got)
            lo, hi = bootstrap(list(zip(got, base)))
            extra = 0.0 if name in ('ddtree', 'q32_lam0', 'q16_lam0') else SCORER_MS
            rate = 1000*tpr/(verify + draft + extra)
            base_ms = price.verify_ms(R, 24)[0] + draft
            glo, ghi = bootstrap(list(zip(got, runs['ddtree', 24])), scale=base_ms/(verify + draft + extra))
            table.append({'rows': rows, 'arm': name, 'tokens': sum(t for t, _ in got), 'rounds': sum(n for _, n in got), 'tokens_per_round': round(tpr, 4),
                          'gain_vs_ddtree_same_rows_pct': round(100*(tpr/(sum(t for t, _ in base)/sum(n for _, n in base)) - 1), 2),
                          'gain_lo95': round(lo, 2), 'gain_hi95': round(hi, 2), 'scorer_ms': extra, 'round_ms': round(verify + draft + extra, 3),
                          'tokens_per_s': round(rate, 3), 'tok_s_gain_vs_ddtree24_pct': round(100*(rate/base_rate - 1), 2),
                          'tok_s_lo95': round(glo, 2), 'tok_s_hi95': round(ghi, 2)})
    check = {str(r): sum(x == y for x, y in zip(runs['q32_lam0', r], runs['ddtree', r])) for r in ROWS}   # prompts that match exactly, of 80
    summary = {'basis': 'Llama-3.1-8B-Instruct, NF4 DFlash lists (run_logs/dflash_topk_sphinx_20261113/topk.pt), 80 MT-Bench first turns, '
                        'oracle replay; prices lab/price.py NF4 32 GB/s db08440 with the scorer charged',
               'answers_file': str(Path(args.answers).resolve().relative_to(ROOT)), 'answers': prior.answers, 'corpus_tokens': prior.tokens,
               'distinct_bigrams': int(len(prior.bk)), 'distinct_trigrams': int(len(prior.tk)), 'B2': B2, 'B3': B3,
               'q32_lam0_prompts_matching_ddtree': check, 'baseline_tokens_per_s_24': round(base_rate, 3),
               'tuned_picks': {str(r): {str(f): list(p) for f, p in runs['tuned_picks', r].items()} for r in ROWS} if not args.quick else None,
               'table': {f"{t['arm']}_{t['rows']}": t for t in table}}
    if not args.quick:
        summary['grid'] = {f'{la}_{lp_}_{rows}': round(sum(t for t, _ in runs[('grid', la, lp_), rows])/sum(n for _, n in runs[('grid', la, lp_), rows]), 4)
                           for rows in ROWS for la in GRID_A for lp_ in GRID_P}
    tag = Path(args.answers).stem
    (HERE/f'replay_{tag}.json').write_text(json.dumps(summary, indent=2) + '\n')
    with (HERE/f'replay_{tag}.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)
    print('q32_lam0 prompts matching ddtree (of 80):', check)
    for t in table:
        print(t)


if __name__ == '__main__':
    main()
