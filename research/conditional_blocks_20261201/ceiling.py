#!/usr/bin/env python3
"""Ceiling for path-conditioned candidate lists from idle drafter rows (card H14).  CPU, saved lists, seconds.

DFlash scores the 12 slots of a block independently.  Suppose the same drafter pass also ran blocks whose first
`m` masked slots were replaced by hypothesised tokens.  Under a branch that matches a hypothesis, the tree
could then use lists conditioned on those tokens.

What a conditioned block would return is not saved.  The saved data do hold something at least as good: the
block the drafter produced when it was anchored `m` tokens later (it knew those tokens AND had the target's
features for them).  This script grants the conditioned block that quality, so every number is a ceiling.

Arms (all replayed against the same saved answers, 24 and 64 verifier rows):
  ddtree        the ordinary tree: the baseline
  oracle-m      the true first m tokens are always among the hypotheses (m = 1, 2, 3, 12)
  stale-K       m = 1; the hypotheses are the top K of the PREVIOUS block's list for that slot, which is the
                only source available before the pass (K = 1, 3, 5)
  self-K        m = 1; the hypotheses are this block's own top K at slot 1: needs a second drafter pass,
                so it is priced with two passes

Row allocation: best-first on summed log-probability, as DDTree does.  Under the true matched branch the
conditioned lists' own scores are used; branches under wrong hypotheses keep the ordinary scores (their
conditioned lists are unknowable offline).

    OMP_NUM_THREADS=1 python research/conditional_blocks_20261201/ceiling.py
"""
from __future__ import annotations

import csv
import heapq
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'draft_economy_20261201'))
from common import BASIS, bootstrap, fold, load, price  # noqa: E402

SLOTS = 12


def lists_for(rec, offset, depth_done, matched):
    """(ids, log-probs) of the slot after `depth_done` accepted drafts.  `matched` = how many leading true tokens are conditioned on."""
    m = min(matched, depth_done)
    block = offset + m
    slot = depth_done - m
    if block >= len(rec['ids']) or slot >= SLOTS:
        return None, None
    return rec['ids'][block][slot], rec['lp'][block][slot]


def round_accepts(rec, offset, rows, matched_for):
    """Accepted drafts of one round.  matched_for(first_token) -> m, the conditioning depth available under that first token."""
    tokens = rec['tokens']
    truth = tokens[offset + 1:offset + 1 + SLOTS]
    base_ids, base_lp = rec['ids'][offset], rec['lp'][offset]
    m_true = matched_for(truth[0]) if truth else 0
    # The lists along the TRUE path, as the tree would see them if it followed that path.
    true_ranks, true_lp = [], []
    for d, token in enumerate(truth):
        ids, lp = lists_for(rec, offset, d, m_true) if d else (base_ids[0], base_lp[0])
        if ids is None or token not in ids:
            break
        r = ids.index(token)
        true_ranks.append(r)
        true_lp.append(lp)
    # Best-first tree.  A node on the true path expands with the conditioned scores; every other node with ordinary ones.
    def child_lp(path):
        d = len(path)
        if d >= SLOTS:
            return None
        if d <= len(true_ranks) and tuple(true_ranks[:d]) == path and d < len(true_lp):
            return true_lp[d]
        return base_lp[d]

    heap = [(-base_lp[0][0], (0,), base_lp[0])]
    chosen = set()
    budget = rows - 1
    while heap and len(chosen) < budget:
        neg, path, lp_here = heapq.heappop(heap)
        chosen.add(path)
        nxt = child_lp(path)
        if nxt is not None:
            heapq.heappush(heap, (neg - nxt[0], path + (0,), nxt))
        r = path[-1]
        if r + 1 < len(lp_here):
            heapq.heappush(heap, (neg + lp_here[r] - lp_here[r + 1], path[:-1] + (r + 1,), lp_here))
    accepted = 0
    for d in range(len(true_ranks)):
        if tuple(true_ranks[:d + 1]) not in chosen:
            break
        accepted += 1
    return accepted


def replay(rec, rows, arm):
    tokens, offset, rounds = rec['tokens'], 0, 0
    previous = None                                   # (block offset, first unused slot) of the previous round's block
    hits = tried = 0
    while offset < len(tokens):
        hypotheses, depth = None, 0
        if arm.startswith('oracle'):
            depth = int(arm.split('-')[1])
            matched_for = lambda first, depth=depth: depth
        elif arm.startswith('stale'):
            k = int(arm.split('-')[1])
            hypotheses = set()
            if previous is not None:
                block, slot = previous
                if slot < SLOTS:
                    hypotheses = set(rec['ids'][block][slot][:k])
            matched_for = lambda first, h=hypotheses: 1 if first in h else 0
        elif arm.startswith('self'):
            k = int(arm.split('-')[1])
            hypotheses = set(rec['ids'][offset][0][:k])
            matched_for = lambda first, h=hypotheses: 1 if first in h else 0
        else:
            matched_for = lambda first: 0
        if hypotheses is not None and offset + 1 < len(tokens):
            tried += 1
            hits += tokens[offset + 1] in hypotheses
        a = round_accepts(rec, offset, rows, matched_for)
        previous = (offset, 1 + a)                    # the slot of this block that predicted the token after the correction
        offset += 1 + a
        rounds += 1
    return len(tokens), rounds, hits, tried


def main():
    records = load()
    draft = price.dflash_draft_ms(BASIS, 13)[0]
    # A drafter row's price: the slope of the compiled DFlash passes between blocks of 13 and 17 (4 more rows).
    row_ms = (price.dflash_draft_ms(BASIS, 17)[0] - draft)/4
    arms = ['ddtree', 'oracle-1', 'oracle-2', 'oracle-3', 'oracle-12', 'stale-1', 'stale-3', 'stale-5', 'self-3']
    table, per_prompt = [], []
    for rows in (24, 64):
        verify = price.verify_ms(BASIS, rows)[0]
        runs = {arm: [replay(r, rows, arm) for r in records] for arm in arms}
        base = runs['ddtree']

        def rate(items, extra):
            return 1000*sum(t for t, *_ in items)/(sum(n for _, n, *_ in items)*(verify + draft + extra))

        for arm in arms:
            got = runs[arm]
            blocks = 0 if arm == 'ddtree' else 12 if arm == 'oracle-12' else int(arm.split('-')[1]) if not arm.startswith('oracle') else 1
            # Extra drafter rows: each conditioned block re-drafts the remaining 11 slots.  self-K also needs a second pass.
            extra = blocks*11*row_ms + (draft if arm.startswith('self') else 0.0)
            tpr = sum(t for t, *_ in got)/sum(n for _, n, *_ in got)
            tpr0 = sum(t for t, *_ in base)/sum(n for _, n, *_ in base)
            paired = list(zip(got, base))
            lo, hi = bootstrap(paired, lambda items: 100*(sum(a[0] for a, _ in items)/sum(a[1] for a, _ in items)
                                                         / (sum(b[0] for _, b in items)/sum(b[1] for _, b in items)) - 1), resamples=4000)
            glo, ghi = bootstrap(paired, lambda items, extra=extra: 100*(rate([a for a, _ in items], extra)/rate([b for _, b in items], 0.0) - 1), resamples=4000)
            tried, hits = sum(g[3] for g in got), sum(g[2] for g in got)
            # The charge above covers the 11 masked slots of each conditioned block.  A conditioned block also carries its
            # root and its hypothesised token; charging 12 or 13 rows per block is the less favourable reading.
            other = {n: round(100*(rate(got, blocks*n*row_ms + (draft if arm.startswith('self') else 0.0))/rate(base, 0.0) - 1), 2) for n in (12, 13)}
            table.append({'rows': rows, 'arm': arm, 'tokens_per_round': round(tpr, 4), 'tokens_per_round_gain_pct': round(100*(tpr/tpr0 - 1), 2),
                          'tpr_gain_lo95': round(lo, 2), 'tpr_gain_hi95': round(hi, 2),
                          'hypothesis_hit_rate': round(hits/tried, 4) if tried else '', 'hypothesis_hits': hits if tried else '',
                          'rounds_with_a_next_token': tried if tried else '', 'drafter_rows_in_the_pass': 12 + blocks*11,
                          'extra_draft_ms': round(extra, 3), 'tokens_per_s': round(rate(got, extra), 3),
                          'gain_pct_priced': round(100*(rate(got, extra)/rate(base, 0.0) - 1), 2), 'gain_lo95': round(glo, 2), 'gain_hi95': round(ghi, 2),
                          'gain_pct_priced_12_rows_per_block': other[12], 'gain_pct_priced_13_rows_per_block': other[13]})
            per_prompt += [{'prompt_id': r['question_id'], 'arm': f'{arm}_{rows}', 'tokens': g[0], 'rounds': g[1], 'fold': fold(r['question_id'])}
                           for r, g in zip(records, got)]
    for name, rows_out in (('ceiling.csv', table), ('per_prompt.csv', per_prompt)):
        with (HERE/name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
    (HERE/'ceiling.json').write_text(json.dumps({'basis': BASIS.label, 'prompts': len(records), 'drafter_row_ms': row_ms, 'block': 13,
                                                  'rows_charged_per_conditioned_block': 11, 'bootstrap_resamples': 4000,
                                                  'source': 'run_logs/dflash_topk_sphinx_20261113/topk.pt', 'table': table}, indent=2) + '\n')
    print(f'drafter row price {row_ms:.3f} ms (slope between compiled blocks of 13 and 17)')
    for r in table:
        print(f'rows {r["rows"]:2d} {r["arm"]:10s} {r["tokens_per_round"]:.3f} tok/round ({r["tokens_per_round_gain_pct"]:+6.2f}% [{r["tpr_gain_lo95"]:+.2f}, {r["tpr_gain_hi95"]:+.2f}])'
              f'  hit {r["hypothesis_hit_rate"]}  priced {r["gain_pct_priced"]:+6.2f}% [{r["gain_lo95"]:+.2f}, {r["gain_hi95"]:+.2f}]')


if __name__ == '__main__':
    main()
