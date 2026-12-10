#!/usr/bin/env python3
"""Reuse split by depth: how good is a leftover draft when only ONE correction token is missing?  (card H10 b, audit follow-up)

replays.py's reuse arm keeps drawing on a block until its 12 slots run out, so most reused rounds lack two or
more correction tokens.  This replay separates them, on the same saved lists and the same 24-row DDTree:

  depth 1   the first round after a fresh drafter pass, built from that pass's leftover slots
  depth 2   the second such round (two corrections missing)
  depth 3+  later ones

and prices the policy "reuse exactly once after every fresh pass" against the ordinary decoder.  Tokens per round
include the correction token the verifier supplies for free, as in replays.py.  CPU, saved lists, under a minute.

    OMP_NUM_THREADS=1 python research/draft_economy_20261201/reuse_depth.py
"""
from __future__ import annotations

import json

from common import BASIS, HERE, ROWS, bootstrap, dtr, load, prices


def replay(rec, max_reuses):
    """max_reuses=0: never reuse (the baseline); 1: reuse once after every fresh pass; None: until the block runs out."""
    tokens, offset = rec['tokens'], 0
    source, depth = None, 0
    out = {'tokens': len(tokens), 'fresh': 0, 'reused': 0, 'fresh_tokens': 0, 'by_depth': {}}
    while offset < len(tokens):
        use = None
        if source is not None and (max_reuses is None or depth < max_reuses):
            block, first = source
            lp = rec['lp'][block][first:]
            if lp:
                use = (rec['ids'][block][first:], lp)
        if use is None:
            ids, lp = rec['ids'][offset], rec['lp'][offset]
            block, first, depth = offset, 0, 0
            out['fresh'] += 1
        else:
            ids, lp = use
            depth += 1
            out['reused'] += 1
        tree = dtr.best_first_tree(lp, ROWS - 1)
        a = dtr.accepted_drafts(ids, tree, tokens[offset + 1:])
        if use is None:
            out['fresh_tokens'] += 1 + a
        else:
            cell = out['by_depth'].setdefault(str(min(depth, 3)), [0, 0])
            cell[0] += 1
            cell[1] += 1 + a
        first += 1 + a
        source = (block, first) if first < len(rec['ids'][block]) else None
        offset += 1 + a
    return out


def main():
    records = load()
    verify, draft, _ = prices()

    def rate(items):
        return 1000*sum(i['tokens'] for i in items)/(sum(i['fresh'] for i in items)*(verify + draft) + sum(i['reused'] for i in items)*verify)

    base = [replay(r, 0) for r in records]
    result = {'basis': BASIS.label, 'rows': ROWS, 'prompts': len(records), 'source': 'run_logs/dflash_topk_sphinx_20261113/topk.pt',
              'baseline_tokens_per_round': round(sum(i['tokens'] for i in base)/sum(i['fresh'] for i in base), 4),
              'break_even_tokens_in_a_reused_round': round(sum(i['tokens'] for i in base)/sum(i['fresh'] for i in base)*verify/(verify + draft), 3),
              'policies': {}}
    for name, cap in (('reuse_once', 1), ('reuse_until_empty', None)):
        got = [replay(r, cap) for r in records]
        depth = {}
        for i in got:
            for k, (n, t) in i['by_depth'].items():
                depth.setdefault(k, [0, 0])
                depth[k][0] += n
                depth[k][1] += t
        lo, hi = bootstrap(list(zip(got, base)), lambda items: 100*(rate([a for a, _ in items])/rate([b for _, b in items]) - 1))
        result['policies'][name] = {
            'reused_rounds': sum(i['reused'] for i in got), 'fresh_rounds': sum(i['fresh'] for i in got),
            'tokens_per_fresh_round': round(sum(i['fresh_tokens'] for i in got)/sum(i['fresh'] for i in got), 4),
            'tokens_per_reused_round_by_depth': {k: {'rounds': n, 'tokens_per_round': round(t/n, 3)} for k, (n, t) in sorted(depth.items())},
            'tokens_per_s': round(rate(got), 3), 'gain_pct': round(100*(rate(got)/rate(base) - 1), 2), 'gain_lo95': round(lo, 2), 'gain_hi95': round(hi, 2)}
    (HERE/'reuse_depth.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'baseline {result["baseline_tokens_per_round"]} tokens/round; a reused round must commit {result["break_even_tokens_in_a_reused_round"]}')
    for name, p in result['policies'].items():
        print(f'{name}: {p["reused_rounds"]} reused / {p["fresh_rounds"]} fresh; fresh rounds {p["tokens_per_fresh_round"]} tokens; by depth {p["tokens_per_reused_round_by_depth"]}; '
              f'gain {p["gain_pct"]:+.2f}% [{p["gain_lo95"]:+.2f}, {p["gain_hi95"]:+.2f}]')


if __name__ == '__main__':
    main()
