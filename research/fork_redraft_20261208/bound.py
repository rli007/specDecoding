#!/usr/bin/env python3
"""Upper bound for a trigger-gated second drafter pass conditioned on fork tokens (card H23).  CPU, saved lists, minutes.

Each round reads the DFlash block's own lists.  If the top-1 probability of one of the first `window` slots is
under `tau`, the round is triggered at the earliest such slot f: a second, serial drafter pass runs B blocks, each
holding the trunk (the top-1 tokens of slots before f) and one of the top B tokens at slot f, and the tree uses
those blocks' lists below the fork.  Untriggered rounds build the ordinary DDTree.

What a conditioned block would return is not saved.  As in research/conditional_blocks_20261201/ceiling.py, the
block is granted the quality of the block DFlash produced when anchored at the fork on the true path (it knew the
tokens AND had fresh target features), so every number is an upper bound.  Branches under a wrong trunk or fork
token keep the ordinary lists and scores.

Cost on a triggered round: one more DFlash pass of B blocks, priced as the compiled 13-row pass plus the per-row
slope of the compiled 13- and 17-row passes for the other (B - 1) x 13 rows (an extrapolation past 17 rows).

Selection: for each verifier width, the (tau, B, window) with the best tokens/s on four folds is scored on the
fifth (fold = (id % 10) // 2); a joint pick over width and setting is reported too.

    OMP_NUM_THREADS=1 python research/fork_redraft_20261208/bound.py
"""
from __future__ import annotations

import csv
import heapq
import importlib.util
import json
import math
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'research/draft_economy_20261201'))
from common import BASIS, fold, load, price  # noqa: E402

spec = importlib.util.spec_from_file_location('cb', ROOT/'research/conditional_blocks_20261201/ceiling.py')
cb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cb)

SLOTS = 12
ROWS = (24, 32, 48, 64)
TAUS = (0.5, 0.6, 0.7, 0.8, 0.9)
FORKS = (2, 3, 4)
WINDOWS = (1, 3)
RESAMPLES = 4000


def lists(rec, offset, d, fork):
    """(ids, log-probs) for 0-based slot d; below the fork slot the conditioned (fresh) block is used."""
    if fork is None or d <= fork:
        return rec['ids'][offset][d], rec['lp'][offset][d]
    return cb.lists_for(rec, offset, d, fork + 1)


def accepts(rec, offset, rows, fork):
    """Accepted drafts of one round; `fork` = slot whose true path is conditioned (None: ordinary DDTree)."""
    truth = rec['tokens'][offset + 1:offset + 1 + SLOTS]
    base_lp = rec['lp'][offset]
    true_ranks, true_lp = [], []
    for d, token in enumerate(truth):
        ids, lp = lists(rec, offset, d, fork)
        if ids is None or token not in ids:
            break
        true_ranks.append(ids.index(token))
        true_lp.append(lp)

    def child_lp(path):
        d = len(path)
        if d >= SLOTS:
            return None
        if d < len(true_lp) and tuple(true_ranks[:d]) == path:
            return true_lp[d]
        return base_lp[d]

    heap, chosen = [(-base_lp[0][0], (0,), base_lp[0])], set()
    while heap and len(chosen) < rows - 1:
        neg, path, lp_here = heapq.heappop(heap)
        chosen.add(path)
        nxt = child_lp(path)
        if nxt is not None:
            heapq.heappush(heap, (neg - nxt[0], path + (0,), nxt))
        r = path[-1]
        if r + 1 < len(lp_here):
            heapq.heappush(heap, (neg + lp_here[r] - lp_here[r + 1], path[:-1] + (r + 1,), lp_here))
    a = 0
    while a < len(true_ranks) and tuple(true_ranks[:a + 1]) in chosen:
        a += 1
    return a


def decide(rec, offset, tau, forks, window):
    """(triggered, conditioned fork slot or None).  Conditioned only if the true path is the trunk and a fork token."""
    ids, lp = rec['ids'][offset], rec['lp'][offset]
    f = next((s for s in range(window) if math.exp(lp[s][0]) < tau), None)
    if f is None:
        return False, None
    truth = rec['tokens'][offset + 1:offset + 1 + f + 1]
    if len(truth) < f + 1:
        return True, None
    trunk_ok = all(truth[s] == ids[s][0] for s in range(f))
    return True, (f if trunk_ok and truth[f] in ids[f][:forks] else None)


def replay(rec, rows, setting):
    """(tokens, rounds, triggered rounds) along this setting's own trajectory; setting None = DDTree."""
    tokens, offset, rounds, trig = rec['tokens'], 0, 0, 0
    while offset < len(tokens):
        fork = None
        if setting is not None:
            t, fork = decide(rec, offset, *setting)
            trig += t
        offset += 1 + accepts(rec, offset, rows, fork)
        rounds += 1
    return len(tokens), rounds, trig


def triggered_round_gain(rec, rows, setting):
    """Along DDTree's own trajectory: [(fork accepts - DDTree accepts)] on the rounds this setting triggers."""
    out, offset, tokens = [], 0, rec['tokens']
    while offset < len(tokens):
        base = accepts(rec, offset, rows, None)
        t, fork = decide(rec, offset, *setting)
        if t:
            out.append(accepts(rec, offset, rows, fork) - base)
        offset += 1 + base
    return out


def rate(items, verify, draft, extra):
    return 1000*sum(x[0] for x in items)/sum(x[1]*(verify + draft) + x[2]*extra for x in items)


def bootstrap(pairs, f, seed=20261208):
    rng, n = random.Random(seed), len(pairs)
    v = sorted(f([pairs[rng.randrange(n)] for _ in range(n)]) for _ in range(RESAMPLES))
    return v[int(0.025*(RESAMPLES - 1))], v[int(0.975*(RESAMPLES - 1))]


def main():
    records = load()
    draft = price.dflash_draft_ms(BASIS, 13)[0]
    row_ms = (price.dflash_draft_ms(BASIS, 17)[0] - draft)/4
    extra_for = {b: draft + (b - 1)*13*row_ms for b in FORKS}
    settings = [(t, b, w) for t in TAUS for b in FORKS for w in WINDOWS]
    verify = {n: price.verify_ms(BASIS, n)[0] for n in ROWS}
    base = {n: [replay(r, n, None) for r in records] for n in ROWS}
    base_rate = rate(base[24], verify[24], draft, 0.0)
    runs = {}
    for n in ROWS:
        for s in settings:
            runs[n, s] = [replay(r, n, s) for r in records]
        print(n, 'replayed', flush=True)

    def oof(candidates):
        """Out-of-fold pick among (rows, setting) candidates: per prompt, the run chosen on the other four folds."""
        picks, chosen = {}, [None]*len(records)
        for f in range(5):
            train = [i for i, r in enumerate(records) if fold(r['question_id']) != f]
            best = max(candidates, key=lambda c: rate([runs[c][i] for i in train], verify[c[0]], draft, extra_for[c[1][1]]))
            picks[f] = best
            for i, r in enumerate(records):
                if fold(r['question_id']) == f:
                    chosen[i] = (best, runs[best][i])
        return picks, chosen

    def oof_rate(chosen):
        return 1000*sum(x[0] for _, x in chosen)/sum(x[1]*(verify[c[0]] + draft) + x[2]*extra_for[c[1][1]] for c, x in chosen)

    table = []
    for label, cands in [(str(n), [(n, s) for s in settings]) for n in ROWS] + [('joint', [(n, s) for n in ROWS for s in settings])]:
        picks, chosen = oof(cands)
        got = oof_rate(chosen)
        pairs = list(zip(chosen, base[24]))
        lo, hi = bootstrap(pairs, lambda ps: 100*(oof_rate([a for a, _ in ps])/rate([b for _, b in ps], verify[24], draft, 0.0) - 1))
        tok = sum(x[0] for _, x in chosen)/sum(x[1] for _, x in chosen)
        trig = sum(x[2] for _, x in chosen)/sum(x[1] for _, x in chosen)
        if label != 'joint':
            n = int(label)
            same = sum(x[0] for x in base[n])/sum(x[1] for x in base[n])
        else:
            same = None
        table.append({'rows': label, 'tokens_per_round': round(tok, 4),
                      'tokens_per_round_gain_vs_ddtree_same_rows_pct': None if same is None else round(100*(tok/same - 1), 2),
                      'triggered_share_pct': round(100*trig, 2), 'tokens_per_s': round(got, 3),
                      'gain_vs_ddtree24_pct': round(100*(got/base_rate - 1), 2), 'gain_lo95': round(lo, 2), 'gain_hi95': round(hi, 2),
                      'picks': ' | '.join(f'{f}:{c[0]}r,tau{c[1][0]},B{c[1][1]},w{c[1][2]}' for f, c in picks.items())})
        print(table[-1], flush=True)
    # Ungated arms for reference: every setting's in-sample rate (the best one is optimistic by selection).
    grid = []
    for (n, s), items in runs.items():
        grid.append({'rows': n, 'tau': s[0], 'forks': s[1], 'window': s[2],
                     'tokens_per_round': round(sum(x[0] for x in items)/sum(x[1] for x in items), 4),
                     'triggered_share_pct': round(100*sum(x[2] for x in items)/sum(x[1] for x in items), 2),
                     'extra_ms_when_triggered': round(extra_for[s[1]], 3),
                     'tokens_per_s': round(rate(items, verify[n], draft, extra_for[s[1]]), 3),
                     'gain_vs_ddtree24_pct': round(100*(rate(items, verify[n], draft, extra_for[s[1]])/base_rate - 1), 2)})
    # The proposer's rule: accepted tokens added per triggered round at 48 rows, along DDTree's trajectory.
    per_setting = {}
    for s in settings:
        diffs = [d for r in records for d in triggered_round_gain(r, 48, s)]
        per_setting[s] = (sum(diffs)/len(diffs) if diffs else 0.0, len(diffs))
    best48 = max(per_setting, key=lambda s: per_setting[s][0])
    summary = {'basis': 'Llama-3.1-8B-Instruct NF4/INT6 target and DFlash drafter lists (run_logs/dflash_topk_sphinx_20261113/topk.pt), '
                        '80 MT-Bench first turns, oracle replay upper bound (conditioned blocks granted fresh-block quality); prices lab/price.py, '
                        'NF4 32 GB/s, Voyager db08440',
               'baseline_ddtree24_tokens_per_s': round(base_rate, 3),
               'ddtree_tokens_per_round': {str(n): round(sum(x[0] for x in base[n])/sum(x[1] for x in base[n]), 4) for n in ROWS},
               'second_pass_ms': {str(b): round(v, 3) for b, v in extra_for.items()},
               'out_of_fold': {t['rows']: t for t in table},
               'best_in_sample': max(grid, key=lambda g: g['tokens_per_s']),
               'proposer_rule_48_rows': {'most_favourable_setting': {'tau': best48[0], 'forks': best48[1], 'window': best48[2]},
                                         'added_tokens_per_triggered_round': round(per_setting[best48][0], 4),
                                         'triggered_rounds': per_setting[best48][1]}}
    (HERE/'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    for name, rows_ in (('out_of_fold.csv', table), ('grid.csv', grid)):
        with (HERE/name).open('w', newline='') as f:
            w = csv.DictWriter(f, fieldnames=list(rows_[0]))
            w.writeheader()
            w.writerows(rows_)
    print(json.dumps(summary['proposer_rule_48_rows']), json.dumps(summary['best_in_sample']))


if __name__ == '__main__':
    main()
