#!/usr/bin/env python3
"""The one test bench for tree pickers (cards H34, H37).  Saved data, one CPU thread, seconds to a minute a run.

A picker decides which guesses of the draft tree the 4-bit target checks.  This file holds the data, the tree builder, the
replay, the price and the scoring.  Pickers live in pickers.py.

    cd research/tree_picker_20261209
    OMP_NUM_THREADS=1 python harness.py judge_chat                 score one picker at 24 rows
    OMP_NUM_THREADS=1 python harness.py judge_chat --rows 32       other tree sizes
    OMP_NUM_THREADS=1 python harness.py judge_chat --stop 0.02     stop adding guesses when the next one's chance is under 2%
    OMP_NUM_THREADS=1 python harness.py judge_chat --note "why"    the note goes into results.csv
    OMP_NUM_THREADS=1 python harness.py --check                    reproduce the known numbers (two minutes); must pass
    OMP_NUM_THREADS=1 python harness.py --list

Rules built in: five folds by prompt ((id % 10) // 2), so nothing is scored on a prompt it was fitted on; today's decoder
is scored on the same prompts in the same call; the gain carries a paired bootstrap interval over prompts; every run adds
a row to results_v2.csv.

Scoring changed on 2026-12-11, after the audit of card H39.  (1) A round that starts on an answer's last token has nothing
to guess.  Today's decoder was charged its 24 rows for it and a picker with --stop only 2; now each decoder is charged an
ordinary round of its own.  (2) The 1B helper's time comes from its compiles through lab/price.py (pickers.helper_ms), not
from a formula.  Runs before the change are in results.csv, which is frozen; nothing at 24 rows without a helper moved.
"""
import argparse, csv, datetime, heapq, json, random, sys, time
from pathlib import Path
import numpy as np, torch
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402  (the only pricing code)
S, LIST, V = 12, 32, 128256                                      # slots a block, words saved a slot, vocabulary
BASIS = price.REFERENCE                                          # NF4 target, 32 GB/s, 64x64 array
DRAFT_MS = price.dflash_draft_ms(BASIS, 13)[0]
VERIFY = {n: price.verify_ms(BASIS, n)[0] for n in range(2, 65)}
SCORER_MS = .5                                                   # assumed: building the tree and looking up word pairs
fold = lambda q: (q % 10)//2


class Prompt:
    def __init__(self, q, d):
        self.q, self.T, self.ask, self.kind = q, d['tokens'], d['question'], d['category']
        self.ids, self.lp = d['ids'].numpy().astype(np.int64), d['lp'].float().numpy().astype(np.float64)   # [position, slot, 32]
        self.last = len(self.T) - 1


PROMPTS = [Prompt(q, d) for q, d in sorted(torch.load(HERE/'inputs/rounds.pt', weights_only=True).items())]


def grow(options, p, o, budget, stop=0.0):
    """The tree: the `budget` guesses with the best chance.  options(p, o, path) gives [(log chance, token)] best first."""
    got, first = {}, options(p, o, ())
    heap, n = ([(-first[0][0], 0, (), 0, first)] if first else []), 1
    while heap and len(got) < budget:
        cost, _, pre, i, sib = heapq.heappop(heap)
        chance = np.exp(-cost)
        if chance < stop and got:
            break
        path = pre + (sib[i][1],)
        got[path] = chance
        if i + 1 < len(sib):
            heapq.heappush(heap, (cost + sib[i][0] - sib[i + 1][0], n, pre, i + 1, sib))
            n += 1
        if len(path) < S:
            ch = options(p, o, path)
            if ch:
                heapq.heappush(heap, (cost - ch[0][0], n, path, 0, ch))
                n += 1
    return got


def replay(options, p, rows, stop=0.0, extra_ms=0.0):
    """Decode the saved answer again.  Returns tokens, rounds, ms, and where each token tried was lost."""
    o, rounds, ms, why, used = 0, 0, 0.0, dict.fromkeys(('picked', 'left_out', 'rank_17_32', 'not_listed', 'all_12', 'over'), 0), 0
    sizes = []                                                    # rows of the rounds that had something to guess
    while o < len(p.T):
        tree = grow(options, p, o, rows - 1, stop) if o < p.last else {}
        k = 0
        while k < S and o + 1 + k <= p.last:
            if tuple(p.T[o + 1:o + 2 + k]) in tree:
                why['picked'] += 1
                k += 1
                continue
            at = np.nonzero(p.ids[o, k] == p.T[o + 1 + k])[0]
            why['not_listed' if not len(at) else 'left_out' if at[0] < 16 else 'rank_17_32'] += 1
            break
        else:
            why['all_12' if k == S else 'over'] += 1
        if o < p.last:
            size = max(2, len(tree) + 1) if stop else rows
            sizes.append(size)
        else:                                                     # nothing left to guess: an ordinary round of this decoder
            size = rows if not stop else max(2, round(sum(sizes)/len(sizes))) if sizes else 2
        o, rounds, ms, used = o + k + 1, rounds + 1, ms + VERIFY[size] + DRAFT_MS + extra_ms, used + size
    return {'tokens': len(p.T), 'rounds': rounds, 'ms': ms, 'why': why, 'rows': used}


def run(picker, rows=24, stop=0.0, seed=0):
    """Fit the picker on four folds, replay the fifth, for all five.  One result a prompt."""
    done = {}
    for f in range(5):
        options = picker.fit([p for p in PROMPTS if fold(p.q) != f], seed)
        for p in PROMPTS:
            if fold(p.q) == f:
                done[p.q] = replay(options, p, rows, stop, picker.ms)
    return [done[p.q] for p in PROMPTS]


def run_seeds(picker, rows=24, stop=0.0, seeds=(0,)):
    """As run, summed over training seeds, which smooths out training luck (about 0.3%)."""
    many = [run(picker, rows, stop, s) for s in seeds]
    out = []
    for same in zip(*many):
        out.append({k: ({w: sum(x[k][w] for x in same) for w in same[0][k]} if isinstance(same[0][k], dict) else sum(x[k] for x in same)) for k in same[0]})
    return out


def interval(a, b, stat, n=4000, seed=20261209):
    rng, k = random.Random(seed), len(a)
    v = sorted(stat([a[i] for i in ix], [b[i] for i in ix]) for ix in ([rng.randrange(k) for _ in range(k)] for _ in range(n)))
    return v[int(.025*(n - 1))], v[int(.975*(n - 1))]


tpr = lambda d: sum(x['tokens'] for x in d)/sum(x['rounds'] for x in d)
tps = lambda d: 1000*sum(x['tokens'] for x in d)/sum(x['ms'] for x in d)
gain = lambda a, b: 100*(tps(a)/tps(b) - 1)
_today = []


def today():
    if not _today:
        import pickers
        _today.append(run(pickers.PICKERS['today']))
    return _today[0]


def score(d, against=None):
    base, why = today(), {k: sum(x['why'][k] for x in d) for k in d[0]['why']}
    tries = sum(why[k] for k in ('picked', 'left_out', 'rank_17_32', 'not_listed'))
    lo, hi = interval(d, base, gain)
    out = {'tokens_per_round': round(tpr(d), 4), 'acceptance_per_token_pct': round(100*why['picked']/tries, 1), 'listed_not_picked_pct': round(100*why['left_out']/tries, 1),
           'rank_17_32_pct': round(100*why['rank_17_32']/tries, 1), 'not_in_top_32_pct': round(100*why['not_listed']/tries, 1),
           'rows': round(sum(x['rows'] for x in d)/sum(x['rounds'] for x in d), 1), 'ms_a_round': round(sum(x['ms'] for x in d)/sum(x['rounds'] for x in d), 2), 'tokens_per_s': round(tps(d), 2),
           'gain_pct': round(gain(d, base), 2), 'lo95': round(lo, 2), 'hi95': round(hi, 2)}
    if against:
        lo, hi = interval(d, against, gain)
        out.update(over_pct=round(gain(d, against), 2), over_lo95=round(lo, 2), over_hi95=round(hi, 2))
    return out


def log(name, rows, stop, seed, out, note=''):
    path = HERE/'results_v2.csv'                                  # results.csv: the runs before the scoring change of 2026-12-11
    cols = ['date', 'picker', 'rows_asked', 'stop', 'seeds', 'tokens_per_round', 'acceptance_per_token_pct', 'listed_not_picked_pct', 'rank_17_32_pct', 'not_in_top_32_pct', 'rows', 'ms_a_round', 'tokens_per_s', 'gain_pct', 'lo95', 'hi95', 'note']
    new = not path.exists()
    with path.open('a', newline='') as f:
        w = csv.DictWriter(f, cols, extrasaction='ignore')
        if new:
            w.writeheader()
        w.writerow({'date': datetime.date.today().isoformat(), 'picker': name, 'rows_asked': rows, 'stop': stop, 'seeds': seed, 'note': note, **out})


KNOWN = {'today': 4.3428, 'first_guess': 3.297, 'counts': 4.6242, 'judge': 4.6974, 'judge_chat': 4.7671, 'full_1b': 5.7083, 'squeezed_1b': 5.6059, 'perfect_16': 6.95, 'perfect_32': 8.042}


def main():
    import pickers
    ap = argparse.ArgumentParser()
    ap.add_argument('picker', nargs='?')
    ap.add_argument('--rows', type=int, default=24)
    ap.add_argument('--stop', type=float, default=0.0)
    ap.add_argument('--seeds', type=int, default=1, help='train this many times and pool; use 3 before believing a gain under 1%%')
    ap.add_argument('--against', help='also compare with this picker at 24 rows')
    ap.add_argument('--note', default='')
    ap.add_argument('--no-log', action='store_true')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--list', action='store_true')
    a = ap.parse_args()
    if a.list:
        for k, v in pickers.PICKERS.items():
            print(f'{k:20s} {(v.about or "").strip()}')
        return 0
    if a.check:
        bad = 0
        for k, want in KNOWN.items():
            t = time.time()
            d = run(pickers.PICKERS[k])
            got = round(tpr(d), 4)
            ok = abs(got - want) < (.03 if k in ('judge', 'judge_chat', 'full_1b', 'squeezed_1b') else 6e-4)      # trained ones vary with luck
            bad += not ok
            print('ok  ' if ok else 'BAD ', f'{k:14s} tokens per round {got}  known {want}   {gain(d, today()):+.2f}% tokens/s   {time.time() - t:.0f} s', flush=True)
        print('harness check', 'FAILED' if bad else 'passed')
        return bad
    seeds = tuple(range(a.seeds))
    d = run_seeds(pickers.PICKERS[a.picker], a.rows, a.stop, seeds)
    out = score(d, run_seeds(pickers.PICKERS[a.against], seeds=seeds) if a.against else None)
    if not a.no_log:
        log(a.picker, a.rows, a.stop, a.seeds, out, a.note)
    print(a.picker, json.dumps(out))
    return 0


if __name__ == '__main__':
    sys.modules['harness'] = sys.modules['__main__']               # pickers.py imports this same module
    sys.exit(main())
