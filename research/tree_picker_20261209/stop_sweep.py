#!/usr/bin/env python3
"""Set the tree size rule (--stop) for a picker without choosing it on the prompts it is scored on.

    OMP_NUM_THREADS=1 python stop_sweep.py suggest_1b_grow --seeds 3 --out h39_stop.json

Saved data, one CPU thread, about twenty minutes.  For every stop in the grid, the usual five-fold replay: the picker is
fitted once a fold and seed, as in harness.run, and replayed at each stop.  Then each fifth of the prompts takes the stop
that gives the most tokens/s on the other four fifths.  `over_pct` is against the same picker at --base, paired by prompt.
Every stop but --base, and the out-of-fold choice, get a row in results.csv.
"""
import argparse, json
import harness as h
import pickers

GRID = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('picker')
    ap.add_argument('--rows', type=int, default=64)
    ap.add_argument('--base', type=float, default=0.01)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    picker, done = pickers.PICKERS[a.picker], {s: {} for s in GRID}                     # stop -> prompt -> one result a seed
    for seed in range(a.seeds):
        for f in range(5):
            options = picker.fit([p for p in h.PROMPTS if h.fold(p.q) != f], seed)
            for p in h.PROMPTS:
                if h.fold(p.q) == f:
                    for s in GRID:
                        done[s].setdefault(p.q, []).append(h.replay(options, p, a.rows, s, picker.ms))
        print('seed', seed, 'done', flush=True)
    pool = lambda same: {k: ({w: sum(x[k][w] for x in same) for w in same[0][k]} if isinstance(same[0][k], dict) else sum(x[k] for x in same)) for k in same[0]}
    by = {s: [pool(done[s][p.q]) for p in h.PROMPTS] for s in GRID}
    base = by[a.base]
    out = {'basis': 'Llama-3.1-8B-Instruct, NF4 target, DFlash drafter, 32 GB/s, 80 MT-Bench first turns, five folds by prompt; tokens by oracle replay, time a projection (target and drafter from lab/price.py; the 1B from pickers.helper_ms, not compiled)',
           'picker': a.picker, 'rows_asked': a.rows, 'seeds': a.seeds, 'base_stop': a.base, 'grid': {str(s): h.score(by[s], base) for s in GRID}}
    chosen = {f: max(GRID, key=lambda s: h.tps([d for d, p in zip(by[s], h.PROMPTS) if h.fold(p.q) != f])) for f in range(5)}
    mix = [by[chosen[h.fold(p.q)]][i] for i, p in enumerate(h.PROMPTS)]
    out['out_of_fold'] = {'stop_by_fold': {str(f): s for f, s in chosen.items()}, **h.score(mix, base)}
    out['best_on_all_prompts'] = {'stop': max(GRID, key=lambda s: h.tps(by[s])), 'note': 'chosen on the prompts it is scored on; for reference, not a result'}
    (h.HERE/a.out).write_text(json.dumps(out, indent=1) + '\n')
    for s in GRID:
        if s != a.base:
            h.log(a.picker, a.rows, s, a.seeds, out['grid'][str(s)], f'stop sweep ({a.out})')
        print(s, json.dumps(out['grid'][str(s)]), flush=True)
    h.log(a.picker, a.rows, 'by fold', a.seeds, out['out_of_fold'], f'stop chosen for each fifth on the other four fifths ({a.out})')
    print('out of fold', json.dumps(out['out_of_fold']))
    print('best on all prompts', out['best_on_all_prompts'])


if __name__ == '__main__':
    main()
