#!/usr/bin/env python3
"""Card H39: score the pickers again under the scoring of 2026-12-11, against a baseline that also sizes its tree.

    OMP_NUM_THREADS=1 python rescore.py        about an hour on the laptop; saved data, one thread

What changed in the scoring is at the top of harness.py: the empty last round is charged evenly, and the 1B's time comes
from its compiles.  For today's tree, judge_look, squeezed_1b and suggest_1b_grow this runs the five-fold replay at every
stop in GRID with up to 64 rows; each fifth of the prompts then takes the stop that is best on the other four fifths.

Every picker is set against two baselines on the same prompts: today's tree at a fixed 24 rows (the baseline of
lab/PROTOCOL.md), and today's tree with the same size rule, which separates better picking from better sizing.

Writes rescore.json (the numbers) and rescore_per_prompt.json (tokens, rounds, ms and rows of every prompt, so the paired
intervals can be recomputed without a replay), and one row a picker in results_v2.csv.
"""
import json
import harness as h
import pickers

GRID = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05)
SEEDS = {'today': 1, 'judge_look': 3, 'squeezed_1b': 3, 'suggest_1b_grow': 3}       # today's tree has nothing to train
pool = lambda same: {k: ({w: sum(x[k][w] for x in same) for w in same[0][k]} if isinstance(same[0][k], dict) else sum(x[k] for x in same)) for k in same[0]}


def sweep(name, seeds):
    """The picker at every stop, and the mix in which each fold takes the stop that is best on the other folds."""
    picker, done = pickers.PICKERS[name], {s: {} for s in GRID}
    for seed in range(seeds):
        for f in range(5):
            options = picker.fit([p for p in h.PROMPTS if h.fold(p.q) != f], seed)
            for p in h.PROMPTS:
                if h.fold(p.q) == f:
                    for s in GRID:
                        done[s].setdefault(p.q, []).append(h.replay(options, p, 64, s, picker.ms))
        print(name, 'seed', seed, 'done', flush=True)
    by = {s: [pool(done[s][p.q]) for p in h.PROMPTS] for s in GRID}
    chosen = {f: max(GRID, key=lambda s: h.tps([d for d, p in zip(by[s], h.PROMPTS) if h.fold(p.q) != f])) for f in range(5)}
    return by, chosen, [by[chosen[h.fold(p.q)]][i] for i, p in enumerate(h.PROMPTS)]


def main():
    fixed = h.today()                                              # today's tree, 24 rows
    out = {'basis': 'Llama-3.1-8B-Instruct, NF4 target, DFlash drafter, 32 GB/s, 80 MT-Bench first turns, five folds by prompt; tokens by oracle replay, '
                    'time a projection: target and drafter from lab/price.py, the 1B helper from its compiles through lab/price.py (64 rows, 256-slot cache, log-softmax borrowed)',
           'scoring': 'of 2026-12-11: the empty last round is charged as an ordinary round of each decoder; the tree size rule is chosen for each fifth of the prompts on the other four',
           'grid': list(GRID), 'helper_ms': {k: round(pickers.PICKERS[k].ms, 3) for k in SEEDS}, 'pickers': {}}
    keep = {'today, 24 rows': fixed}
    sized = None
    for name, seeds in SEEDS.items():
        by, chosen, mix = sweep(name, seeds)
        if name == 'today':
            sized = mix
        row = h.score(mix, None if name == 'today' else sized)     # gain over 24 rows; over_* is against today's tree with the size rule
        out['pickers'][name] = {'stop_by_fold': {str(f): s for f, s in chosen.items()}, 'seeds': seeds, **row,
                                'gain_pct_at_each_stop': {str(s): round(h.gain(by[s], fixed), 2) for s in GRID}}
        keep[name] = mix
        h.log(name, 64, 'by fold', seeds, row, 'rescore.py: scoring of 2026-12-11, stop chosen out of fold')
        (h.HERE/'rescore.json').write_text(json.dumps(out, indent=1) + '\n')
        print(name, json.dumps(out['pickers'][name]), flush=True)
    (h.HERE/'rescore_per_prompt.json').write_text(json.dumps({k: {p.q: {x: d[i][x] for x in ('tokens', 'rounds', 'ms', 'rows')} for i, p in enumerate(h.PROMPTS)}
                                                              for k, d in keep.items()}) + '\n')


if __name__ == '__main__':
    main()
