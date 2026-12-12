#!/usr/bin/env python3
"""Pickers against a champion at the SAME tree size, paired by prompt.  (harness.py --against compares at 24 rows.)

    OMP_NUM_THREADS=1 python over.py suggest_1b suggest_1b_grow squeezed_1b_grow --seeds 3 --out h39.json

Saved data, one CPU thread, about a minute a picker and seed.  Each picker also gets a row in results.csv.
`over_pct` is the picker's tokens/s over the champion's, with a paired bootstrap interval over prompts.
"""
import argparse, json
import harness as h
import pickers


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('pickers', nargs='+')
    ap.add_argument('--champion', default='squeezed_1b')
    ap.add_argument('--rows', type=int, default=64)
    ap.add_argument('--stop', type=float, default=0.01)
    ap.add_argument('--seeds', type=int, default=3)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    seeds, path = tuple(range(a.seeds)), h.HERE/a.out
    champ = h.run_seeds(pickers.PICKERS[a.champion], a.rows, a.stop, seeds)
    out = {'basis': 'Llama-3.1-8B-Instruct, NF4 target, DFlash drafter, 32 GB/s, 80 MT-Bench first turns, five folds by prompt; tokens by oracle replay, time a projection (target and drafter from lab/price.py; the 1B from pickers.helper_ms, not compiled)',
           'rows_asked': a.rows, 'stop': a.stop, 'seeds': a.seeds, 'champion': {'picker': a.champion, **h.score(champ)}, 'pickers': {}}
    for name in a.pickers:
        out['pickers'][name] = h.score(h.run_seeds(pickers.PICKERS[name], a.rows, a.stop, seeds), champ)
        h.log(name, a.rows, a.stop, a.seeds, out['pickers'][name], f'against {a.champion} at the same tree size ({a.out})')
        path.write_text(json.dumps(out, indent=1) + '\n')
        print(name, json.dumps(out['pickers'][name]), flush=True)


if __name__ == '__main__':
    main()
