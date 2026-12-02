"""What typical acceptance buys, tree by tree, from the saved live runs.  No model, no new runs.

Each step of the saved EAGLE-3 typical runs (run_logs/eagle3_search_20261103/typ*) records
  appended          tokens committed under typical acceptance
  greedy_appended   tokens exact greedy acceptance would have committed ON THE SAME TREE
  relaxed_tokens    committed tokens that are not the target's argmax
so typical and greedy can be compared on identical states.

Output: typical_gain.csv.  "tokens_per_relaxed" = extra tokens gained per non-argmax token accepted.
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASE = ROOT/'run_logs/eagle3_search_20261103'


def main():
    rows = []
    for run in sorted(BASE.glob('typ*')):
        if 'smoke' in run.name:
            continue
        for path in sorted(run.glob('N*.json')):
            j = json.loads(path.read_text())
            if not j.get('typical'):
                continue                                     # greedy control runs
            steps = [s for r in j['records'] for s in r['steps']]
            n, d, k = map(int, re.match(r'N(\d+)_D(\d+)_K(\d+)', path.stem).groups())
            typical = sum(s['appended'] for s in steps)
            greedy = sum(s['greedy_appended'] for s in steps)
            relaxed = sum(s['relaxed_tokens'] for s in steps)
            rows.append({'run': run.name, 'tree': path.stem, 'precision': j['precision'], 'N': n, 'depth': d, 'width': k,
                         'questions': len(j['records']), 'rounds': len(steps),
                         'typical_tokens_per_round': round(typical/len(steps), 3),
                         'greedy_same_trees': round(greedy/len(steps), 3),
                         'gain_pct': round(100*(typical/greedy - 1), 1),
                         'relaxed_pct_of_output': round(100*relaxed/typical, 1),
                         'tokens_per_relaxed': round((typical - greedy)/relaxed, 2)})
    with (HERE/'typical_gain.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print('run | tree | precision | q | typical | greedy same trees | gain | relaxed % | tokens per relaxed')
    for r in sorted(rows, key=lambda r: (r['precision'], r['run'], r['width'] == 1, r['N'], r['depth'], r['width'])):
        if r['run'] in ('typsweep_1', 'typsweep_2', 'typval_nf4_typical') and 'spine' not in r['tree']:
            print(f"{r['run']:18s} | {r['tree']:11s} | {r['precision']:12s} | {r['questions']:2d} | "
                  f"{r['typical_tokens_per_round']:.3f} | {r['greedy_same_trees']:.3f} | {r['gain_pct']:+5.1f}% | "
                  f"{r['relaxed_pct_of_output']:4.1f}% | {r['tokens_per_relaxed']:.2f}")


if __name__ == '__main__':
    main()
