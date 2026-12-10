#!/usr/bin/env python3
"""The BF16-pair acceptance gap on the same prompts as card H18's arms (audit follow-up).  CPU, saved lists, seconds.

CLAIMS.md A12's gap (+4.6% tokens per round at 24 rows) is measured on all 80 prompts; card H18's arms were scored on
the 40 test prompts and 8 validation prompts.  This replays the saved lists of both pairs, unchanged, on those
same prompt sets, with the same replay as research/make_rows_pay_20261130/dflash_bound.py:

  bf16   unquantized target's own answers and the drafter's lists from its features (run_logs/dflash_topk_20261112)
  nf4    the reference quantized pair (run_logs/dflash_topk_sphinx_20261113): identical to card H18's T0/D0 arm

and reports the paired gap with a 95% bootstrap interval over prompts (4,000 resamples).

    OMP_NUM_THREADS=1 python research/target_input_bits_20261201/gap_same_prompts.py
"""
from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('bound', ROOT/'research/make_rows_pay_20261130/dflash_bound.py')
bound = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bound)

SETS = {'test40': lambda q: q % 10 in (0, 2, 6, 7, 9), 'validation8': lambda q: q % 10 == 5, 'all80': lambda q: True}
ROWS = (24, 32, 64)
RESAMPLES = 4000


def bootstrap(pairs, seed=20261201):
    rng = random.Random(seed)
    n = len(pairs)
    stat = lambda items: 100*((sum(a[0] for a, _ in items)/sum(a[1] for a, _ in items))/(sum(b[0] for _, b in items)/sum(b[1] for _, b in items)) - 1)
    values = sorted(stat([pairs[rng.randrange(n)] for _ in range(n)]) for _ in range(RESAMPLES))
    return values[int(0.025*RESAMPLES)], values[int(0.975*RESAMPLES) - 1]


def main():
    torch.set_num_threads(1)
    data = {name: torch.load(ROOT/rel, weights_only=True)['records'] for name, rel in bound.SOURCES.items()}
    out = {'source': bound.SOURCES, 'replay': 'research/make_rows_pay_20261130/dflash_bound.py replay(), horizon 12 (block 13)', 'by_set': {}}
    for name, member in SETS.items():
        ids = sorted(q for q in data['nf4'] if member(q) and q in data['bf16'])
        entry = {'prompts': len(ids)}
        for rows in ROWS:
            per = {p: [bound.replay(data[p][q], 12, rows)[:2] for q in ids] for p in ('bf16', 'nf4')}
            tpr = {p: sum(t for t, _ in v)/sum(r for _, r in v) for p, v in per.items()}
            lo, hi = bootstrap(list(zip(per['bf16'], per['nf4'])))
            entry[str(rows)] = {'bf16_tokens_per_round': round(tpr['bf16'], 4), 'nf4_tokens_per_round': round(tpr['nf4'], 4),
                                'bf16_over_nf4_pct': round(100*(tpr['bf16']/tpr['nf4'] - 1), 2), 'lo95': round(lo, 2), 'hi95': round(hi, 2)}
        out['by_set'][name] = entry
    (HERE/'gap_same_prompts.json').write_text(json.dumps(out, indent=2) + '\n')
    for name, entry in out['by_set'].items():
        print(name, entry['prompts'], {rows: (entry[str(rows)]['nf4_tokens_per_round'], entry[str(rows)]['bf16_tokens_per_round'],
                                              entry[str(rows)]['bf16_over_nf4_pct'], entry[str(rows)]['lo95'], entry[str(rows)]['hi95']) for rows in ROWS})


if __name__ == '__main__':
    main()
