#!/usr/bin/env python3
"""Ceiling for pruning tree rows part-way through the target pass (card H24).  Arithmetic on saved yields, seconds.

The tree enters the target with 64 rows.  After k layers a probe keeps K rows for the next layers (optionally a
second cut to K2 rows after layer k2).  Weights still stream once per layer whatever the width, so only the
per-row work of the later layers shrinks.  Ceiling: the probe is perfect, so the round commits exactly what the
64-row DDTree commits (4.705 tokens per round, 80 prompts, research/conditional_blocks_20261201/ceiling.csv) and
costs nothing; row moves and mask rebuilds are free.  Baseline: DDTree at 24 rows on the same 80 prompts.

    OMP_NUM_THREADS=1 python research/midpass_compaction_20261208/bound.py
"""
import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402

R = price.REFERENCE
rows_csv = list(csv.DictReader(open(ROOT/'research/conditional_blocks_20261201/ceiling.csv')))
yield_of = {int(r['rows']): float(r['tokens_per_round']) for r in rows_csv if r['arm'] == 'ddtree'}
draft = price.dflash_draft_ms(R, 13)[0]
base = 1000*yield_of[24]/(price.verify_ms(R, 24)[0] + draft)

# (label, [(rows, layers), ...]) with the output head charged once, on the last stage
schedules = [('64 rows throughout', [(64, 32)]), ('24 rows throughout', [(24, 32)])]
for k in (0, 4, 8, 16):
    for K in (12, 16, 24):
        schedules.append((f'64 for {k} layers, then {K}', [(64, k), (K, 32 - k)]))
schedules.append(('64 for 8, 24 for 8, 12 for 16 (proposal)', [(64, 8), (24, 8), (12, 16)]))
schedules.append(('64 for 8, 16 for 8, 8 for 16 (proposal)', [(64, 8), (16, 8), (8, 16)]))

out = []
for label, stages in schedules:
    ms = draft
    for i, (n, layers) in enumerate(stages):
        if layers:
            ms += price.partial_pass_ms(R, n, layers, head=(i == len(stages) - 1))[0]
    tokens = yield_of[24] if label == '24 rows throughout' else yield_of[64]
    rate = 1000*tokens/ms
    out.append({'schedule': label, 'round_ms': round(ms, 3), 'tokens_per_round': tokens, 'tokens_per_s': round(rate, 3),
                'gain_vs_ddtree24_pct': round(100*(rate/base - 1), 2)})
with (HERE/'bound.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(out[0]))
    w.writeheader()
    w.writerows(out)
for r in out:
    print(r)
