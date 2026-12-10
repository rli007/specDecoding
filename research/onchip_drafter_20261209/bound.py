#!/usr/bin/env python3
"""Card H27, rung 1: what a byte-light drafter could gain on the reference system.  Arithmetic, seconds.

Reference: NF4 target, 32 GB/s, 24-row DDTree, DFlash drafter (lab/price.py).  A drafter's price here is its DRAM bytes
at 32 GB/s plus its multiply-adds on the 4,096-MAC array at 50% utilisation.  The design priced: one recurrent
transformer-like cell of width d, reused at every step, 4-bit weights; a low-rank output head over the full vocabulary
streamed once per tree depth.  Attention state, launch overheads and the vector unit are NOT priced: this is a bound.

    OMP_NUM_THREADS=1 python research/onchip_drafter_20261209/bound.py
"""
import csv, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402

B, ROWS, V, GBPS = price.REFERENCE, 24, 128256, 32.0
verify, draft = price.verify_ms(B, ROWS)[0], price.dflash_draft_ms(B)[0]
y = next(float(r['tokens_per_round']) for r in csv.DictReader(open(ROOT/'research/sd_sensitivity_20261128/curves.csv'))
         if r['method'] == 'DFlash + DDTree' and r['knob'] == 'N' and r['precision'] == 'nf4' and r['gb_s'] == '32' and r['N'] == '24')
rate = lambda t, d: 1000*t/(verify + d)
base = rate(y, draft)
designs = []
for d, rank, depth in ((512, 128, 8), (512, 256, 8), (1024, 256, 8)):
    cell = 12*d*d                                    # attention 4 d^2 + feed-forward 8 d^2
    proj = 4096*d                                    # target feature in
    cell_mb, head_mb = (cell + proj)*0.5/1e6, V*rank*0.5/1e6
    bytes_mb = cell_mb + depth*head_mb
    macs = depth*ROWS*(2*cell + V*rank)              # two loops of the cell per step, full head for every row
    ms = bytes_mb/GBPS + macs/4096/0.5/1e6
    designs.append({'width': d, 'head_rank': rank, 'tree_depth': depth, 'reused_weights_mb': round(cell_mb, 2),
                    'streamed_mb_per_round': round(bytes_mb, 1), 'draft_ms': round(ms, 2),
                    'gain_at_dflash_acceptance_pct': round(100*(rate(y, ms)/base - 1), 2),
                    'break_even_tokens_per_round': round(y*(verify + ms)/(verify + draft), 3)})
out = {'verify_ms': round(verify, 3), 'dflash_draft_ms': round(draft, 3), 'dflash_mb_at_32_gbps': round(draft*GBPS, 0), 'dflash_tokens_per_round': y,
       'baseline_tokens_per_s': round(base, 3), 'free_drafter_gain_pct': round(100*(rate(y, 0)/base - 1), 2), 'designs': designs,
       'gain_pct_by_acceptance': {str(m): round(100*(rate(y*m, designs[1]['draft_ms'])/base - 1), 2) for m in (.85, .9, .95, 1, 1.05, 1.1)}}
(HERE/'bound.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
