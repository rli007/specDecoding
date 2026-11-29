"""Price the EAGLE-3 greedy depth sweep (run_sweep.sh) with the calibrated Sphinx costs.

Acceptance: offline CPU oracle replay, free-run, top-K 10.
  basis B = bf16_oracle_screen (6 MT-Bench q, 692 tokens)  -> priced at BF16
  basis A = quant_final        (12 MT-Bench q, 1,820 tokens, NF4/INT6 features + INT6 drafter) -> priced at NF4
Round cost (same convention as research/fig2_sphinx_calibrated_20261103/analyze.py):
  round_ms = target(N) + depth * frontier(width 10) + carry(width 4)
All ms are compiled Voyager numbers (db08440) from fig2_sphinx_calibrated_20261103/runs{,_bw32};
N=48 has no compile and is linearly interpolated (flagged in the CSV).
"""
from __future__ import annotations

import csv
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT/'run_logs/eagle3_depth_sweep_20261119'
OUT = Path(__file__).resolve().parent

# (precision, GB/s) -> pieces in ms
COST = {
    ('bf16', 64): {'plain': 261.695, 'frontier': 12.602, 'carry': 14.114,
                   'target': {32: 269.388, 40: 273.498, 50: 279.165, 64: 285.662}},
    ('nf4', 64): {'plain': 77.614, 'frontier': 6.474, 'carry': 6.224,
                  'target': {32: 142.632, 40: 145.273, 50: 148.596, 64: 153.480}},
    ('bf16', 32): {'plain': 519.512, 'frontier': 24.676, 'carry': 27.678,
                   'target': {32: 525.063, 64: 567.857}},
    ('nf4', 32): {'plain': 148.015, 'frontier': 7.209, 'carry': 7.828,
                  'target': {32: 169.721, 64: 197.948}},
}
BASIS_PRECISION = {'B': 'bf16', 'A': 'nf4'}


def target_ms(table, n):
    if n in table:
        return table[n], ''
    lo = max(k for k in table if k < n)
    hi = min(k for k in table if k > n)
    return table[lo] + (table[hi] - table[lo])*(n - lo)/(hi - lo), f'target interpolated N{lo}-N{hi}'


def load():
    runs = {}
    for path in sorted(RUNS.glob('*/summary.json')):
        s = json.loads(path.read_text())
        basis = path.parent.name.split('_')[0]
        c = s['config']
        runs[(basis, c['nodes'], c['depth'])] = {q['question_id']: (q['appended'], q['rounds']) for q in s['questions']}
    return runs


def rate(per_q, qids, round_ms):
    tokens = sum(per_q[q][0] for q in qids)
    rounds = sum(per_q[q][1] for q in qids)
    return tokens/(rounds*round_ms)          # tokens per ms


def main():
    runs = load()
    rng = random.Random(0)
    rows = []
    for (basis, n, d), per_q in sorted(runs.items()):
        p = BASIS_PRECISION[basis]
        qids = sorted(per_q)
        tokens = sum(v[0] for v in per_q.values())
        rounds = sum(v[1] for v in per_q.values())
        for bw in (64, 32):
            c = COST[(p, bw)]
            tgt, flag = target_ms(c['target'], n)
            round_ms = tgt + d*c['frontier'] + c['carry']
            tok_s = 1000*tokens/(rounds*round_ms)
            row = {'basis': basis, 'precision': p, 'gb_s': bw, 'N': n, 'depth': d, 'width': 10,
                   'questions': len(qids), 'tokens': tokens, 'rounds': rounds,
                   'tokens_per_round': round(tokens/rounds, 3), 'target_ms': round(tgt, 2),
                   'draft_ms': round(d*c['frontier'] + c['carry'], 2), 'round_ms': round(round_ms, 2),
                   'tok_s': round(tok_s, 2), 'speedup': round(tok_s*c['plain']/1000, 3), 'flag': flag}
            ref = runs.get((basis, n, 5))
            if ref and d != 5:      # paired question bootstrap of throughput vs depth 5 at the same N
                ref_ms = tgt + 5*c['frontier'] + c['carry']
                ratios = []
                for _ in range(2000):
                    sample = [rng.choice(qids) for _ in qids]
                    ratios.append(rate(per_q, sample, round_ms)/rate(ref, sample, ref_ms))
                ratios.sort()
                row['vs_d5'] = round(rate(per_q, qids, round_ms)/rate(ref, qids, ref_ms), 3)
                row['vs_d5_ci95'] = f'{ratios[50]:.3f}-{ratios[1949]:.3f}'
            rows.append(row)
    cols = ['basis', 'precision', 'gb_s', 'N', 'depth', 'width', 'questions', 'tokens', 'rounds', 'tokens_per_round',
            'target_ms', 'draft_ms', 'round_ms', 'tok_s', 'speedup', 'vs_d5', 'vs_d5_ci95', 'flag']
    with (OUT/'table.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    for p, bw in COST:
        sub = [r for r in rows if r['precision'] == p and r['gb_s'] == bw]
        if not sub:
            continue
        print(f'\n== {p} @ {bw} GB/s: tokens/round | speedup (x same-precision plain)')
        depths = sorted({r['depth'] for r in sub})
        print('N    ' + '  '.join(f'D{d:<14}' for d in depths))
        for n in sorted({r['N'] for r in sub}):
            cells = []
            for d in depths:
                r = next((x for x in sub if x['N'] == n and x['depth'] == d), None)
                cells.append(f"{r['tokens_per_round']:.3f} | {r['speedup']:.3f}x" if r else ' '*15)
            print(f'{n:<4} ' + '  '.join(cells))
        best = max(sub, key=lambda r: r['speedup'])
        print(f"best: N{best['N']} D{best['depth']} {best['speedup']}x, {best['tok_s']} tok/s")


if __name__ == '__main__':
    main()
