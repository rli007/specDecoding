"""Which speculative-decoding knob matters most on Sphinx?  One-at-a-time sensitivity.

Every curve changes ONE knob and holds the rest at a baseline, then prices the result:

    speedup = tokens_per_round * plain_ms / round_ms

so a knob can only act through two channels: tokens committed per round (benefit) and the
time one round takes (cost).  The script reports both next to the speedup.

Methods and knobs
  EAGLE-3 tree      N rows verified, D drafter expansion levels (sequential passes), K frontier width
                    baseline N=32, D=5, K=10;  round = target(N) + D*frontier(K) + carry
  DFlash + DDTree   N rows verified, block = tokens drafted in ONE parallel pass
                    baseline N=32, block 13;   round = target(N) + one drafter pass
  Chain SD (1B)     k = draft length (k sequential 1B-model passes)
                    round = target(k+1) + draft_calls * one 1B pass

Acceptance (the numerator)
  EAGLE-3   exact free-run oracle replays (tools/eagle3_tree_replay.py):
              basis A  NF4/INT6 target features + INT6 drafter, 12 MT-Bench q, 1,820 tokens -> NF4 costs
              basis B  BF16 features + BF16 drafter, 6 MT-Bench q, 692 tokens             -> BF16 costs
            N=96/128 are re-scored from the saved N=64 pools (pool_replay.py), flagged.
  DFlash    research/dflash_ddtree_opt_20261112 (80 MT-Bench first turns, <=160 tokens, DDTree rule)
  Chain SD  voyager_out/llama31_instruct_draft_breadth_ctx512_20260904 (5 q x 2 turns x 512 tokens, FP16 models)
Costs (the denominator): compiled Voyager db08440 runs in research/fig2_sphinx_calibrated_20261103.

Outputs: curves.csv (every point), summary.csv (one row per knob and hardware basis).
"""
from __future__ import annotations

import csv
import importlib.util
import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASES = [('nf4', 64.0), ('nf4', 32.0), ('bf16', 64.0), ('bf16', 32.0)]
RUN_BASIS = {'nf4': 'A', 'bf16': 'B'}
BASELINE = {'N': 32, 'D': 5, 'K': 10}
DFLASH_BASELINE = {'N': 32, 'block': 13}
REPLAY_DIRS = ['run_logs/eagle3_tree_replay_20261103', 'run_logs/eagle3_depth_sweep_20261119',
               'run_logs/eagle3_sensitivity_20261128']
TOLERANCE = 0.03          # "as good as the best" band; about the question-bootstrap noise of the replays


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cost_sweep = module(ROOT/'research/dflash_cost_sweep_20261112/summarize.py', 'cost_sweep')
pool_replay = module(HERE/'pool_replay.py', 'pool_replay')
_, TARGET, EAGLE_COST = cost_sweep.load()


# --------------------------------------------------------------------------- costs
def target_ms(p, bw, n):
    return cost_sweep.target_ms(TARGET, bw, p, n)


def frontier_ms(p, bw, k):
    """One drafter expansion pass over K rows.  Compiled at K=4, 6, 10 (64 GB/s) and K=10 (32 GB/s).
    Other widths: straight line through the 64 GB/s compiles (0.015 ms/row at NF4), scaled to the basis."""
    w = {x: EAGLE_COST[(64.0, p, 'eagle3_frontier', x)] for x in (4, 6, 10)}
    scale = EAGLE_COST[(bw, p, 'eagle3_frontier', 10)]/w[10]
    if k == 10 or (bw == 64.0 and k in w):
        return w[k]*scale, ''
    slope = (w[10] - w[4])/6
    flag = 'frontier cost: linear in width from the K=4/6/10 compiles'
    if k < 4:
        flag += ' (no compile below 4 rows; a 1-row pass may be cheaper)'
    return (w[4] + slope*(k - 4))*scale, flag


def eagle_round_ms(p, bw, n, d, k):
    t, f1 = target_ms(p, bw, n)
    f, f2 = frontier_ms(p, bw, k)
    carry = EAGLE_COST[(bw, p, 'eagle3_carry', 4)]
    if t is None:
        return None, None, f1
    flags = [x for x in (f1 and f'target {f1}', f2) if x]
    return t + d*f + carry, {'target_ms': t, 'draft_ms': d*f + carry}, '; '.join(flags)


# --------------------------------------------------------------------------- EAGLE-3 acceptance
def load_eagle():
    """{(basis, N, D, K): {qid: (tokens, rounds)}} for every exact free-run replay on disk."""
    runs = {}
    for key, run_dir in pool_replay.exact_runs().items():
        s = json.loads((ROOT/run_dir/'summary.json').read_text())
        runs[key] = {'per_q': {q['question_id']: (q['appended'], q['rounds']) for q in s['questions']}, 'dir': run_dir}
    return runs


def rescored(runs, basis, n, d, k, donor_depth):
    """Acceptance of (N, D, K) on the round starts of every exact K=10 replay drafted to `donor_depth`.
    Pooling the donors (seven at D=5) gives one smooth curve in which every point is scored on the
    SAME rounds, so differences between points are not blurred by which rounds a run happened to visit."""
    donors = sorted(key for key in runs if key[0] == basis and key[2] == donor_depth and key[3] == 10)
    per_q, incomplete = {}, 0
    for key in donors:
        _, one, missing = pool_replay.tokens_per_round(runs[key]['dir'], n, d, None if k == 10 else k)
        for q, (t, c) in one.items():
            a, b = per_q.get(q, (0, 0))
            per_q[q] = (a + t, b + c)
        incomplete += missing
    return per_q, donors, incomplete


def rate(per_q, qids, round_ms):
    return sum(per_q[q][0] for q in qids)/(sum(per_q[q][1] for q in qids)*round_ms)


def bootstrap_ratio(per_q, ms, ref_q, ref_ms, seed=0, draws=2000):
    """95% interval of throughput(this)/throughput(reference), resampling questions (paired)."""
    rng = random.Random(seed)
    qids = sorted(per_q)
    ratios = sorted(rate(per_q, s, ms)/rate(ref_q, s, ref_ms)
                    for s in ([rng.choice(qids) for _ in qids] for _ in range(draws)))
    return ratios[int(0.025*draws)], ratios[int(0.975*draws) - 1]


def eagle_row(p, bw, n, d, k, knob, value, per_q, estimator, note=''):
    ms, parts, flag = eagle_round_ms(p, bw, n, d, k)
    if ms is None:
        return None                              # no compiled target at this N on this basis
    plain = TARGET[(bw, p)][1]
    tokens = sum(v[0] for v in per_q.values())
    rounds = sum(v[1] for v in per_q.values())
    return {'method': 'EAGLE-3', 'knob': knob, 'value': value, 'precision': p, 'gb_s': int(bw),
            'N': n, 'depth': d, 'width': k, 'block': '', 'tokens_per_round': tokens/rounds, 'round_ms': ms,
            'verify_ms': parts['target_ms'], 'draft_ms': parts['draft_ms'], 'plain_ms': plain,
            'speedup': tokens/rounds*plain/ms, 'questions': len(per_q), 'rounds_scored': rounds,
            'estimator': estimator, 'flag': '; '.join(x for x in (flag, note) if x), '_per_q': per_q}


N_AXIS = [2, 3, 4, 6, 8, 12, 16, 24, 32, 40, 48, 64, 96, 128]
K_AXIS = [1, 2, 3, 4, 5, 6, 8, 10]
D_EXACT, D_RESCORED = [3, 5, 7, 9], [1, 2]


def eagle_curves(runs):
    """Curves (one knob moves) plus `check` rows: exact replays of points a curve re-scored."""
    rows, checks = [], []
    n0, d0, k0 = BASELINE['N'], BASELINE['D'], BASELINE['K']
    for p, bw in BASES:
        basis = RUN_BASIS[p]
        curves = {'N': [], 'D': [], 'K': []}
        for n in N_AXIS:
            per_q, donors, _ = rescored(runs, basis, n, d0, k0, d0)
            curves['N'].append(eagle_row(p, bw, n, d0, k0, 'N', n, per_q, f're-scored on {len(donors)} exact D={d0} K=10 replays'))
        for k in K_AXIS:
            n = min(n0, k + d0*k*k + 1)          # K below 3 cannot fill 32 rows: the pool has K + D*K*K candidates
            per_q, donors, missing = rescored(runs, basis, n, d0, k, d0)
            note = '' if n == n0 else f'N={n}: the whole candidate pool (K={k} cannot fill {n0} rows)'
            if missing:
                note = '; '.join(x for x in (note, f'{missing} rounds had a frontier node the K=10 run never expanded (treated as a leaf)') if x)
            curves['K'].append(eagle_row(p, bw, n, d0, k, 'K', k, per_q, f're-scored on {len(donors)} exact D={d0} K=10 replays', note))
        for d in D_RESCORED:
            per_q, donors, _ = rescored(runs, basis, n0, d, k0, 3)
            curves['D'].append(eagle_row(p, bw, n0, d, k0, 'D', d, per_q, f're-scored on {len(donors)} exact D=3 K=10 replays',
                                         'shallower than any exact replay; may read 1-3% low'))
        for d in D_EXACT:
            curves['D'].append(eagle_row(p, bw, n0, d, k0, 'D', d, runs[(basis, n0, d, k0)]['per_q'], 'exact free-run replay'))
        for knob, curve in curves.items():
            curve = [r for r in curve if r]
            ref = next(r for r in curve if (r['N'], r['depth'], r['width']) == (n0, d0, k0))
            for r in curve:
                if r is not ref:
                    lo, hi = bootstrap_ratio(r['_per_q'], r['round_ms'], ref['_per_q'], ref['round_ms'])
                    r['vs_baseline'] = r['speedup']/ref['speedup']
                    r['vs_baseline_ci95'] = f'{lo:.3f}-{hi:.3f}'
            rows += curve
        for (b, n, d, k), run in sorted(runs.items()):       # exact replays that sit on the N or K curve
            on_n = (d, k) == (d0, k0) and n not in (n0,)
            on_k = d == d0 and k != k0
            if b == basis and (on_n or on_k):
                r = eagle_row(p, bw, n, d, k, 'N' if on_n else 'K', n if on_n else k, run['per_q'], 'exact free-run replay')
                if r:
                    checks.append(r)
        r = eagle_row(p, bw, n0, d0, k0, 'N', n0, runs[(basis, n0, d0, k0)]['per_q'], 'exact free-run replay')
        checks += [r, dict(r, knob='K', value=k0)]
    return rows, checks


def eagle_grid(runs):
    """Every exact replay priced on every basis: do the knobs interact?"""
    rows = []
    for p, bw in BASES:
        for (b, n, d, k), run in sorted(runs.items()):
            if b == RUN_BASIS[p]:
                r = eagle_row(p, bw, n, d, k, 'grid', '', run['per_q'], 'exact free-run replay')
                if r:
                    rows.append(r)
    return rows


# --------------------------------------------------------------------------- DFlash + DDTree
def dflash_curves():
    base = ROOT/'research/dflash_ddtree_opt_20261112'
    measured = {'bf16': json.loads((base/'policies.json').read_text()),
                'nf4': json.loads((base/'nf4_acceptance/policies.json').read_text())}
    rows = []
    for p, bw in BASES:
        plain = TARGET[(bw, p)][1]

        def points(acc, knob, select):
            data = measured[acc]
            tokens = {(a['horizon'], a['rows']): a['all80_tokens_per_round'] for a in data['acceptance']
                      if a['rule'] == 'ddtree'}
            out = []
            for c in data['curves']:
                if (c['bandwidth'], c['precision'], c['rule']) != (bw, p, 'ddtree') or not select(c):
                    continue
                block, n = c['horizon'] + 1, c['rows']
                draft = data['meta']['costs'][f'{int(bw)}_{p}']['draft_by_block'][str(block)]
                out.append({'method': 'DFlash + DDTree', 'knob': knob, 'value': n if knob == 'N' else block,
                            'precision': p, 'gb_s': int(bw), 'N': n, 'depth': '', 'width': '', 'block': block,
                            'tokens_per_round': tokens[(c['horizon'], n)], 'round_ms': c['round_ms'],
                            'verify_ms': c['round_ms'] - draft, 'draft_ms': draft, 'plain_ms': plain,
                            'speedup': c['all80_speedup'], 'questions': 80,
                            'rounds_scored': '',
                            'estimator': f'DDTree oracle replay, 80 MT-Bench first turns, {acc.upper()} acceptance',
                            'flag': '' if acc == p else 'BF16 acceptance on NF4 costs (NF4 measured only for blocks 10, 13)'})
            return sorted(out, key=lambda r: r['value'])
        rows += points(p, 'N', lambda c: c['horizon'] + 1 == DFLASH_BASELINE['block'])
        # the block sweep exists for all five sizes only with BF16 acceptance
        rows += points('bf16', 'block', lambda c: c['rows'] == DFLASH_BASELINE['N'])
    return rows


# --------------------------------------------------------------------------- chain SD
def chain_curves():
    figs = module(ROOT/'research/outline_20261116/make_figures.py', 'outline_figs')
    rows = []
    for bw in (64.0, 32.0):
        _, table = figs.best_standard_sd(bw)
        for p, r in table:
            rows.append({'method': 'Chain SD (1B draft)', 'knob': 'k', 'value': r['k'], 'precision': p, 'gb_s': int(bw),
                         'N': r['k'] + 1, 'depth': r['k'], 'width': 1, 'block': '', 'tokens_per_round': r['tokens'],
                         'round_ms': r['verify'] + r['draft'], 'verify_ms': r['verify'], 'draft_ms': r['draft'],
                         'plain_ms': r['plain'], 'speedup': r['speedup'], 'questions': 5, 'rounds_scored': '',
                         'estimator': 'live greedy runs, 5 writing questions x 2 turns x 512 tokens',
                         'flag': 'acceptance from FP16 models at every precision'})
    return rows


# --------------------------------------------------------------------------- summary
def summarise(rows):
    out = []
    keys = sorted({(r['method'], r['knob'], r['precision'], r['gb_s']) for r in rows},
                  key=lambda k: (BASES.index((k[2], float(k[3]))), k[0], k[1]))
    for method, knob, p, bw in keys:
        curve = sorted((r for r in rows if (r['method'], r['knob'], r['precision'], r['gb_s']) == (method, knob, p, bw)),
                       key=lambda r: r['value'])
        best = max(curve, key=lambda r: r['speedup'])
        worst = min(curve, key=lambda r: r['speedup'])
        band = [r['value'] for r in curve if r['speedup'] >= (1 - TOLERANCE)*best['speedup']]
        tokens = [r['tokens_per_round'] for r in curve]
        ms = [r['round_ms'] for r in curve]
        out.append({
            'method': method, 'knob': knob, 'precision': p, 'gb_s': bw,
            'tested': f"{curve[0]['value']}-{curve[-1]['value']}", 'points': len(curve),
            'best_value': best['value'], 'best_speedup': round(best['speedup'], 3),
            'worst_value': worst['value'], 'worst_speedup': round(worst['speedup'], 3),
            'swing_pct': round(100*(1 - worst['speedup']/best['speedup']), 1),
            'within_3pct_of_best': f'{band[0]}-{band[-1]}' if len(band) > 1 else str(band[0]),
            'tokens_per_round_range': f'{min(tokens):.2f}-{max(tokens):.2f}',
            'tokens_swing_pct': round(100*(max(tokens)/min(tokens) - 1), 1),
            'round_ms_range': f'{min(ms):.0f}-{max(ms):.0f}',
            'round_ms_swing_pct': round(100*(max(ms)/min(ms) - 1), 1),
        })
    return out


def marginal(rows):
    """Each step along a curve split into its two channels.  Because speedup = tokens / time,
    the three percentages obey (1 + speedup) = (1 + tokens)/(1 + time)."""
    out = []
    keys = sorted({(r['method'], r['knob'], r['precision'], r['gb_s']) for r in rows},
                  key=lambda k: (BASES.index((k[2], float(k[3]))), k[0], k[1]))
    for method, knob, p, bw in keys:
        curve = sorted((r for r in rows if (r['method'], r['knob'], r['precision'], r['gb_s']) == (method, knob, p, bw)),
                       key=lambda r: r['value'])
        for a, b in zip(curve, curve[1:]):
            units = b['value'] - a['value']
            out.append({'method': method, 'knob': knob, 'precision': p, 'gb_s': bw, 'from': a['value'], 'to': b['value'],
                        'tokens_pct': round(100*(b['tokens_per_round']/a['tokens_per_round'] - 1), 2),
                        'round_time_pct': round(100*(b['round_ms']/a['round_ms'] - 1), 2),
                        'speedup_pct': round(100*(b['speedup']/a['speedup'] - 1), 2),
                        'ms_per_unit': round((b['round_ms'] - a['round_ms'])/units, 3),
                        'tokens_pct_per_unit': round(100*(b['tokens_per_round']/a['tokens_per_round'] - 1)/units, 3),
                        'round_time_pct_per_unit': round(100*(b['round_ms']/a['round_ms'] - 1)/units, 3)})
    return out


def write(path, rows, cols=None):
    cols = cols or [c for c in rows[0] if not c.startswith('_')]
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({c: (round(v, 4) if isinstance(v, float) else v) for c, v in r.items()})


def main():
    runs = load_eagle()
    eagle, checks = eagle_curves(runs)
    rows = eagle + dflash_curves() + chain_curves()
    cols = ['method', 'knob', 'value', 'precision', 'gb_s', 'N', 'depth', 'width', 'block', 'tokens_per_round',
            'verify_ms', 'draft_ms', 'round_ms', 'plain_ms', 'speedup', 'vs_baseline', 'vs_baseline_ci95',
            'questions', 'rounds_scored', 'estimator', 'flag']
    write(HERE/'curves.csv', rows, cols)
    write(HERE/'eagle3_exact_checks.csv', checks, cols)
    write(HERE/'eagle3_grid.csv', eagle_grid(runs), cols)
    summary = summarise(rows)
    write(HERE/'summary.csv', summary)
    write(HERE/'marginal.csv', marginal(rows))
    for p, bw in BASES:
        print(f'\n== {p} @ {bw:.0f} GB/s  (plain {TARGET[(bw, p)][1]:.1f} ms/token)')
        print(f"{'method':18s} {'knob':6s} {'tested':8s} {'best':>5s} {'speedup':>8s} {'swing':>6s} {'within 3%':>10s}"
              f" {'tokens/round':>13s} {'round ms':>10s}")
        for s in sorted((s for s in summary if (s['precision'], s['gb_s']) == (p, int(bw))),
                        key=lambda s: -s['swing_pct']):
            print(f"{s['method']:18s} {s['knob']:6s} {s['tested']:8s} {s['best_value']!s:>5s} "
                  f"{s['best_speedup']:>7.3f}x {s['swing_pct']:>5.1f}% {s['within_3pct_of_best']:>10s} "
                  f"{s['tokens_per_round_range']:>13s} {s['round_ms_range']:>10s}")


if __name__ == '__main__':
    main()
