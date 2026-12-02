#!/usr/bin/env python3
"""The one way to say "method X beats the baseline by Y%".  Standard library only.

Input: a CSV that a study script wrote, one row per prompt and arm, with the columns
    prompt_id, arm, tokens, rounds
Both arms must cover exactly the same prompts: the baseline is scored in the same script, on the same
prompts, as the method.  A baseline number taken from another study is refused by construction.

    python3 lab/gain.py research/x/per_prompt.csv --baseline ddtree24 --method mine \
        --rows 24 --method-rows 32 --block 13 --extra-ms 2.0

What it prints: pooled tokens per round for each arm, each arm priced through lab/price.py on the
reference system (or --basis), the paired gain in tokens/s, and a 95% interval from a bootstrap over
prompts (10,000 resamples, fixed seed).  It then says which of the protocol's lines the result crosses.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import price  # noqa: E402

RESAMPLES, SEED = 10000, 0
SMALL, RECORD, HEADLINE = 16, 5.0, 20.0        # prompts below which a result is a pilot; percent lines from PROTOCOL.md section 3


def load(path, baseline, method):
    arms = {baseline: {}, method: {}}
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            if row['arm'] in arms:
                if row['prompt_id'] in arms[row['arm']]:
                    raise SystemExit(f'prompt {row["prompt_id"]} appears twice for arm `{row["arm"]}`: one row per prompt and arm')
                arms[row['arm']][row['prompt_id']] = (float(row['tokens']), float(row['rounds']))
    for name, data in arms.items():
        if not data:
            raise SystemExit(f'no rows for arm `{name}` in {path}')
    if set(arms[baseline]) != set(arms[method]):
        only = sorted(set(arms[baseline]) ^ set(arms[method]))
        raise SystemExit(f'the two arms do not cover the same prompts ({len(only)} differ, for example {only[:5]}). '
                         'Score the baseline on the same prompts in the same script.')
    return arms


def rate(data, prompts, round_ms):
    """Tokens per second for a list of prompts (pooled: total tokens / total rounds / round time)."""
    tokens = sum(data[p][0] for p in prompts)
    rounds = sum(data[p][1] for p in prompts)
    return 1000.0 * tokens / (rounds * round_ms), tokens / rounds


def main(argv=None):
    ap = argparse.ArgumentParser(description='Paired gain of a method over the baseline, priced on the accelerator model.')
    ap.add_argument('csv')
    ap.add_argument('--baseline', required=True)
    ap.add_argument('--method', required=True)
    ap.add_argument('--rows', type=int, required=True, help='tree rows of the baseline')
    ap.add_argument('--method-rows', type=int, help='tree rows of the method (default: same as the baseline)')
    ap.add_argument('--block', type=int, default=13, help='DFlash block length, prices the drafter')
    ap.add_argument('--draft-ms', type=float, help='drafter cost per round, if it is not a DFlash block')
    ap.add_argument('--method-block', type=int, help='DFlash block length of the method, if it differs from the baseline')
    ap.add_argument('--method-draft-ms', type=float, help='drafter cost per round of the method, if it differs from the baseline')
    ap.add_argument('--extra-ms', type=float, default=0.0, help='added work per round for the method (scorer, extra pass, cache work)')
    ap.add_argument('--basis', nargs=2, metavar=('PRECISION', 'GBPS'), default=['nf4', '32'])
    ap.add_argument('--json', action='store_true')
    args = ap.parse_args(argv)
    basis = price.Basis(args.basis[0].lower(), float(args.basis[1]))
    draft = args.draft_ms if args.draft_ms is not None else price.dflash_draft_ms(basis, args.block)[0]
    arms = load(args.csv, args.baseline, args.method)
    prompts = sorted(arms[args.baseline])
    base_price = price.round_price(basis, 1.0, args.rows, draft)
    method_draft = draft
    if args.method_draft_ms is not None:
        method_draft = args.method_draft_ms
    elif args.method_block:
        method_draft = price.dflash_draft_ms(basis, args.method_block)[0]
    meth_price = price.round_price(basis, 1.0, args.method_rows or args.rows, method_draft, args.extra_ms)
    if base_price['speedup'] is None or meth_price['speedup'] is None:
        raise SystemExit(f'no price on {basis.label} for these row counts: {base_price.get("note")} / {meth_price.get("note")}')
    b_rate, b_tpr = rate(arms[args.baseline], prompts, base_price['round_ms'])
    m_rate, m_tpr = rate(arms[args.method], prompts, meth_price['round_ms'])
    rng = random.Random(SEED)
    ratios = []
    for _ in range(RESAMPLES):
        sample = [rng.choice(prompts) for _ in prompts]
        ratios.append(rate(arms[args.method], sample, meth_price['round_ms'])[0] / rate(arms[args.baseline], sample, base_price['round_ms'])[0])
    ratios.sort()
    gain = 100.0 * (m_rate / b_rate - 1)
    low, high = (100.0 * (ratios[int(q * RESAMPLES)] - 1) for q in (0.025, 0.975))
    plain = 1000.0 / base_price['plain_ms']
    result = {
        'basis': basis.label, 'prompts': len(prompts),
        'baseline': {'arm': args.baseline, 'rows': args.rows, 'tokens_per_round': round(b_tpr, 4), 'tokens_per_s': round(b_rate, 3), 'speedup': round(b_rate / plain, 4)},
        'method': {'arm': args.method, 'rows': args.method_rows or args.rows, 'extra_ms': args.extra_ms, 'tokens_per_round': round(m_tpr, 4), 'tokens_per_s': round(m_rate, 3), 'speedup': round(m_rate / plain, 4)},
        'gain_pct': round(gain, 2), 'interval_95_pct': [round(low, 2), round(high, 2)],
        'interval_excludes_zero': low > 0 or high < 0, 'pilot': len(prompts) < SMALL,
        'goes_in_claims': low > 0 and gain >= RECORD and len(prompts) >= SMALL, 'clears_headline_bar': low > 0 and gain >= HEADLINE and len(prompts) >= SMALL,
        'tier': 'acceptance as the study measured it, joined to a Voyager projection through lab/price.py',
    }
    if args.json:
        print(json.dumps(result, indent=1))
        return 0
    print(f'{basis.label}, {len(prompts)} prompts, paired' + ('   [PILOT: under 16 prompts; do not promote]' if result['pilot'] else ''))
    for arm, priced in (('baseline', base_price), ('method', meth_price)):
        a = result[arm]
        print(f'  {arm:8s} {a["arm"]:18s} {a["rows"]:3d} rows  {a["tokens_per_round"]:.3f} tokens/round  {a["tokens_per_s"]:.2f} tokens/s  {a["speedup"]:.3f}x'
              f'  [verify {priced["note"]}; draft {priced["draft_ms"]:.2f} ms; extra {priced["extra_ms"]:.2f} ms]')
    print(f'  gain     {gain:+.2f}% tokens/s, 95% interval {low:+.2f}% to {high:+.2f}% (bootstrap over prompts)')
    if not result['interval_excludes_zero']:
        print('  -> the interval includes zero: not a gain')
    elif gain < RECORD:
        print(f'  -> a real difference, under {RECORD:g}%: it stays on the card and does not go into CLAIMS.md section A')
    elif gain < HEADLINE:
        print(f'  -> a gain; under the {HEADLINE:g}% headline bar')
    else:
        print(f'  -> clears the {HEADLINE:g}% headline bar on these prompts')
    return 0


if __name__ == '__main__':
    sys.exit(main())
