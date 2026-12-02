#!/usr/bin/env python3
"""Ceiling for deferred deep verification (card H04).  Arithmetic on saved compile costs; no model, no run.

The idea being bounded: on the balanced system a round costs one stream of the target's weights, and rows
are cheap.  So let `m` rounds in a row run only the first `k` layers over the tree (a shallow pass that
streams k/32 of the weights and accepts provisionally), then run the remaining 32-k layers ONCE over the
tokens those rounds committed, as rows of a single catch-up pass that also gives the authoritative check.
If a provisional token was wrong, everything after it is thrown away, so the output stays the target's own.

Two things are ASSUMED here and are not shown anywhere yet:
  1. a verdict read from layer k agrees with the full target on each token with probability `p`;
  2. the drafter can draft the next round without the deep target features it uses today.

    python research/deferred_verify_20261130/bound.py      writes bound.csv next to this file
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/'lab'))
import price  # noqa: E402

BASIS = price.REFERENCE
ROWS = 24                             # the baseline tree


def baseline_tokens():
    """Tokens per round of the baseline decoder, read from the published table (16 MT-Bench first turns, NF4, oracle replay)."""
    with price.SPHINX_NUMBERS.open(newline='') as f:
        return next(float(r['tokens_per_step']) for r in csv.DictReader(f)
                    if r['basis'] == 'NF4, 32 GB/s' and r['method'] == 'DFlash + DDTree' and int(r['verify_rows']) == ROWS)


TOKENS = baseline_tokens()


def kept(n, p):
    """Expected tokens that survive when each of n provisional tokens is right with probability p, in order."""
    return n if p >= 1 else p*(1 - p**n)/(1 - p)


def main():
    draft = price.dflash_draft_ms(BASIS, 13)[0]
    base = price.round_price(BASIS, TOKENS, ROWS, draft)
    out = []
    for k in (8, 12, 16, 20, 24):
        shallow = price.partial_pass_ms(BASIS, ROWS, k, head=False)[0]
        for m in (2, 3, 4):
            committed = m*TOKENS
            catch_rows = max(2, round(committed))
            catch, note = price.partial_pass_ms(BASIS, catch_rows, price.LAYERS - k, head=True)
            cycle_ms = m*(shallow + draft) + catch
            for p in (1.0, 0.99, 0.975, 0.95, 0.90):
                tokens = kept(committed, p)
                tok_s = 1000*tokens/cycle_ms
                out.append({'basis': BASIS.label, 'shallow_layers': k, 'shallow_rounds_per_catch_up': m, 'agreement_per_token': p,
                            'catch_up_rows': catch_rows, 'cycle_ms': round(cycle_ms, 2), 'tokens_kept': round(tokens, 3),
                            'tokens_per_s': round(tok_s, 2), 'gain_over_baseline_pct': round(100*(tok_s/base['tokens_per_s'] - 1), 1),
                            'baseline_tokens_per_s': round(base['tokens_per_s'], 2), 'catch_up_price': note})
    with (HERE/'bound.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    print(f'baseline {base["tokens_per_s"]:.2f} tok/s ({base["speedup"]:.3f}x), round {base["round_ms"]:.1f} ms')
    print('layers rounds | gain at agreement 1.00  0.99  0.975  0.95  0.90')
    for k in (8, 12, 16, 20, 24):
        for m in (2, 3, 4):
            cells = [r for r in out if r['shallow_layers'] == k and r['shallow_rounds_per_catch_up'] == m]
            print(f'  {k:2d}     {m}    | ' + '  '.join(f'{r["gain_over_baseline_pct"]:+6.1f}%' for r in cells))


if __name__ == '__main__':
    main()
