#!/usr/bin/env python3
"""Ceiling for weight-sparse provisional verification (card H13).  Arithmetic on saved compiles; no model, no run.

The idea being bounded.  On the balanced system a target pass is a stream of weights, and the feed-forward
network (FFN) is most of that stream.  A *provisional* round streams only a fraction `keep` of each layer's FFN
neurons and accepts tokens with that thinner model.  After `m` provisional rounds one *full* round streams
everything and re-checks every provisional token as extra rows next to its own tree, so the committed text
is still the full target's.  The first provisional token the full pass disagrees with is replaced by the
full pass's own token and everything after it is thrown away.

Assumed here, not shown: each provisional token agrees with the full target with probability `p`,
independently; a provisional round commits as many tokens as a normal round; the hardware can fetch an
arbitrary subset of FFN neurons at the same bytes per neuron as a static half-width FFN (a controller
feature Sphinx does not have: hypothetical tier).

Two ways to choose the neurons are priced:
  prefix  the set is fixed before the fetch (from statistics of earlier exact tokens): FFN cost = keep
  gate    the whole gate projection is streamed first and decides: FFN cost = 1/3 + 2/3 * keep

    python research/weight_sparse_verify_20261201/bound.py      writes bound.csv next to this file
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402

BASIS = price.REFERENCE
ROWS = 24
ATTENTION_ONLY = ROOT/'research/sphinx_quality_20261130/attention_only_compile.json'     # the same layer with no FFN
HALF_WIDTH = ROOT/'research/row_pilots_20261130/half24_summary.json'                     # the same layer, half the FFN neurons


def baseline_tokens():
    with price.SPHINX_NUMBERS.open(newline='') as f:
        return next(float(r['tokens_per_step']) for r in csv.DictReader(f)
                    if r['basis'] == 'NF4, 32 GB/s' and r['method'] == 'DFlash + DDTree' and int(r['verify_rows']) == ROWS)


def layer_points():
    """(full layer ms, attention-only layer ms, half-width-FFN layer ms) at 24 rows, from three saved compiles."""
    price.costs()
    full = price.PARTS[BASIS][ROWS][0]
    attn = json.loads(ATTENTION_ONLY.read_text())
    half = json.loads(HALF_WIDTH.read_text())
    for js in (attn, half):
        assert js['tokens'] == ROWS and js['precision'] == 'nf4' and js['hardware']['dram_bandwidth'] == 32.0
        assert js['compiler_commit'].startswith(price.COMPILER)
    return full, attn['decoder_layer_ms'], half['decoder_layer_ms']


def ffn_ms(weight_fraction, full, attn, half):
    """FFN time for a fraction of its weights: straight lines through the three compiled points (0, 0.5, 1)."""
    f0, f5, f1 = 0.0, half - attn, full - attn
    w = weight_fraction
    return f0 + (f5 - f0)*w/0.5 if w <= 0.5 else f5 + (f1 - f5)*(w - 0.5)/0.5


def cycle_tokens(n, y, p):
    """Expected committed tokens of one cycle: n provisional tokens, then a full round that would add y.

    An error at provisional position j (probability p^(j-1) (1-p)) commits j-1 provisional tokens plus the
    full pass's own token there.  With no error the full round's tree counts too."""
    if p >= 1:
        return n + y
    whole, frac = int(n), n - int(n)
    total, alive = 0.0, 1.0
    for j in range(1, whole + 1):
        total += alive*(1 - p)*j
        alive *= p
    if frac:                                    # a fractional last token, weighted by its share
        total += alive*(1 - p**frac)*(whole + 1)
        alive *= p**frac
    return total + alive*(n + y)


def main():
    y = baseline_tokens()
    draft = price.dflash_draft_ms(BASIS, 13)[0]
    base = price.round_price(BASIS, y, ROWS, draft)
    full, attn, half = layer_points()
    rest = price.PARTS[BASIS][ROWS][1]
    out = []
    for rule in ('prefix', 'gate'):
        for keep in (0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875):
            weights = keep if rule == 'prefix' else 1/3 + 2*keep/3
            layer = attn + ffn_ms(weights, full, attn, half)
            provisional = price.LAYERS*layer + rest + draft
            for m in (0, 1, 2, 3, 4):           # m = 0 is "every round provisional, never re-checked" (lossy)
                if m == 0:
                    for p in (1.0,):
                        tok_s = 1000*y/provisional
                        out.append(row(rule, keep, weights, layer, provisional, 'all provisional (lossy)', p, None, provisional, y, tok_s, base))
                    continue
                n = m*y
                catch_rows = ROWS + max(1, round(n))
                verify, note = price.verify_ms(BASIS, catch_rows)
                cycle_ms = m*provisional + verify + draft
                for p in (1.0, 0.995, 0.99, 0.985, 0.98, 0.97, 0.95, 0.90):
                    tokens = cycle_tokens(n, y, p)
                    out.append(row(rule, keep, weights, layer, provisional, f'{m} provisional + 1 full', p, catch_rows, cycle_ms, tokens,
                                   1000*tokens/cycle_ms, base, note))
    with (HERE/'bound.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    parts = {'basis': BASIS.label, 'rows': ROWS, 'baseline_tokens_per_round': y, 'baseline_round_ms': base['round_ms'],
             'baseline_tokens_per_s': base['tokens_per_s'], 'draft_ms': draft, 'layer_ms': full, 'attention_only_layer_ms': attn,
             'half_width_ffn_layer_ms': half, 'ffn_ms_per_layer': full - attn, 'ffn_ms_per_round': price.LAYERS*(full - attn),
             'ffn_share_of_round_pct': 100*price.LAYERS*(full - attn)/base['round_ms'],
             'attention_side_ms_per_round': price.LAYERS*attn, 'head_and_rest_ms': rest,
             'half_width_ffn_cost_ratio': (half - attn)/(full - attn)}
    (HERE/'anatomy.json').write_text(json.dumps(parts, indent=2) + '\n')
    print(f'baseline {base["tokens_per_s"]:.2f} tok/s, round {base["round_ms"]:.2f} ms; FFN {parts["ffn_ms_per_round"]:.1f} ms '
          f'({parts["ffn_share_of_round_pct"]:.1f}% of the round); half-width FFN costs {100*parts["half_width_ffn_cost_ratio"]:.1f}% of the full FFN')
    for rule in ('prefix', 'gate'):
        print(f'\n{rule}: gain over baseline, schedule "3 provisional + 1 full", by agreement per token')
        print(' keep | lossy all-provisional | p=1.00   0.995    0.99    0.98    0.97    0.95')
        for keep in (0.25, 0.375, 0.5, 0.75):
            lossy = next(r for r in out if r['rule'] == rule and r['keep'] == keep and r['schedule'].startswith('all'))
            cells = [next(r for r in out if r['rule'] == rule and r['keep'] == keep and r['schedule'].startswith('3 ') and r['agreement_per_token'] == p)
                     for p in (1.0, 0.995, 0.99, 0.98, 0.97, 0.95)]
            print(f' {keep:4} |        {lossy["gain_over_baseline_pct"]:+6.1f}%        | ' + '  '.join(f'{c["gain_over_baseline_pct"]:+6.1f}%' for c in cells))


def row(rule, keep, weights, layer, provisional, schedule, p, catch_rows, cycle_ms, tokens, tok_s, base, note=''):
    return {'basis': BASIS.label, 'rule': rule, 'keep': keep, 'ffn_weight_fraction': round(weights, 4), 'provisional_layer_ms': round(layer, 4),
            'provisional_round_ms': round(provisional, 2), 'schedule': schedule, 'agreement_per_token': p,
            'full_round_rows': catch_rows if catch_rows is not None else '', 'cycle_ms': round(cycle_ms, 2), 'tokens_per_cycle': round(tokens, 3),
            'tokens_per_s': round(tok_s, 2), 'gain_over_baseline_pct': round(100*(tok_s/base['tokens_per_s'] - 1), 1),
            'baseline_tokens_per_s': round(base['tokens_per_s'], 2), 'full_round_price': note}


if __name__ == '__main__':
    main()
