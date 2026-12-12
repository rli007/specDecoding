#!/usr/bin/env python3
"""Card H35: what a checker that takes the 1B helper's place would be worth, by the time it adds to a round.
Arithmetic on saved files, standard library only, seconds.  No replay, no model.

    python3 research/one_read_checker_20261211/bound.py        writes bound.json

The checker has no price yet: it needs its own compile, and no formula stands in for one.  So nothing here is a speed
claim for the checker.  The script asks the question the other way round: for each time c the checker might add to a
round, what would the saved replays read?

  keeps all      the checker ranks AND suggests as well as the 4-bit 1B: the tokens, rounds and tree sizes of the
                 champion suggest_1b_grow, with the 1B's time taken out and c put in
  ranks only     it ranks as well as the 1B and suggests nothing: the same for squeezed_1b
  keeps nothing  the tiny judge alone (judge_look), paying c for a checker that adds nothing

Old 80 prompts: research/tree_picker_20261209/rescore_per_prompt.json holds every prompt's tokens, rounds and ms, so
each gain carries the paired bootstrap interval of harness.py (same draws, same seed).  At c equal to the 1B's own
compiled time the script must give rescore.json's numbers again; it stops if it does not.  The 1B's time comes from
lab/price.py (helper_ms).  Fresh prompts: only pooled numbers were brought to the laptop, so those rows are pooled
arithmetic with no interval, on the second look of card H39 (fresh_look_H39_look2.json, the same scoring).

A share of the 1B's help between none and all is a straight line between two replays (tokens per round and ms per
round both), so those rows are a bound by interpolation, not a replay.

The anchors are compiled, but for another model: one decoder layer of Llama-3.2-1B's shape (width 2,048) with its
embedding, norm and full output head, 64 rows, a 128-token prefix in a 256-slot cache.  They say what a one-layer
reader of that shape costs on this chip.  The checker is a different module and still needs its own compile.
"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PICKER = ROOT/'research'/'tree_picker_20261209'
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402  (the only pricing code)

GRID = (0.0, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 25.0, 30.0)     # ms a round the checker might add
SHARES = (0.25, 1/3, 0.5, 0.75, 1.0)
BAR = 20.0


def interval(a, b, stat, n=4000, seed=20261209):
    """harness.interval, copied so that this script loads no data: a paired bootstrap over prompts."""
    rng, k = random.Random(seed), len(a)
    v = sorted(stat([a[i] for i in ix], [b[i] for i in ix]) for ix in ([rng.randrange(k) for _ in range(k)] for _ in range(n)))
    return v[int(.025*(n - 1))], v[int(.975*(n - 1))]


tps = lambda d: 1000*sum(x['tokens'] for x in d)/sum(x['ms'] for x in d)
tpr = lambda d: sum(x['tokens'] for x in d)/sum(x['rounds'] for x in d)
mpr = lambda d: sum(x['ms'] for x in d)/sum(x['rounds'] for x in d)
gain = lambda a, b: 100*(tps(a)/tps(b) - 1)


def main():
    basis = price.REFERENCE
    helper, note = price.helper_ms(basis, 64, 256)                    # the 1B's 64-row pass, compiled, plus its log-softmax
    assert helper is not None, note
    saved = json.loads((PICKER/'rescore.json').read_text())
    per = json.loads((PICKER/'rescore_per_prompt.json').read_text())
    order = sorted(per['today, 24 rows'], key=int)
    rows = {k: [per[k][q] for q in order] for k in per}
    base = rows['today, 24 rows']
    scorer = saved['helper_ms']['judge_look']                         # the assumed 0.5 ms of the tiny judge; every arm keeps it
    charged = {k: saved['helper_ms'][k] - scorer for k in ('judge_look', 'squeezed_1b', 'suggest_1b_grow')}
    assert abs(charged['suggest_1b_grow'] - helper) < 2e-3 and charged['judge_look'] == 0, (charged, helper)

    def at(name, c):
        """The arm's per-prompt results with its helper time replaced by c ms a round."""
        return [dict(x, ms=x['ms'] + x['rounds']*(c - charged[name])) for x in rows[name]]

    def read(name, c):
        d = at(name, c)
        lo, hi = interval(d, base, gain)
        return {'gain_pct': round(gain(d, base), 2), 'lo95': round(lo, 2), 'hi95': round(hi, 2)}

    for name in charged:                                              # at the 1B's own price: rescore.json again, or stop
        got, want = read(name, charged[name]), saved['pickers'][name]
        assert all(abs(got[k] - want[k]) < 1e-9 for k in got), (name, got, {k: want[k] for k in got})

    base_tps = tps(base)

    def ms_for(name, target_pct):
        """The checker time at which the arm reads target_pct over today's tree (pooled, exact)."""
        d = at(name, 0.0)
        return (1000*sum(x['tokens'] for x in d)/(base_tps*(1 + target_pct/100)) - sum(x['ms'] for x in d))/sum(x['rounds'] for x in d)

    labels = {'keeps_all': 'suggest_1b_grow', 'ranks_only': 'squeezed_1b', 'keeps_nothing': 'judge_look'}
    champion, judge = saved['pickers']['suggest_1b_grow']['gain_pct'], saved['pickers']['judge_look']['gain_pct']
    old = {'today_24_rows': {'tokens_per_round': round(tpr(base), 4), 'ms_a_round': round(mpr(base), 2), 'tokens_per_s': round(base_tps, 2)},
           'the_1b_champion_gain_pct': champion, 'tiny_judge_alone_gain_pct': judge, 'arms': {}}
    for label, name in labels.items():
        d = at(name, 0.0)
        old['arms'][label] = {'picker': name, 'tokens_per_round': round(tpr(d), 4), 'ms_a_round_before_the_checker': round(mpr(d), 2),
                              'gain_pct_at_checker_ms': {f'{c:g}': read(name, c) for c in GRID},
                              'points_lost_per_ms': round(gain(at(name, 0.0), base) - gain(at(name, 1.0), base), 2)}
        if label != 'keeps_nothing':
            old['arms'][label].update(checker_ms_at_which_it_reads_20_pct=round(ms_for(name, BAR), 2),
                                      checker_ms_at_which_it_equals_the_1b_champion=round(ms_for(name, champion), 2),
                                      checker_ms_at_which_it_equals_the_tiny_judge_alone=round(ms_for(name, judge), 2))

    # A share s of the 1B's help: a straight line from the tiny judge alone (s = 0) to the champion without the 1B's time (s = 1).
    tj, mj = tpr(at('judge_look', 0.0)), mpr(at('judge_look', 0.0))
    tc, mc = tpr(at('suggest_1b_grow', 0.0)), mpr(at('suggest_1b_grow', 0.0))
    line = lambda s, c: 100*(1000*(tj + s*(tc - tj))/(mj + s*(mc - mj) + c)/base_tps - 1)
    share_for = lambda pct, c: ((1 + pct/100)*base_tps*(mj + c)/1000 - tj)/((tc - tj) - (1 + pct/100)*base_tps*(mc - mj)/1000)
    old['by_share_of_the_1bs_help'] = {
        'what': 'a straight line between two replays, tokens per round and ms per round both; a bound, not a replay',
        'gain_pct': {f'{s:.2f}': {f'{c:g}': round(line(s, c), 2) for c in GRID} for s in SHARES},
        'share_pct_needed_for_20_pct': {f'{c:g}': round(100*share_for(BAR, c), 1) for c in GRID},
        'share_pct_needed_to_equal_the_1b_champion': {f'{c:g}': round(100*share_for(champion, c), 1) for c in GRID},
        'tokens_per_round_needed_at_the_tiny_judges_tree_sizes': {
            'what': 'tokens per round a picker must commit if its rounds cost what judge_look\'s do plus the checker',
            'for_20_pct': {f'{c:g}': round(price.needed_tokens(basis, 24, 0.0, 1 + BAR/100, base_tps, mj + c - price.verify_ms(basis, 24)[0]), 3) for c in GRID},
            'to_equal_the_1b_champion': {f'{c:g}': round(price.needed_tokens(basis, 24, 0.0, 1 + champion/100, base_tps, mj + c - price.verify_ms(basis, 24)[0]), 3) for c in GRID}}}

    # Fresh prompts: only pooled numbers reached the laptop.  The second look of card H39 (2026-12-11) is under the same
    # scoring as rescore.json, with the 1B at its compiled price; a pooled gain moves exactly with the time a round pays.
    look = json.loads((PICKER/'fresh_look_H39_look2.json').read_text())
    was = look['helper_ms']['suggest_1b_grow'] - look['helper_ms']['judge_look']
    assert abs(was - helper) < 2e-3, (was, helper)
    fresh = {}
    for half in ('locked', 'open'):
        d, j = look['groups'][half]['suggest_1b_grow'], look['groups'][half]['judge_look']
        g, ms = d['gain_pct'], d['ms_a_round']
        move = lambda c: round(100*((1 + g/100)*ms/(ms + c - was) - 1), 2)
        fresh[half] = {'what': 'pooled arithmetic on the second look of card H39 (fresh_look_H39_look2.json); no interval',
                       'tiny_judge_alone_gain_pct': j['gain_pct'], 'the_1b_champion_gain_pct': g,
                       'keeps_all_gain_pct_at_checker_ms': {f'{c:g}': move(c) for c in GRID},
                       'checker_ms_at_which_it_reads_20_pct': round(was + ms*((1 + g/100)/(1 + BAR/100) - 1), 2),
                       'checker_ms_at_which_it_equals_the_tiny_judge_alone': round(was + ms*((1 + g/100)/(1 + j['gain_pct']/100) - 1), 2)}

    run = json.loads((PICKER/'helper_compiled.json').read_text())['runs']['rows 64, prefix 128, cache 256']
    soft = helper - run['extrapolated_full_model_ms']
    out = {'basis': 'Llama-3.1-8B-Instruct, NF4 target with INT6 inputs, DFlash drafter, 32 GB/s, Voyager db08440; tokens by oracle replay of saved answers '
                    '(research/tree_picker_20261209/rescore_per_prompt.json, fresh_look_H39_look2.json); gains are tokens/s over DDTree at a fixed 24 rows on the same prompts. '
                    'The checker\'s own time is NOT priced: every row is "if it took c ms a round".',
           'the_1b_helper_ms': round(helper, 3), 'the_1b_helper_note': note, 'tiny_judge_scorer_ms_assumed': scorer,
           'compiled_anchors_for_another_model_ms': {
               'what': 'Llama-3.2-1B shape, one decoder layer compiled, 64 rows, 128-token prefix, 256-slot cache (research/tree_picker_20261209/helper_compiled.json); not the checker',
               'one_layer_with_embedding_norm_and_full_head': round(run['latency_ms'], 3), 'one_layer_alone': round(run['decoder_layer_ms'], 3),
               'embedding_norm_and_full_head': round(run['rest_ms'], 3), 'log_softmax_over_the_vocabulary_64_rows': round(soft, 3),
               'one_layer_with_head_and_log_softmax': round(run['latency_ms'] + soft, 3)},
           'old_80': old, 'fresh': fresh}
    (HERE/'bound.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
