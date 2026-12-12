#!/usr/bin/env python3
"""Card H39: a TreeGraft-style baseline on our bench, against today's tree and against the champion.

    OMP_NUM_THREADS=1 python treegraft.py        saved data, one thread, about a quarter of an hour
    OMP_NUM_THREADS=1 python treegraft.py --arms treegraft_1b_read treegraft_1b_m4_read --out treegraft_read.json
                                                 the second adaptation: branches the 1B did not read do not grow

TreeGraft (lab/papers/treegraft-adaptive-multi-drafter-graftin.md, read) has the champion's mechanism: a stronger model
rescores a cheaper drafter's candidates and grafts its own guesses into one tree that the target checks.  It differs in how
the tree is built and in how often the stronger model runs.  This script measures both differences on our drafter, our
saved 1B scores and our prices.

1. The rule that builds the tree (`pickers.Grafted`): where the 1B read a branch, its chances replace the drafter's and its own
   top tokens join; elsewhere the drafter's chances stand; guesses are ranked by the chance of the whole path, with no
   trained judge.  Two arms: the 1B's top 10 join (TreeGraft's children per node) and its top 4 (the champion's).  Each is
   replayed at every stop in GRID with up to 64 rows, and each fifth of the prompts takes the stop that is best on the
   other four, as in rescore.py.  Also at a fixed 64 rows (stop 0), since TreeGraft cuts its tree to a fixed budget.
2. The call pattern.  The champion's 1B reads all its guesses in one pass a round.  TreeGraft calls its middle model once
   per drafting step (5 steps a round in its experiments) on the newest frontier.  On this chip every call streams the 1B's
   weights, so the same tokens are priced again with 5 calls a round, each at the compiled 1-row price: a lower bound,
   since a call reads up to 10 rows.  The stops are chosen again out of fold under that price.

Both arms are paired, prompt by prompt, with the champion's saved results (rescore_per_prompt.json, suggest_1b_grow) and
with today's tree at 24 rows, replayed in the same call.  Not modelled: TreeGraft's learned scheduler, which skips calls
where it predicts no gain; its n-gram cheap drafter (ours is DFlash); and a 1B with the whole conversation in view (the
saved scores are the 4-bit-rounded 1B that looks back 128 tokens).

Writes treegraft.json, and one row an arm in results_v2.csv.
"""
import argparse, json
import harness as h
import pickers

GRID = (0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05)             # as rescore.py
ARMS = ('treegraft_1b', 'treegraft_1b_m4')
CALLS = 5                                                          # TreeGraft's drafting steps a round (Sec 5.1, D=5)


def one_pass_ms():
    return pickers.SCORER_MS + pickers.helper_ms(128)


def per_call_ms(slots):
    ms, note = h.price.helper_ms(h.BASIS, 1, slots)
    assert ms is not None, note
    return pickers.SCORER_MS + CALLS*ms


def repriced(d, extra_old, extra_new):
    """The same replay with another fixed charge a round: tokens and rounds do not move."""
    return [{**x, 'ms': x['ms'] + x['rounds']*(extra_new - extra_old)} for x in d]


def out_of_fold(by):
    chosen = {f: max(GRID, key=lambda s: h.tps([d for d, p in zip(by[s], h.PROMPTS) if h.fold(p.q) != f])) for f in range(5)}
    return chosen, [by[chosen[h.fold(p.q)]][i] for i, p in enumerate(h.PROMPTS)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arms', nargs='+', default=list(ARMS))
    ap.add_argument('--out', default='treegraft.json')
    a = ap.parse_args()
    saved = json.loads((h.HERE/'rescore_per_prompt.json').read_text())
    champ = [saved['suggest_1b_grow'][str(p.q)] for p in h.PROMPTS]
    fixed = h.today()
    check = [saved['today, 24 rows'][str(p.q)] for p in h.PROMPTS]
    assert all(a['tokens'] == b['tokens'] and a['rounds'] == b['rounds'] and abs(a['ms'] - b['ms']) < 1e-6 for a, b in zip(fixed, check)), \
        'today\'s tree does not reproduce rescore_per_prompt.json'
    old = one_pass_ms()
    out = {'basis': 'Llama-3.1-8B-Instruct, NF4 target, DFlash drafter, 32 GB/s, 80 MT-Bench first turns (development tier), five folds by prompt; '
                    'tokens by oracle replay, time a projection: target and drafter from lab/price.py, the 1B from its compiles through lab/price.py',
           'scoring': 'of 2026-12-11, as rescore.py; the champion is suggest_1b_grow from rescore_per_prompt.json, paired by prompt',
           'grid': list(GRID), 'one_pass_ms': round(old, 3),
           'treegraft_calls_ms': {'256': round(per_call_ms(256), 3), '2048': round(per_call_ms(2048), 3)},
           'champion': {'tokens_per_round': round(h.tpr(champ), 4), 'rows': round(sum(x['rows'] for x in champ)/sum(x['rounds'] for x in champ), 1),
                        'tokens_per_s': round(h.tps(champ), 2), 'gain_pct': round(h.gain(champ, fixed), 2)},
           'arms': {}}
    for name in a.arms:
        picker = pickers.PICKERS[name]
        options = picker.fit(h.PROMPTS, 0)                         # nothing is fitted, so no folds are needed to build it
        by = {s: [h.replay(options, p, 64, s, picker.ms) for p in h.PROMPTS] for s in GRID + (0.0,)}
        chosen, mix = out_of_fold(by)
        arm = {'stop_by_fold': {str(f): s for f, s in chosen.items()}, **h.score(mix, champ),
               'gain_pct_at_each_stop': {str(s): round(h.gain(by[s], fixed), 2) for s in GRID},
               'fixed_64_rows': h.score(by[0.0], champ), 'treegraft_calls': {}}
        for slots in (256, 2048):
            new = per_call_ms(slots)
            rb = {s: repriced(by[s], old, new) for s in GRID}
            c2, m2 = out_of_fold(rb)
            arm['treegraft_calls'][str(slots)] = {'extra_ms_a_round': round(new, 3), 'stop_by_fold': {str(f): s for f, s in c2.items()}, **h.score(m2, champ)}
        out['arms'][name] = arm
        h.log(name, 64, 'by fold', 1, {k: v for k, v in arm.items() if not isinstance(v, dict)}, f'treegraft.py ({a.out}): TreeGraft-style baseline, one 1B pass a round, stop out of fold')
        (h.HERE/a.out).write_text(json.dumps(out, indent=1) + '\n')
        print(name, json.dumps({k: arm[k] for k in ('tokens_per_round', 'acceptance_per_token_pct', 'rows', 'gain_pct', 'lo95', 'hi95', 'over_pct', 'over_lo95', 'over_hi95')}), flush=True)


if __name__ == '__main__':
    main()
