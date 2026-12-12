#!/usr/bin/env python3
"""Card H35: the tree picker replayed with the checker in the 1B helper's place.  NOT RUN YET.
A laptop replay needs the owner's yes.  One thread, saved data, about ten minutes a version.  No model is loaded.

    OMP_NUM_THREADS=1 python3 research/one_read_checker_20261211/replay.py                       # width 1024 at 4 bits: the kill rule
    OMP_NUM_THREADS=1 python3 research/one_read_checker_20261211/replay.py w1024 w1024_words     # other versions, for the controls

It needs the checker's scores from checker_modal.py in run_logs/one_read_checker_20261211/<version>.npz.

The bench is research/tree_picker_20261209/harness.py, unchanged: the 80 MT-Bench first turns, five folds by prompt,
three seeds, today's 24-row tree replayed on the same prompts in the same call, paired bootstrap intervals.  The tree
size rule is chosen for each fifth of the prompts on the other four (rescore.sweep).  Two arms a version, the two the
1B was scored in:

  rank           the tiny judge with the checker's scores of the drafter's top 16 (the 1B's squeezed_1b)
  suggest_grow   that, plus the checker's 4 best tokens outside the top 16, and branches it has not read grow by the
                 tiny judge (the 1B's suggest_1b_grow, the champion)

THE CHECKER IS CHARGED NO TIME HERE.  It has no compiled price, and no formula stands in for one, so every gain in the
output is "if the checker were free": the most a checker with these scores could give, never a speed claim.  The kill
rule of card H35 reads suggest_grow of w1024_4bit against the champion with the 1B at its compiled price.  The output
also shows what each arm would read at other times a round, by arithmetic on its own rounds.

Before anything is scored the script replays judge_look and stops unless it gives rescore.json again, so the checker
is compared on a bench in the state the champion was scored in.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PICKER = ROOT/'research'/'tree_picker_20261209'
SCORES = ROOT/'run_logs'/'one_read_checker_20261211'
sys.path.insert(0, str(PICKER))
import harness as h  # noqa: E402  (the bench; not edited)
import pickers  # noqa: E402
import rescore  # noqa: E402  (its sweep: every stop on the grid, each fifth of the prompts taking the stop best on the other four)

SEEDS = 3
CHARGES = (0.0, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0)         # ms a round, for the "what if it took this long" rows
KILL_READS = ('suggest_grow', 'w1024_4bit')


class Read(pickers.Suggester):
    """The checker's saved scores, in the 1B's place: after every guess it read, its chance of each of the drafter's top
    16, and its own best tokens outside them.  Unlike the 1B's, its scores after the true tokens depend on the round
    they were drafted in, so they are kept by (position, slot)."""

    def ready(self):
        if self.f is None:
            f = np.load(SCORES/self.file)
            self.f = {k: f[k].astype(np.int64 if '_ids_' in k else np.float32) for k in f.files}
        pickers.Helper.ready(self)

    def lists(self, p, o, k, path=None):
        self.ready()
        if path:
            if path not in pickers.Helper.pool[p.q, o]:
                return None
            i = pickers.Helper.pool[p.q, o][path]
            lp, ids, own = self.f[f'after_{p.q}'][o, i], self.f[f'own_ids_{p.q}'][o, i], self.f[f'own_lp_{p.q}'][o, i]
        else:
            lp, ids, own = self.f[f'true_{p.q}'][o, k], self.f[f'ownt_ids_{p.q}'][o, k], self.f[f'ownt_lp_{p.q}'][o, k]
        base = p.ids[o, k, :16]
        new = [j for j in range(len(ids)) if ids[j] not in base][:self.own]
        return np.concatenate([base, ids[new]]), np.concatenate([lp, own[new]])


def arms(version):
    free = h.SCORER_MS                                              # the tiny judge's assumed 0.5 ms; nothing for the checker
    rank = pickers.Suggesting(f'the tiny judge with the scores of checker {version}', pickers.BASE, Read(f'{version}.npz', own=0), ms=free)
    suggest = pickers.Suggesting(f'that, and the checker\'s 4 best tokens outside the top 16', pickers.BASE, Read(f'{version}.npz', own=4), ms=free)
    return {'rank': rank, 'suggest_grow': pickers.Grown('that, and branches the checker has not read grow by judge_chat', suggest, pickers.PICKERS['judge_chat'])}


def main():
    versions = [a for a in sys.argv[1:] if not a.startswith('-')] or [KILL_READS[1]]
    missing = [v for v in versions if not (SCORES/f'{v}.npz').exists()]
    if missing:
        sys.exit(f'no scores for {missing} in {SCORES}: run checker_modal.py first (it needs the owner\'s yes)')
    saved = json.loads((PICKER/'rescore.json').read_text())['pickers']
    per = json.loads((PICKER/'rescore_per_prompt.json').read_text())
    fixed = h.today()                                              # today's tree at 24 rows, replayed here
    _, _, sized = rescore.sweep('today', 1)
    _, _, judge = rescore.sweep('judge_look', SEEDS)
    j = h.score(judge, sized)
    same = all(abs(j[k] - saved['judge_look'][k]) < 1e-9 for k in ('tokens_per_round', 'rows', 'gain_pct', 'lo95', 'hi95'))
    print('bench', 'ok ' if same else 'BAD', 'judge_look', {k: j[k] for k in ('tokens_per_round', 'gain_pct', 'lo95', 'hi95')}, flush=True)
    if not same:
        sys.exit('the bench no longer gives rescore.json for judge_look; nothing was scored')
    champion = [per['suggest_1b_grow'][str(p.q)] for p in h.PROMPTS]
    line = saved['suggest_1b_grow']['gain_pct']
    path = HERE/'replay.json'
    out = json.loads(path.read_text()) if path.exists() else {
        'basis': 'Llama-3.1-8B-Instruct, NF4 target with INT6 inputs, DFlash drafter, 32 GB/s, Voyager db08440, 80 MT-Bench first turns, five folds by prompt, three seeds, '
                 'tree size rule chosen out of fold; tokens by oracle replay; target and drafter time from lab/price.py; THE CHECKER IS CHARGED NO TIME (it has no compiled price), '
                 'so every gain is a bound, not a speed claim; gains are tokens/s over DDTree at a fixed 24 rows on the same prompts',
        'the_1b_champion_gain_pct': line, 'tiny_judge_alone_gain_pct': saved['judge_look']['gain_pct'], 'versions': {}}
    keep_path = HERE/'replay_per_prompt.json'
    keep = json.loads(keep_path.read_text()) if keep_path.exists() else {}
    for version in versions:
        out['versions'][version] = {}
        for arm, picker in arms(version).items():
            name = f'checker_{arm}_{version}'
            pickers.PICKERS[name] = picker
            by, chosen, mix = rescore.sweep(name, SEEDS)
            row = h.score(mix, sized)                               # gain over 24 rows; over_* is against today's tree with the size rule
            lo, hi = h.interval(mix, judge, h.gain)
            row.update(over_tiny_judge_pct=round(h.gain(mix, judge), 2), over_tiny_judge_lo95=round(lo, 2), over_tiny_judge_hi95=round(hi, 2))
            lo, hi = h.interval(mix, champion, h.gain)
            row.update(over_the_1b_champion_pct=round(h.gain(mix, champion), 2), over_the_1b_champion_lo95=round(lo, 2), over_the_1b_champion_hi95=round(hi, 2))
            row['gain_pct_if_the_checker_took_ms'] = {}
            for c in CHARGES:
                d = [dict(x, ms=x['ms'] + x['rounds']*c) for x in mix]
                lo, hi = h.interval(d, fixed, h.gain)
                row['gain_pct_if_the_checker_took_ms'][f'{c:g}'] = {'gain_pct': round(h.gain(d, fixed), 2), 'lo95': round(lo, 2), 'hi95': round(hi, 2)}
            out['versions'][version][arm] = {'stop_by_fold': {str(f): s for f, s in chosen.items()}, 'seeds': SEEDS, 'checker_ms_charged': 0.0, **row,
                                             'gain_pct_at_each_stop': {str(s): round(h.gain(by[s], fixed), 2) for s in rescore.GRID}}
            keep[name] = {p.q: {x: mix[i][x] for x in ('tokens', 'rounds', 'ms', 'rows')} for i, p in enumerate(h.PROMPTS)}
            print(name, json.dumps(out['versions'][version][arm]), flush=True)
            path.write_text(json.dumps(out, indent=1) + '\n')
            keep_path.write_text(json.dumps(keep) + '\n')
    got = out['versions'].get(KILL_READS[1], {}).get(KILL_READS[0])
    if got:
        out['kill_rule'] = {'reads': f'{KILL_READS[0]} of {KILL_READS[1]}, the checker charged no time', 'gain_pct': got['gain_pct'], 'line_the_1b_champion_gain_pct': line,
                            'met': got['gain_pct'] < line, 'reaches_20_pct_if_free': got['gain_pct'] >= 20.0}
        path.write_text(json.dumps(out, indent=1) + '\n')
        print('kill rule', json.dumps(out['kill_rule']))
    return 0


if __name__ == '__main__':
    sys.exit(main())
