#!/usr/bin/env python3
"""Scoring pickers on prompts they were not fitted on (cards H02, H39).  The logic only: locked_modal.py runs it on Modal.

    OMP_NUM_THREADS=1 python fresh.py --check     the same code on the old 80 prompts, fold by fold: it must give the champion's
                                                  numbers in rescore.json, and guess pools of the saved shape.  Saved data, two minutes

A picker is fitted on one set of prompts and replayed on another; today's decoder is replayed on the same prompts in the
same call, and every gain carries a paired bootstrap interval over prompts.  Nothing here is tuned: SCORED is frozen.
"""
import json, sys
import numpy as np, torch
import harness as h
import pickers

N = 63                                                              # guesses the 1B reads at a position, plus the round's first token: 64 rows
SCORED = {'today': (24, 0.0, 1), 'judge_look': (64, 0.02, 3), 'suggest_1b_grow': (64, 0.02, 3),     # rows asked, stop, seeds.  Frozen 2026-12-10
          'today_sized': (64, 0.02, 1)}     # added 2026-12-11, before the second look: today's tree with the size rule, at the stop every fold of the old 80 chose
pool_seeds = lambda same: {k: ({w: sum(x[k][w] for x in same) for w in same[0][k]} if isinstance(same[0][k], dict) else sum(x[k] for x in same)) for k in same[0]}


def prompts_from(records, questions):
    """harness Prompts from a collection's records (topk.pt) and each question's token ids."""
    out = [h.Prompt(int(q), {'tokens': list(map(int, r['tokens'])), 'category': r['category'], 'question': list(map(int, questions[int(q)])),
                             'ids': r['h12']['ids'].to(torch.int32), 'lp': r['h12']['logprobs'].to(torch.float16)}) for q, r in sorted(records.items())]
    pickers.TEXT.update({p.q: pickers.Text(p) for p in out})
    return out


def pools(new, fit_on, seed=0):
    """The 63 guesses the 1B reads at every position: judge_chat's best, laid out as small_lm_pool.py laid out the old ones.
    The caller adds each prompt's `prompt` token ids."""
    options, out = pickers.PICKERS['judge_chat'].fit(fit_on, seed), {}
    for p in new:
        parents, words, depths = [], [], []
        for o in range(p.last):
            nodes = sorted(h.grow(options, p, o, N), key=len)
            where = {(): -1}
            for i, path in enumerate(nodes):
                where[path] = i
            assert len(nodes) == N and all(path[:-1] in where and where[path[:-1]] < i for i, path in enumerate(nodes))
            parents.append([where[path[:-1]] for path in nodes]), words.append([path[-1] for path in nodes]), depths.append([len(path) for path in nodes])
        out[p.q] = {'tokens': list(map(int, p.T)), 'parent': torch.tensor(parents, dtype=torch.int8).reshape(-1, N), 'word': torch.tensor(words, dtype=torch.int32).reshape(-1, N),
                    'depth': torch.tensor(depths, dtype=torch.int8).reshape(-1, N), 'cand': torch.tensor(p.ids[:p.last, :, :16], dtype=torch.int32)}
    return out


def learn(pool, scores):
    """Tell the pickers' helper about new prompts: the guesses the 1B read, and what it said (helper_modal.ask's arrays)."""
    helper = pickers.PICKERS['suggest_1b'].helper
    helper.ready()
    helper.f.update({k: scores[k].astype(np.int64 if '_ids_' in k else np.float32) for k in scores.files})
    for q, d in pool.items():
        for o, (par, wrd) in enumerate(zip(d['parent'].tolist(), d['word'].tolist())):
            path, where = [], {}
            for i, (a, w) in enumerate(zip(par, wrd)):
                path.append((path[a] if a >= 0 else ()) + (w,))
                where[path[i]] = i
            pickers.Helper.pool[q, o] = where


def replays(new, fit_on, scored=SCORED):
    """Each picker fitted on `fit_on` and replayed on `new`: {picker: [one result a prompt, summed over seeds]}."""
    out = {}
    for name, (rows, stop, seeds) in scored.items():
        picker, many = pickers.PICKERS[name], []
        for seed in range(seeds):
            options = picker.fit(fit_on, seed)
            many.append([h.replay(options, p, rows, stop, picker.ms) for p in new])
        out[name] = [pool_seeds(same) for same in zip(*many)]
    return out


def table(d, base):
    """One group's numbers, as harness.score gives them, against today's decoder on the same prompts."""
    why = {k: sum(x['why'][k] for x in d) for k in d[0]['why']}
    tries = max(1, sum(why[k] for k in ('picked', 'left_out', 'rank_17_32', 'not_listed')))
    out = {'prompts': len(d), 'tokens_per_round': round(h.tpr(d), 4), 'acceptance_per_token_pct': round(100*why['picked']/tries, 1),
           'rows': round(sum(x['rows'] for x in d)/sum(x['rounds'] for x in d), 1), 'ms_a_round': round(sum(x['ms'] for x in d)/sum(x['rounds'] for x in d), 2),
           'tokens_per_s': round(h.tps(d), 2)}
    if d is not base:
        lo, hi = h.interval(d, base, h.gain)
        out.update(gain_pct=round(h.gain(d, base), 2), lo95=round(lo, 2), hi95=round(hi, 2))
    return out


def report(results, groups):
    """{group: {picker: table}} for groups {name: [positions in the prompt list]}."""
    out = {}
    for g, ix in groups.items():
        if ix:
            base = [results['today'][i] for i in ix]
            out[g] = {name: table(base if name == 'today' else [d[i] for i in ix], base) for name, d in results.items()}
    return out


def check():
    """The old 80 prompts, each fold scored by pickers fitted on the other four: must equal rescore.json, where every fold
    chose the stop of 0.02 that SCORED fixes.  (Before the scoring change of 2026-12-11 this compared with h39_stop.json.)"""
    want = json.loads((h.HERE/'rescore.json').read_text())['pickers']['suggest_1b_grow']
    assert set(want['stop_by_fold'].values()) == {SCORED['suggest_1b_grow'][1]}
    scored = {k: SCORED[k] for k in ('today', 'suggest_1b_grow')}
    got = {k: [None]*len(h.PROMPTS) for k in scored}
    for f in range(5):
        new = [i for i, p in enumerate(h.PROMPTS) if h.fold(p.q) == f]
        res = replays([h.PROMPTS[i] for i in new], [p for p in h.PROMPTS if h.fold(p.q) != f], scored)
        for k in scored:
            for i, d in zip(new, res[k]):
                got[k][i] = d
        print('fold', f, 'done', flush=True)
    out = report(got, {'old 80': list(range(len(h.PROMPTS)))})['old 80']
    t, w = out['suggest_1b_grow'], {k: want[k] for k in ('tokens_per_round', 'acceptance_per_token_pct', 'rows', 'tokens_per_s', 'gain_pct', 'lo95', 'hi95')}
    same = all(abs(t[k] - w[k]) < 1e-9 for k in w)
    print('replay  ', 'ok ' if same else 'BAD', {k: t[k] for k in w}, 'known', w)
    two, old = h.PROMPTS[:2], torch.load(h.HERE/'inputs/pool.pt', weights_only=True)      # the pool builder: the saved shape, and nearly the saved guesses

    def paths(par, wrd):
        out = []
        for a, w in zip(par, wrd):
            out.append((out[a] if a >= 0 else ()) + (w,))
        return set(out)
    shape, cand, share = True, True, []
    for q in two:
        new = pools([q], [p for p in h.PROMPTS if h.fold(p.q) != h.fold(q.q)])[q.q]
        shape &= all(new[k].shape == old[q.q][k].shape and new[k].dtype == old[q.q][k].dtype for k in ('parent', 'word', 'depth', 'cand'))
        cand &= bool((new['cand'] == old[q.q]['cand']).all())
        share += [len(paths(new['parent'][o].tolist(), new['word'][o].tolist()) & paths(old[q.q]['parent'][o].tolist(), old[q.q]['word'][o].tolist()))/N for o in range(q.last)]
    share = float(np.mean(share))
    print('pools   ', 'ok ' if shape and cand and share > .9 else 'BAD', 'same shapes', shape, ' same drafter lists', cand, ' guesses shared with the saved pools', round(share, 3))
    return 0 if same and shape and cand and share > .9 else 1


if __name__ == '__main__':
    sys.exit(check() if '--check' in sys.argv else print(__doc__))
