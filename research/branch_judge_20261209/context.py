#!/usr/bin/env python3
"""Card H34: a third kind of evidence for the judge, what the text so far already says.  Saved data, one thread, minutes.

The text so far at a round is the question plus the answer up to and including the word the round starts from; a live
decoder has all of it.  Same network, folds, seeds and training as judge.py, with eight more columns.

  judge          drafter + word pairs (judge.py)         all            drafter + word pairs + text so far
  no_table       drafter + text so far: no word-pair table on the chip
  *_answer       the same, reading the answer only, not the question (exploratory)

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/context.py
"""
import bisect, collections, json, math, time
from pathlib import Path
import numpy as np
import judge as J
from transformers import AutoTokenizer
HERE = Path(__file__).resolve().parent
r, recs, price, M = J.r, J.recs, J.price, J.M
snap = next((Path.home()/'.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots').glob('*'))
tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
ask = {q['question_id']: q['turns'][0] for q in map(json.loads, (r.ROOT/'data/mt_bench/question.jsonl').read_text().splitlines())}
CTX = list(range(17, 25))


class Text:
    """Where each word, and each pair of words, was followed by what: positions in question + answer."""

    def __init__(self, rec, question):
        head = tok.encode(ask[rec['question_id']], add_special_tokens=False) if question else []
        self.n, self.s = len(head), head + rec['tokens']
        self.one, self.two, self.at = collections.defaultdict(list), collections.defaultdict(list), collections.defaultdict(list)
        for i, w in enumerate(self.s):
            self.at[w].append(i)
            if i:
                self.one[self.s[i - 1]].append(i)
            if i > 1:
                self.two[self.s[i - 2], self.s[i - 1]].append(i)
        self.cache = {}

    def evidence(self, o, a, b, c):
        key = (o, a, b, c.tobytes())
        if key in self.cache:
            return self.cache[key]
        end = self.n + o + 1                                    # positions below `end` are known: the root is at n + o
        out = np.zeros((len(c) + 1, 8), np.float32)

        def follow(hits):
            hits = hits[:bisect.bisect_left(hits, end)]
            return collections.Counter(self.s[i] for i in hits), len(hits), (self.s[hits[-1]] if hits else None)
        n2, t2, last2 = follow(self.one.get(b, []))
        n3, t3, last3 = follow(self.two.get((a, b), [])) if a is not None else ({}, 0, None)
        for j, w in enumerate(c.tolist()):
            out[j, 0], out[j, 1] = math.log1p(n2.get(w, 0)), math.log1p(n3.get(w, 0))
            out[j, 2], out[j, 3] = w == last2, w == last3
            out[j, 4] = math.log1p(bisect.bisect_left(self.at.get(w, []), end))
            out[j, 5] = n2.get(w, 0)/t2 if t2 else 0.0
        out[:, 6], out[:, 7] = math.log1p(t2), math.log1p(t3)
        self.cache[key] = out
        return out


BOOK = {v: {rec['question_id']: Text(rec, v) for rec in recs} for v in (True, False)}
USE = True                                                       # read the question too?
plain = J.features


def features(rec, o, k, a, b, spine, plp, prank):
    return np.concatenate([plain(rec, o, k, a, b, spine, plp, prank), BOOK[USE][rec['question_id']].evidence(o, a, b, J.slot(rec, o)[0][k])], 1)


def main():
    global USE
    t0 = time.time()
    J.features = features
    rows_, seeds = r.ROWS, J.SEEDS
    base = {n: [r.replay(J.P, rec, n, ('ddtree',)) for rec in recs] for n in rows_}
    got = {}
    for use in (True, False):
        USE = use
        X, Y, Q = J.examples()
        F = np.array([r.fold(q) for q in Q])
        tag = '' if use else '_answer'
        arms = {'all' + tag: J.DRAFT + J.PAIR + CTX, 'no_table' + tag: J.DRAFT + CTX}
        if use:
            arms = {'judge': J.DRAFT + J.PAIR, **arms}
        for name, cols in arms.items():
            for seed in (seeds if name in ('judge', 'all') else seeds[:1]):
                nets = {f: J.train(X[F != f], Y[F != f], cols, seed) for f in range(5)}
                for n in (rows_ if seed == 0 and use else (24,)):
                    got[name, n, seed] = [J.run(nets, rec, n) for rec in recs]
                    print(name, n, seed, round(J.tpr(got[name, n, seed]), 4), round(time.time() - t0), 's', flush=True)
    R = price.REFERENCE
    b24 = J.tpr(base[24])/(price.verify_ms(R, 24)[0] + price.dflash_draft_ms(R, 13)[0])
    out = {'prompts': len(recs), 'answer_words_longest': max(len(x['tokens']) for x in recs), 'arms': {}}
    for (name, n, seed), d in got.items():
        if seed:
            continue
        ms = price.verify_ms(R, n)[0] + price.dflash_draft_ms(R, 13)[0] + .5
        lo, hi = r.bootstrap(list(zip(d, base[n])))
        row = {'tokens_per_round': round(J.tpr(d), 4), 'gain_vs_ddtree_pct': round(100*(J.tpr(d)/J.tpr(base[n]) - 1), 2), 'lo95': round(lo, 2), 'hi95': round(hi, 2),
               'tokens_per_s_gain_vs_ddtree24_pct': round(100*(J.tpr(d)/ms/b24 - 1), 2)}
        if name != 'judge':
            ref = got['judge', n, 0]
            lo, hi = r.bootstrap(list(zip(d, ref)))
            row.update(over_judge_pct=round(100*(J.tpr(d)/J.tpr(ref) - 1), 2), over_judge_lo95=round(lo, 2), over_judge_hi95=round(hi, 2),
                       points_over_judge=round(100*(J.tpr(d) - J.tpr(ref))/J.tpr(base[n]), 2))
        out['arms'][f'{name}_{n}'] = row
    out['seeds_points_over_judge'] = [round(100*(J.tpr(got['all', 24, s]) - J.tpr(got['judge', 24, s]))/J.tpr(base[24]), 2) for s in seeds]
    # does it help more late in the answer?  gain over the judge by prompt length
    a = out['arms']['all_24']
    out['drop_rule_met'] = bool(a['points_over_judge'] < .5 or a['over_judge_lo95'] <= 0)
    out['seconds'] = round(time.time() - t0)
    (HERE/'context.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
