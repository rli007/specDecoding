#!/usr/bin/env python3
"""Card H29: plan and cost of the four-arm accuracy test, from saved data only.  Seconds, nothing is run.

1. The four arms already judged on 16 MT-Bench questions (research/typical_quality_20261117): the interaction, meaning
   the loss from loose acceptance on the 4-bit target minus the same loss on the unquantized target.
2. Seconds per token of the live EAGLE-3 harness in each arm (run_logs/eagle3_search_20261103/typval_*, tree N32_D7_K4).
3. How tight an interval N problems give.  SIMULATED: every arm's answer is an independent draw at the problem's own
   chance of being right, chances spread so that about 80% are right.  An assumption, on the cautious side.

    python research/four_way_accuracy_20261209/plan.py
"""
import collections, json, math, random, statistics as st
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RUNS, TREE, USD_S, TOKENS = ROOT/'run_logs/eagle3_search_20261103', 'N32_D7_K4', .000694 + 4*.0000131 + 32*.00000222, 200
out = {'usd_per_hour': round(3600*USD_S, 2), 'tokens_per_answer_assumed': TOKENS, 'saved_four_way': {}, 'seconds_per_answer': {}}
S = collections.defaultdict(dict)
for line in (ROOT/'research/typical_quality_20261117/judgments_gpt-4o-2024-08-06.jsonl').read_text().splitlines():
    r = json.loads(line)
    S[r['model']][r['question_id']] = float(r['score'])
for tree in ('N32D7K4', 'N64D7K10'):
    q = sorted(S['llama31-nf4-plain'])
    cell = [[S[m][x] for x in q] for m in ('llama31-bf16-plain', f'eagle3-bf16-typical-{tree}', 'llama31-nf4-plain', f'eagle3-nf4-typical-{tree}')]
    inter = [(d - c) - (b - a) for a, b, c, d in zip(*cell)]
    rng = random.Random(0)
    bs = sorted(st.mean(rng.choices(inter, k=len(inter))) for _ in range(10000))
    out['saved_four_way'][tree] = {'questions': len(q), 'original_strict': round(st.mean(cell[0]), 2), 'original_loose': round(st.mean(cell[1]), 2),
                                   'four_bit_strict': round(st.mean(cell[2]), 2), 'four_bit_loose': round(st.mean(cell[3]), 2),
                                   'interaction': round(st.mean(inter), 2), 'lo95': round(bs[250], 2), 'hi95': round(bs[9749], 2)}
shared = None
for arm, d in (('original_strict', 'typval_greedy'), ('original_loose', 'typval_typical'), ('four_bit_strict', 'typval_nf4_greedy'), ('four_bit_loose', 'typval_nf4_typical')):
    rec = json.loads((RUNS/d/f'{TREE}.json').read_text())['records']
    ids = {r['question_id'] for r in rec}
    shared = ids if shared is None else shared & ids
    s = sum(r['prefill_seconds'] + r['decode_seconds'] for r in rec)/sum(len(r['tokens']) for r in rec)
    out['seconds_per_answer'][arm] = round(s*TOKENS, 2)
out['questions_with_all_four_answers_saved'] = len(shared)
per = sum(out['seconds_per_answer'].values())
out['seconds_per_problem_all_arms'] = round(per, 1)
rng = random.Random(0)
inter, single = [], []
for _ in range(200000):
    p = 1/(1 + math.exp(-(2.2 + 2.6*rng.gauss(0, 1))))
    a, b, c, d = (rng.random() < p for _ in range(4))
    inter.append((d - c) - (b - a))
    single.append(d - c)
si, ss = st.pstdev(inter), st.pstdev(single)
out['by_problems'] = {str(n): {'usd': round(n*per*USD_S, 2), 'gpu_hours': round(n*per/3600, 2), 'interaction_half_width_points': round(196*si/math.sqrt(n), 1),
                               'one_loss_half_width_points': round(196*ss/math.sqrt(n), 1)} for n in (100, 200, 400, 1319)}
(HERE/'plan.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
