#!/usr/bin/env python3
"""Card H09/H28 follow-up, exploratory (no prediction written).  Saved data, seconds.

1. Do loose acceptance and extra rows fix the same misses?  Tokens per round from 24 to 64 rows, strict and loose.
2. What is loose acceptance worth at a 16K prefix, where a row costs far more?  Prices: compiled_bound.csv of
   research/longctx_verify_20261208 ('today' schedule: eager attention, see card H25's correction); short-context yields.
3. Of the words loose acceptance changes, how many sit where the quantized target already left the unquantized model?

    OMP_NUM_THREADS=1 python research/accept_then_check_20261209/rows.py
"""
import csv, glob, importlib.util, json, math
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
spec = importlib.util.spec_from_file_location('rp', HERE/'replay.py')
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)
KAPPA = 0.3
scores = {}
for p in glob.glob(str(ROOT/'run_logs/weight_sparse_verify_20261201/target_v2/q*.json')):
    j = json.load(open(p))
    scores[j['question_id']] = list(zip(j['sequential_top_ids'], j['sequential_top_logits']))
recs = [r for r in rp.pp.load() if r['question_id'] in scores]
tok = {}
W = (4, 6, 8, 10, 13, 16, 20, 24, 32, 64)
for n in W:
    tok['strict', n] = sum(len(r['tokens']) for r in recs)/sum(rp.sum_rounds(r, n) for r in recs)
    tok['loose', n] = rp.tpr(rp.loose(recs, scores, n, KAPPA))
out = {'prompts': len(recs), 'kappa': KAPPA,
       'strict_24_to_64_pct': round(100*(tok['strict', 64]/tok['strict', 24] - 1), 2),
       'loose_24_to_64_pct': round(100*(tok['loose', 64]/tok['loose', 24] - 1), 2), 'by_context': {}}
price = {(int(r['context']), int(r['rows'])): float(r['verify_ms']) + float(r['draft_ms'])
         for r in csv.DictReader(open(ROOT/'research/longctx_verify_20261208/compiled_bound.csv')) if r['schedule'] == 'today'}
for c in (1024, 16384):
    best = {}
    for a in ('strict', 'loose'):
        n = max((x for x in W if (c, x) in price), key=lambda x: tok[a, x]/price[c, x])
        best[a] = (n, 1000*tok[a, n]/price[c, n])
    out['by_context'][str(c)] = {'strict_rows': best['strict'][0], 'loose_rows': best['loose'][0], 'loose_gain_pct': round(100*(best['loose'][1]/best['strict'][1] - 1), 2)}
# 3: walk the 24-row loose decoder and look up the flag at each changed word
n_sw = n_dep = n_all = n_alldep = 0
for r in recs:
    js = json.load(open(ROOT/f"research/target_input_bits_20261201/runs_gpu/q{r['question_id']}.json"))['arms']['T0']
    if js['tokens'][:len(r['tokens'])] != r['tokens'][:len(js['tokens'])]:
        continue
    flag, T, S, o = js['bf16']['same_choice'], r['tokens'], scores[r['question_id']], 0
    n_all += len(flag); n_alldep += flag.count('0')
    while o < len(T):
        nodes, truth, path, k = rp.tree(r['question_id'], r, o, 23), T[o + 1:o + 13], (), 0
        while k < len(truth):
            if path + (truth[k],) in nodes:
                path += (truth[k],)
            else:
                pos = o + 1 + k
                ids, lg = S[pos] if pos < len(S) else ((), ())
                kids = [(math.exp(lg[i] - lg[0]), t) for i, t in enumerate(ids) if path + (t,) in nodes]
                if not kids or max(kids)[0] < KAPPA:
                    break
                path += (max(kids)[1],)
                if pos < len(flag):
                    n_sw += 1; n_dep += flag[pos] == '0'
            k += 1
        o += k + 1
out['changed_words'] = n_sw
out['changed_where_targets_already_differ_pct'] = round(100*n_dep/n_sw, 2)
out['all_words_where_targets_differ_pct'] = round(100*n_alldep/n_all, 2)
(HERE/'rows.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
