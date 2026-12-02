"""Price the 24+4x10 layout using saved, sequentially re-anchored DFlash lists."""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from tools.dflash_tree_replay import best_first_tree

TEST = [86, 96, 106, 116, 126]
FIT = [81, 91, 101, 111, 121, 131, 141, 151]
BASE_MS = 194.798
WIDE_MS = 229.43


def token_tree(ids, scores, nodes):
    paths = best_first_tree(scores, nodes)
    return {tuple(ids[i][rank] for i, rank in enumerate(path)): sum(scores[i][rank] for i, rank in enumerate(path))
            for path in paths}


def walk(tree, continuation):
    length = 0
    while length < len(continuation) and tuple(continuation[:length+1]) in tree:
        length += 1
    return length


def count_rounds(jumps, optimal=False):
    remaining = [0] * (len(jumps)+1)
    for i in reversed(range(len(jumps))):
        end = min(len(jumps), i+jumps[i])
        remaining[i] = 1 + (min(remaining[i+1:end+1]) if optimal else remaining[end])
    return remaining[0]


def score_record(record):
    ids = record['h12']['ids'].tolist()
    scores = record['h12']['logprobs'].float().tolist()
    tokens = record['tokens']
    short = [token_tree(i, s, 10) for i, s in zip(ids, scores)]
    jumps = {k: [] for k in ('base24', 'wide64', 'four_prior_full_features', 'oracle_anchor_full_features')}
    for pos, (ix, lp) in enumerate(zip(ids, scores)):
        tree = token_tree(ix, lp, 23)
        cont = tokens[pos+1:]
        length = walk(tree, cont)
        jumps['base24'].append(1+length)
        jumps['wide64'].append(1+walk(token_tree(ix, lp, 63), cont))
        # Each extension is the ten best distinct descendants *of that anchor*
        # before possible overlap with the base. Only on-reference anchors can add output.
        anchors = sorted(tree, key=lambda p: tree[p] + 0.45*len(p), reverse=True)[:4]
        for key, candidates in [('four_prior_full_features', anchors),
                                ('oracle_anchor_full_features', [tuple(cont[:n]) for n in range(1, length+1)])]:
            best = length
            for path in candidates:
                d = len(path)
                if tuple(cont[:d]) == path:
                    best = max(best, d+walk(short[pos+d], cont[d:]))
            jumps[key].append(1+best)
    rounds = {k:count_rounds(v) for k,v in jumps.items()}
    rounds['oracle_anchor_dp'] = count_rounds(jumps['oracle_anchor_full_features'], optimal=True)
    return {'tokens': len(tokens), 'rounds': rounds}


if __name__ == '__main__':
    torch.set_num_threads(1)
    data = torch.load(ROOT/'run_logs/dflash_topk_sphinx_20261113/topk.pt', weights_only=True)['records']
    details = {qid:score_record(data[qid]) for qid in TEST}
    n = sum(d['tokens'] for d in details.values())
    summary = {}
    for key in next(iter(details.values()))['rounds']:
        rounds = sum(row['rounds'][key] for row in details.values())
        summary[key] = {'rounds':rounds, 'tokens_per_round':n/rounds}
    out = {'per_question':details, 'summary':summary}
    (HERE/'fork_oracle.json').write_text(json.dumps(out, indent=2)+'\n')
    print(json.dumps(summary, indent=2))
