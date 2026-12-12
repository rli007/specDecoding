#!/usr/bin/env python3
"""Why does a DDTree round stop, unquantized against 4-bit?  Saved DFlash lists, 80 MT-Bench first turns, 24 rows.

Oracle replay of the greedy answer each target gave.  One record per round.  Outcome of a round:
  full block   all 12 drafted words accepted          ended   the answer finished inside the block
  otherwise the word the target wanted, at the stop, was in the drafter's list for that slot at rank
  1 (its own first choice, but the tree kept no path to it), 2-3, 4-10, 11-32, or not in the 32 at all.
`had_guess` says whether the tree held any guess at that spot.  Word kinds come from the tokenizer.

    OMP_NUM_THREADS=1 python research/acceptance_failures_20261209/classify.py
"""
import collections, csv, heapq, json, random, re
from pathlib import Path
import torch
from transformers import AutoTokenizer
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = {'bf16': 'dflash_topk_20261112', 'nf4': 'dflash_topk_sphinx_20261113'}
ROWS, H = 24, 12
STOP = set('a an the and or but if of to in on at by for with from as is are was were be been being it its this that these those he she they we you i his her their our your my not no do does did have has had will would can could should may might must so than then there here which who what when where how also into about over more most some any all each such'.split())
CATS = ['full block', 'ended', 'rank 1', 'rank 2-3', 'rank 4-10', 'rank 11-32', 'not listed']


def best_tree(ids, lp, budget):
    heap, nodes = [(-lp[0][0], (0,))], set()
    while len(nodes) < budget and heap:
        cost, path = heapq.heappop(heap)
        d = len(path)
        nodes.add(tuple(ids[i][j] for i, j in enumerate(path)))
        if d < len(ids):
            heapq.heappush(heap, (cost - lp[d][0], path + (0,)))
        j = path[-1]
        if j + 1 < len(ids[d - 1]):
            heapq.heappush(heap, (cost + lp[d - 1][j] - lp[d - 1][j + 1], path[:-1] + (j + 1,)))
    return nodes


def load(prec):
    t = torch.load(ROOT/f'run_logs/{SRC[prec]}/topk.pt', weights_only=True, map_location='cpu')['records']
    return {q: {'tokens': list(map(int, r['tokens'])), 'ids': r['h12']['ids'].tolist(), 'lp': r['h12']['logprobs'].float().tolist(), 'category': r['category']} for q, r in t.items()}


def kind(prev, s):
    if re.search(r'\d', s):
        return 'number'
    if not re.search(r'[^\W_]', s):
        return 'punctuation or layout'
    if not s.startswith((' ', '\n')) and prev and prev[-1].isalpha():
        return 'middle of a word'
    if re.search(r'[.!?:\n]\W*$', prev or '\n'):
        return 'first word of a sentence or line'
    return 'small word (the, of, is)' if s.strip().lower() in STOP else 'other word'


def category(k, left, ids, want):
    if k == H:
        return 'full block', None
    if k >= left:
        return 'ended', None
    rank = ids[k].index(want) + 1 if want in ids[k] else None
    c = 'not listed' if rank is None else 'rank 1' if rank == 1 else 'rank 2-3' if rank <= 3 else 'rank 4-10' if rank <= 10 else 'rank 11-32'
    return c, rank


def rounds(q, r, text):
    T, o, out = r['tokens'], 0, []
    while o < len(T):
        truth = T[o + 1:o + 1 + H]
        nodes = best_tree(r['ids'][o], r['lp'][o], ROWS - 1)
        k = 0
        while k < len(truth) and tuple(truth[:k + 1]) in nodes:
            k += 1
        c, rank = category(k, len(T) - o - 1, r['ids'][o], T[o + 1 + k] if k < len(truth) else None)
        pos = o + 1 + k
        fail = c not in ('full block', 'ended')
        out.append({'question_id': q, 'offset': o, 'accepted': k, 'outcome': c, 'rank': rank or '', 'position': pos if fail else '',
                    'had_guess': int(any(len(n) == k + 1 and n[:k] == tuple(truth[:k]) for n in nodes)) if fail else '', 'category': r['category'],
                    'kind': kind(text[pos - 1], text[pos]) if fail else ''})
        o += k + 1
    return out


def main():
    path = next((Path.home()/'.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots').glob('*'))
    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    summary, allrows = {'rows': ROWS}, []
    for prec in SRC:
        data = load(prec)
        rows, kinds, per = [], collections.Counter(), {}
        for q, r in data.items():
            text = [tok.decode([t]) for t in r['tokens']]
            got = rounds(q, r, text)
            rows += got
            per[q] = (len(r['tokens']), collections.Counter(x['outcome'] for x in got), len(got))
            for i in range(1, len(text)):
                kinds[kind(text[i - 1], text[i])] += 1
        n, toks = len(rows), sum(p[0] for p in per.values())
        cnt = collections.Counter(x['outcome'] for x in rows)
        fails = [x for x in rows if x['position'] != '']
        reach, stop = collections.Counter(), collections.Counter()
        for x in rows:
            for s in range(x['accepted'] + (x['position'] != '')):
                reach[s + 1] += 1
            if x['position'] != '':
                stop[x['accepted'] + 1] += 1
        fk = collections.Counter(x['kind'] for x in fails)
        summary[prec] = {'prompts': len(data), 'words': toks, 'rounds': n, 'tokens_per_round': round(toks/n, 4), 'failures': len(fails),
            'outcome_pct_of_rounds': {c: round(100*cnt[c]/n, 2) for c in CATS}, 'failures_per_100_words': {c: round(100*cnt[c]/toks, 2) for c in CATS[2:]},
            'all_failures_per_100_words': round(100*len(fails)/toks, 2),
            'listed_top10_pct_of_failures': round(100*sum(cnt[c] for c in CATS[2:5])/len(fails), 2),
            'no_guess_there_pct_of_failures': round(100*sum(not x['had_guess'] for x in fails)/len(fails), 2),
            'accepted_histogram_pct': {str(k): round(100*sum(x['accepted'] == k for x in rows)/n, 2) for k in range(H + 1)},
            'fail_rate_by_slot_pct': {str(s): round(100*stop[s]/reach[s], 2) for s in range(1, H + 1) if reach[s]}, 'reached_slot': {str(s): reach[s] for s in range(1, H + 1)},
            'fail_rate_by_kind_pct': {k: round(100*fk[k]/kinds[k], 2) for k in kinds}, 'share_of_failures_by_kind_pct': {k: round(100*fk[k]/len(fails), 2) for k in kinds}, 'share_of_words_by_kind_pct': {k: round(100*kinds[k]/sum(kinds.values()), 2) for k in kinds}}
        by = {}
        for c in sorted({r['category'] for r in data.values()}):
            qs = [q for q in data if data[q]['category'] == c]
            by[c] = round(sum(per[q][0] for q in qs)/sum(per[q][2] for q in qs), 3)
        summary[prec]['tokens_per_round_by_topic'] = by
        summary[prec]['_per'] = per
        allrows += [{'precision': prec, **x} for x in rows]
    # 4-bit minus unquantized, resampling prompts (the two targets wrote different answers to the same prompt)
    qs, rng = sorted(summary['nf4']['_per']), random.Random(20261209)
    stat = lambda S, prec, f: 100*sum(f(summary[prec]['_per'][q][1]) for q in S)/sum(summary[prec]['_per'][q][0] for q in S)
    diff = {}
    for c in CATS[2:] + ['all']:
        f = (lambda m: sum(m[x] for x in CATS[2:])) if c == 'all' else (lambda m, c=c: m[c])
        bs = sorted(stat(S, 'nf4', f) - stat(S, 'bf16', f) for S in ([rng.choice(qs) for _ in qs] for _ in range(4000)))
        diff[c] = {'diff': round(stat(qs, 'nf4', f) - stat(qs, 'bf16', f), 2), 'lo95': round(bs[100], 2), 'hi95': round(bs[3899], 2)}
    for p in SRC:
        del summary[p]['_per']
    summary['four_bit_minus_original_failures_per_100_words'] = diff
    with (HERE/'rounds.csv').open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(allrows[0]))
        w.writeheader()
        w.writerows(allrows)
    (HERE/'classify.json').write_text(json.dumps(summary, indent=1) + '\n')
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
