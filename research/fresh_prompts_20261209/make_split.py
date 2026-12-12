#!/usr/bin/env python3
"""Card H02: write split.json, the fresh prompt set, BEFORE anything is generated.  Seconds; no model, no download.

    python research/fresh_prompts_20261209/make_split.py

160 prompts in two halves of 80.  `open` may be downloaded and tuned on; `locked` stays on the Modal volume and is
scored once per card, by a Modal job.  Four sources, each split evenly between the halves:

  vicuna_bench   75   hand-written questions in the style of MT-Bench (FastChat, ids 1 to 80), minus five that repeat or
                      nearly repeat an MT-Bench question
  humaneval      28   Python functions to complete; the dataset has tests, so answers can be checked later
  svamp          28   arithmetic word problems with one right number
  cnn_dailymail  29   news articles of 150 to 450 words to summarise; chosen on Modal by the rule written here

The three public sets are not downloaded here.  Rows are drawn by a seeded shuffle of the row numbers; their sizes and
revisions were read from the Hugging Face hub on 2026-12-09.  None of the four is a source of the word-pair table
(UltraChat, GSM8K train, CodeAlpaca) or of the 80 MT-Bench first turns used so far.
"""
import difflib, hashlib, json, random, re
from pathlib import Path
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED, FIRST_ID = 20261209, 201
DROP = {61: 'near MT-Bench 2nd turns: a program that reads text files and counts words',
        64: 'near MT-Bench: nth Fibonacci number program',
        67: 'the same question as an MT-Bench first turn (common elements of two arrays)',
        68: 'the same template as an MT-Bench question (find f(2) for a cubic)',
        77: 'the same question as an MT-Bench first turn (travel blog post about Hawaii)'}
PUBLIC = {
    'humaneval': {'dataset': 'openai/openai_humaneval', 'config': 'openai_humaneval', 'split': 'test', 'rows': 164, 'take': 28,
                  'revision': '7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544', 'category': 'coding',
                  'prompt': 'Complete the following Python function.\n\n{prompt}', 'check': 'the dataset\'s `test` and `entry_point`'},
    'svamp': {'dataset': 'ChilleD/SVAMP', 'config': 'default', 'split': 'test', 'rows': 300, 'take': 28,
              'revision': '5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef', 'category': 'math',
              'prompt': '{Body} {Question}', 'check': 'the dataset\'s `Answer`'},
    'cnn_dailymail': {'dataset': 'abisee/cnn_dailymail', 'config': '3.0.0', 'split': 'test', 'rows': 11490, 'take': 29,
                      'revision': '96df5e686bee6baa90b8bee7c28b81fa3fa6223d', 'category': 'summary',
                      'prompt': 'Summarize the following news article in three sentences.\n\n{article}',
                      'filter': 'article of 150 to 450 words; candidates are tried in the listed order until `take` pass',
                      'min_words': 150, 'max_words': 450, 'candidates': 400},
}
norm = lambda s: re.sub(r'\W+', ' ', s.lower()).strip()


def main():
    rng = random.Random(SEED)
    vic = [json.loads(l) for l in (HERE/'vicuna_bench_question.jsonl').read_text().splitlines() if l.strip()]
    mt = [json.loads(l) for l in (ROOT/'data/mt_bench/question.jsonl').read_text().splitlines() if l.strip()]
    used = [norm(t) for q in mt for t in q['turns']]
    near = {}
    for q in vic:
        r = max(difflib.SequenceMatcher(None, norm(q['turns'][0]), u).ratio() for u in used)
        if r > 0.6:
            near[q['question_id']] = round(r, 2)
    assert set(DROP) <= set(near), 'a dropped question is no longer a near match'
    prompts = []
    keep = [q for q in vic if q['question_id'] not in DROP]
    rng.shuffle(keep)
    for j, q in enumerate(keep):                                                        # locked gets the odd one
        prompts.append({'source': 'vicuna_bench', 'row': q['question_id'], 'category': q['category'], 'half': 'locked' if j % 2 == 0 else 'open'})
    sources = {'vicuna_bench': {'file': 'vicuna_bench_question.jsonl', 'from': 'FastChat, fastchat/llm_judge/data/vicuna_bench/question.jsonl (Apache-2.0)',
                                'sha256': hashlib.sha256((HERE/'vicuna_bench_question.jsonl').read_bytes()).hexdigest(), 'rows': len(vic), 'take': len(keep),
                                'dropped': {str(k): v for k, v in DROP.items()}, 'similarity_over_0.6_to_an_mt_bench_turn': {str(k): v for k, v in near.items()},
                                'kept_after_reading': 'ids 5 and 6 share only an opening phrase with an MT-Bench turn'}}
    for name, s in PUBLIC.items():
        order = list(range(s['rows']))
        rng.shuffle(order)
        first = 'open' if name == 'cnn_dailymail' else 'locked'                         # so that each half has 80
        if 'filter' in s:
            s = {**s, 'candidate_rows': order[:s['candidates']]}
            rows = [None]*s['take']                                                      # filled on Modal: the j-th candidate that passes
        else:
            rows = order[:s['take']]
        for j, row in enumerate(rows):
            prompts.append({'source': name, 'row': row, 'slot': j, 'category': s['category'], 'half': first if j % 2 == 0 else ('open' if first == 'locked' else 'locked')})
        sources[name] = s
    ids = list(range(FIRST_ID, FIRST_ID + len(prompts)))
    rng.shuffle(ids)
    for p, i in zip(prompts, ids):
        p['question_id'] = i
    prompts.sort(key=lambda p: p['question_id'])
    count = {h: {s: sum(p['half'] == h and p['source'] == s for p in prompts) for s in sources} for h in ('open', 'locked')}
    out = {'card': 'H02', 'made': '2026-12-09', 'seed': SEED, 'max_tokens': 160, 'prompt_format': 'user_only',
           'halves': {h: {'prompts': sum(c.values()), **c} for h, c in count.items()}, 'total': len(prompts),
           'not_from': 'MT-Bench question ids 81 to 160; UltraChat, GSM8K train and CodeAlpaca (the word-pair table)', 'sources': sources, 'prompts': prompts}
    (HERE/'split.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out['halves']), 'total', out['total'], 'near matches', near)


if __name__ == '__main__':
    main()
