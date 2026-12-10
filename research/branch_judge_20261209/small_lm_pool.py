#!/usr/bin/env python3
"""Card H34: the 63-guess trees a small language model will score (small_lm_modal.py).  Saved data, one thread, minutes.

For every position of the 80 saved answers, the three-evidence judge (out of fold, seed 0, as in context.py) grows its best
63 guesses.  Saved for upload: the question's token ids (chat template, user turn only), the answer, the drafter's 16 words
per slot, and each tree as (parent, word, depth).

    OMP_NUM_THREADS=1 python research/branch_judge_20261209/small_lm_pool.py      # writes run_logs/branch_judge_20261209/pool.pt
"""
import time
import numpy as np, torch
import judge as J, context as C
r, recs, S, M = J.r, J.recs, J.S, J.M
J.features = C.features
t0 = time.time()
X, Y, Q = J.examples()
F = np.array([r.fold(q) for q in Q])
nets = {f: J.train(X[F != f], Y[F != f], J.DRAFT + J.PAIR + C.CTX, 0) for f in range(5)}
out = {}
for rec in recs:
    T, parents, words, depths, cands = rec['tokens'], [], [], [], []
    for o in range(len(T) - 1):
        nodes = sorted(J.tree(nets[r.fold(rec['question_id'])], rec, o, 63), key=len)
        where = {(): -1}
        for i, p in enumerate(nodes):
            where[p] = i
        assert len(nodes) == 63 and all(p[:-1] in where and where[p[:-1]] < i for i, p in enumerate(nodes))
        parents.append([where[p[:-1]] for p in nodes])
        words.append([p[-1] for p in nodes])
        depths.append([len(p) for p in nodes])
        cands.append(J.slot(rec, o)[0])
    prompt = C.tok.apply_chat_template([{'role': 'user', 'content': C.ask[rec['question_id']]}], add_generation_prompt=True, tokenize=True, return_dict=False)
    out[rec['question_id']] = {'prompt': list(map(int, prompt)), 'tokens': list(map(int, T)), 'parent': torch.tensor(parents, dtype=torch.int8), 'word': torch.tensor(words, dtype=torch.int32),
                               'depth': torch.tensor(depths, dtype=torch.int8), 'cand': torch.tensor(np.stack(cands), dtype=torch.int32)}
torch.save(out, r.ROOT/'run_logs/branch_judge_20261209/pool.pt')
print(len(out), 'prompts', sum(len(x['tokens']) - 1 for x in out.values()), 'trees', round(time.time() - t0), 's')
print(C.tok.decode(out[81]['prompt'])[:400])
