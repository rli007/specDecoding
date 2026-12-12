"""Shared loading and replay helpers for the offline drafting studies (cards H10 and H14).  CPU, seconds."""
from __future__ import annotations

import importlib.util
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'lab'))
import price  # noqa: E402

spec = importlib.util.spec_from_file_location('dtr', ROOT/'tools/dflash_tree_replay.py')
dtr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dtr)

SOURCE = ROOT/'run_logs/dflash_topk_sphinx_20261113/topk.pt'      # NF4/INT6 target and drafter, 80 prompts, top-32 per slot
BASIS = price.REFERENCE
ROWS = 24
HORIZON = 12


def load():
    """[{question_id, tokens, ids[offset][slot][rank], lp[offset][slot][rank]}] for the 80 prompts."""
    import torch
    data = torch.load(SOURCE, weights_only=True, map_location='cpu')
    out = []
    for qid in sorted(data['records']):
        e = data['records'][qid]
        block = e[f'h{HORIZON}']
        out.append({'question_id': qid, 'tokens': e['tokens'], 'ids': block['ids'].tolist(), 'lp': block['logprobs'].float().tolist()})
    return out


def fold(qid):
    return (qid % 10)//2            # lab/PROTOCOL.md section 3: five folds for offline tree policies


def baseline_rounds(rec, rows=ROWS):
    """[(offset, accepted drafts)] of the ordinary decoder: DDTree with `rows` rows on the saved lists."""
    out, offset, tokens = [], 0, rec['tokens']
    while offset < len(tokens):
        tree = dtr.best_first_tree(rec['lp'][offset], rows - 1)
        a = dtr.accepted_drafts(rec['ids'][offset], tree, tokens[offset + 1:])
        out.append((offset, a))
        offset += 1 + a
    return out


def prices(rows=ROWS):
    verify, note = price.verify_ms(BASIS, rows)
    draft = price.dflash_draft_ms(BASIS, 13)[0]
    return verify, draft, note


def bootstrap(per_prompt, statistic, resamples=10000, seed=0):
    """95% interval of `statistic(list of per-prompt items)` over prompts resampled with replacement."""
    rng = random.Random(seed)
    n = len(per_prompt)
    values = sorted(statistic([per_prompt[rng.randrange(n)] for _ in range(n)]) for _ in range(resamples))
    return values[int(0.025*(resamples - 1))], values[int(0.975*(resamples - 1))]
