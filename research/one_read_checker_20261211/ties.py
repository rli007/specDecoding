#!/usr/bin/env python3
"""Card H35: why the smoke test's recomputed drafter lists came back in another order.  A count on saved files; seconds.

    OMP_NUM_THREADS=1 python3 research/one_read_checker_20261211/ties.py        writes ties.json

In the smoke test the drafter's first choice was the saved one in every slot and every saved token was among the 128
recomputed ones, but the 16 best came back in the saved order in few slots.  The scores are bfloat16, which has few
distinct values, so many tokens of a slot tie, and torch.topk does not fix the order of ties.  This counts the slots of
the two smoke-test prompts whose saved list has such a tie among its 17 best.  It supports the explanation; it does not
prove the numbers are equal.  The run compares the log chances themselves (steps.score, `rounds`).
"""
import json
from pathlib import Path
import torch
HERE = Path(__file__).resolve().parent
r = torch.load(HERE.parent/'tree_picker_20261209/inputs/rounds.pt', weights_only=True)
out = {'what': 'the saved drafter lists of the two smoke-test prompts (research/tree_picker_20261209/inputs/rounds.pt): slots where two of the 17 best tokens have exactly the same saved log chance. '
               'Equal log chances in one slot mean equal bf16 scores, whose order torch.topk does not fix. A count on saved files; nothing was run.', 'prompts': {}}
slots = tied = 0
for q in (81, 82):
    lp = r[q]['lp'][:len(r[q]['tokens']) - 1].float()            # [positions, 12, 32], best first
    same = (lp[..., :16] == lp[..., 1:17]).any(-1)               # a tie inside the top 16 or across its edge
    out['prompts'][str(q)] = {'slots': int(same.numel()), 'slots_with_a_tie_in_the_top_17': int(same.sum())}
    slots, tied = slots + same.numel(), tied + int(same.sum())
smoke = json.loads((HERE/'smoke.json').read_text())['score']['drafter_lists_against_the_saved_ones']
out.update(slots=slots, slots_with_a_tie_in_the_top_17=tied, slots_with_a_tie_pct=round(100*tied/slots, 1), slots_without_one=slots - tied,
           smoke_test_slots_with_the_same_top_16_in_the_same_order=smoke['same_top_16'], smoke_test_same_order_pct=round(100*smoke['same_top_16']/smoke['slots'], 1))
(HERE/'ties.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
