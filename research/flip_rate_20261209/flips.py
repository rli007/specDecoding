"""How often does the 4-bit target pick a different word along the unquantized target's own answer?  (card H32)

Runs inside Modal (modal_flips.py).  Raw forward passes only.  The 4-bit target is the one of
research/target_input_bits_20261201: T1 = NF4 weights with 6-bit inputs, T0 = today's 16-level inputs.

For each prompt, the saved unquantized greedy answer is fed one word at a time (one row per call, the call shape of every
saved answer).  Saved per word: the 4-bit choice and its margin; the unquantized target's choice, margin, and how far
below its top word it rates the 4-bit choice.  For T1 also DFlash's top-32 lists at every word, from the 4-bit features.
"""
import time

import torch
from transformers import AutoModelForCausalLM

from depth import LLAMA, ids_tensor, records, setup, topk_with_argmax_first
from exact_tree import HeadTap, fine_logits, taps
from input_bits import block_logits, drafting, make_switchable, use


@torch.no_grad()
def along(target, draft, tap, head, prompt, truth, arm):
    use(arm)
    choice, margin, runner, parts = [], [], [], []
    cache, incoming = None, ids_tensor(prompt)
    for j in range(len(truth)):
        tap.rows = []
        out = target(incoming, past_key_values=cache, use_cache=True, output_hidden_states=True, logits_to_keep=1)
        parts.append(taps(out, draft))
        cache = out.past_key_values
        pair = fine_logits(tap, head).topk(2)
        choice.append(int(out.logits[0, -1].argmax()))
        margin.append(round(float(pair.values[0] - pair.values[1]), 4))
        runner.append(int(pair.indices[1]))
        incoming = ids_tensor([truth[j]])
    return {'choice': choice, 'margin': margin, 'runner_up': runner}, torch.cat(parts, 1)


@torch.no_grad()
def lists(target, draft, features, prompt, truth):
    ids_all, lp_all = [], []
    for offset in range(len(truth)):
        with drafting('D0'):
            ids, lp, _ = topk_with_argmax_first(block_logits(draft, target, features[:, :len(prompt) + offset], truth[offset]), 32)
        ids_all.append(ids.to(torch.int32).cpu())
        lp_all.append(lp.to(torch.float16).cpu())
    return {'ids': torch.stack(ids_all), 'lp': torch.stack(lp_all)}


def run(save, have, jobs, answers, folder, deadline):
    """jobs = [(arm, question)], in order; stops starting new ones after `deadline` (time.monotonic)."""
    jobs = [(a, q) for a, q in jobs if not have(f'{a}_q{q}')]
    if not jobs:
        return
    target, draft, _tok, quant, _orig = setup()
    recs = {r['question_id']: r for r in records(sorted({q for _, q in jobs}))}
    check = make_switchable(target, draft, quant, recs[jobs[0][1]]['prompt_ids'])
    print('switch check', check, flush=True)
    assert check['T0_reproduces_installed_target'] and check['T1_changes_logits']
    tap, head = HeadTap(target.lm_head), target.lm_head.weight.float()
    full = AutoModelForCausalLM.from_pretrained(LLAMA.target, revision=LLAMA.target_revision, torch_dtype=torch.bfloat16, device_map='cuda',
                                                attn_implementation='sdpa').eval().requires_grad_(False)
    (folder/'lists').mkdir(parents=True, exist_ok=True)
    for arm, q in jobs:
        if time.monotonic() > deadline:
            print('deadline: stopping before', arm, q, flush=True)
            return
        t0 = time.monotonic()
        prompt, truth = recs[q]['prompt_ids'], answers[str(q)]
        seq, features = along(target, draft, tap, head, prompt, truth, arm)
        with torch.no_grad():
            lg = full(ids_tensor(prompt + truth[:-1]), use_cache=False, logits_to_keep=len(truth)).logits[0].float()
        top = lg.topk(2)
        out = {'question_id': q, 'arm': arm, 'tokens': truth, **seq, 'full_choice': top.indices[:, 0].tolist(),
               'full_margin': [round(float(x), 4) for x in top.values[:, 0] - top.values[:, 1]],
               'full_gap_to_4bit_choice': [round(float(lg[j].max() - lg[j, c]), 4) for j, c in enumerate(seq['choice'])], 'switch_check': check}
        del lg
        if arm == 'T1':
            torch.save(lists(target, draft, features, prompt, truth), folder/'lists'/f'q{q}.pt')
        use('T0')
        out['seconds'] = round(time.monotonic() - t0, 1)
        save(f'{arm}_q{q}', out)
        n = len(truth)
        print(arm, q, 'words', n, 'flips', sum(a != b for a, b in zip(seq['choice'], truth)), 'full model matches its saved answer', sum(a == b for a, b in zip(out['full_choice'], truth)), 'of', n, out['seconds'], 's', flush=True)
