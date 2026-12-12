"""What do the target's 16-level linear inputs cost, and what would 6-bit inputs buy?  (card H18)

Runs on a GPU inside Modal (modal_bits.py).  Raw forward passes only.

The reference target ("NF4/INT6") quantizes the INPUT of every linear layer through the 16-level NormalFloat
table (`nf4_6`); only the attention operands and the output head's input are 6-bit (`int6`).  The drafter's
linear layers read 6-bit inputs.  Here the same quantized weights are run under three input rules:

  T0   today's target: linear inputs 16 levels, attention and head inputs 6-bit
  T1   linear inputs 6-bit as well (the compiler's `mxlut4_int6_e5m3_a_int6`)
  T2   no activation quantization at all (NF4 weights only): a diagnostic, on ids ending 0 or 5

and two drafters:

  D0   today's drafter (NF4 weights, 6-bit inputs and attention)
  D1   the same drafter with its own layers unquantized (a diagnostic for the drafter's share)

Both drafters read the shared output head as today (NF4 weights, 6-bit input).

For each prompt and target arm:
  reference     the arm's own greedy answer, one row per call (the call shape of every saved answer)
  bf16          divergence of each decision from the unquantized target, teacher-forced on the arm's answer
  probe         every 8th step evaluated again as 32 identical rows: batch shape only (CLAIMS.md B2)
  lists         the drafter's top-32 lists at every answer offset, replayed with DDTree at 24, 32 and 64 rows
  packed        today's live decoder (all 24 rows in one pass) against the arm's sequential answer
"""
import sys
import time
from types import SimpleNamespace

import torch
from transformers import AutoModel, AutoModelForCausalLM

from decoders.medusa_speculative_decoder import _copy_selected_tree_cache
from depth import LLAMA, best_tree, ids_tensor, records, setup, topk_with_argmax_first
from exact_tree import CAP, HeadTap, divergence, draft_tree, fine_logits, first_difference, layers_of, taps, view_of, walk
from gpu_pilot import accepted
from live import tree_inputs
from tools.eagle3_quantization import AttentionTorch

VALID = [q for q in range(81, 161) if q % 10 == 5]
TEST = [q for q in range(81, 161) if q % 10 in (0, 2, 6, 7, 9)]
ARMS = {'T0': ('nf4_6', 'int6', 'int6'), 'T1': ('int6', 'int6', 'int6'), 'T2': (None, None, None)}
ROWS = (0, 24, 32, 64)                                        # 0 = the best chain
PROBE_STRIDE = 8
PROBE_BATCH = 32
HORIZON = 12
FOLDER = '/results/target_input_bits_20261201'


class Kinds:
    """What the hooks quantize right now: the target's linear inputs, both operands of the attention matmuls, the head input."""
    linear, attention, head = ARMS['T0']


def use(arm):
    Kinds.linear, Kinds.attention, Kinds.head = ARMS[arm]


class drafting:
    """Inside: the drafter's own rules, whatever target arm is active.  D0 quantizes its attention operands, D1 does not."""

    def __init__(self, which):
        self.which = which

    def __enter__(self):
        self.saved = (Kinds.linear, Kinds.attention, Kinds.head)
        Kinds.attention = 'int6' if self.which == 'D0' else None
        Kinds.head = 'int6'

    def __exit__(self, *_):
        Kinds.linear, Kinds.attention, Kinds.head = self.saved


class SwitchAttention(AttentionTorch):
    def matmul(self, a, b):
        kind = Kinds.attention
        if kind is None:
            return torch.matmul(a, b)
        return torch.matmul(self.quantizer(a, kind, axis=-1), self.quantizer(b, kind, axis=-2))


class Pre:
    def __init__(self, quant, head):
        self.quant, self.head = quant, head

    def __call__(self, _module, args):
        kind = Kinds.head if self.head else Kinds.linear
        return None if kind is None else (self.quant(args[0], kind),) + args[1:]


@torch.no_grad()
def make_switchable(target, draft, quant, prompt):
    """Replace the fixed-kind hooks installed by tools/eagle3_quantization.install with ones that read `Kinds`.

    Returns a self-check: under T0 the switchable target must give bit-identical logits to the installed one."""
    before = target(ids_tensor(prompt), use_cache=False, logits_to_keep=1).logits[0, -1].clone()
    linears = 0
    for name, child in target.named_modules():
        if isinstance(child, torch.nn.Linear):
            assert len(child._forward_pre_hooks) == 1, name
            child._forward_pre_hooks.clear()
            getattr(child, '_forward_pre_hooks_with_kwargs', {}).clear()
            child.register_forward_pre_hook(Pre(quant, name.endswith('lm_head')))
            linears += 1
    switched = set()
    for model in (target, draft):
        for m in model.modules():
            if not type(m).__name__.endswith('Attention'):
                continue
            spaces = [sys.modules[type(m).__module__].eager_attention_forward.__globals__]
            bound = getattr(m.forward, '__func__', None)
            if bound is not None:
                spaces.append(bound.__globals__)
                helper = bound.__globals__.get('eager_attention_forward')
                if helper is not None:
                    spaces.append(helper.__globals__)
            for space in spaces:
                handle = space.get('torch')
                if isinstance(handle, AttentionTorch) and id(handle) not in switched:
                    assert handle.kind == 'int6'
                    handle.__class__ = SwitchAttention
                    switched.add(id(handle))
    use('T0')
    after = target(ids_tensor(prompt), use_cache=False, logits_to_keep=1).logits[0, -1]
    same = bool(torch.equal(before, after))
    use('T1')
    other = target(ids_tensor(prompt), use_cache=False, logits_to_keep=1).logits[0, -1]
    use('T0')
    return {'linears_switched': linears, 'attention_handles_switched': len(switched), 'T0_reproduces_installed_target': same,
            'T1_changes_logits': not bool(torch.equal(before, other)), 'largest_logit_change_T1': float((before.float() - other.float()).abs().max())}


@torch.no_grad()
def reference(target, draft, tap, head, prompt):
    """Greedy, one row per call.  Returns the answer, the drafter's feature taps, the cache and float32 logits per step."""
    tokens, margins, runner, parts, fine = [], [], [], [], []
    cache, incoming = None, ids_tensor(prompt)
    while True:
        tap.rows = []
        out = target(incoming, past_key_values=cache, use_cache=True, output_hidden_states=True, logits_to_keep=1)
        parts.append(taps(out, draft))
        cache = out.past_key_values
        logits = fine_logits(tap, head)
        pair = logits.topk(2)
        token = int(out.logits[0, -1].argmax())                 # the model's own logits choose, as in every saved answer
        tokens.append(token)
        fine.append(logits)
        margins.append(round(float(pair.values[0] - pair.values[1]), 4))
        runner.append([int(pair.indices[0]), int(pair.indices[1])])
        if token in LLAMA.stop_ids or len(tokens) == CAP:
            break
        incoming = ids_tensor([token])
    return {'tokens': tokens, 'margins': margins, 'top_two': runner}, torch.cat(parts, 1), cache, torch.stack(fine)


@torch.no_grad()
def block_logits(draft, target, features, root):
    ids = torch.tensor([[root] + [draft.mask_token_id]*HORIZON], device='cuda')
    positions = torch.arange(features.shape[1] + HORIZON + 1, device='cuda')[None]
    hidden = draft(target_hidden=features, noise_embedding=target.get_input_embeddings()(ids), position_ids=positions, use_cache=False)
    return target.lm_head(hidden[:, 1:])[0]


def replay_rounds(tokens, lists, rows):
    offset, rounds = 0, 0
    while offset < len(tokens):
        ids, lp = lists[offset]
        tree = best_tree(ids, lp, rows - 1) if rows else {tuple(slot[0] for slot in ids[:d + 1]): 0 for d in range(len(ids))}
        offset += accepted(tree, tokens[offset + 1:])
        rounds += 1
    return rounds


@torch.no_grad()
def packed(target, draft, rec):
    """Today's live decoder (research/sphinx_quality_20261130/live.py): all 24 rows of the tree in one pass."""
    out = target(ids_tensor(rec['prompt_ids']), use_cache=True, output_hidden_states=True, logits_to_keep=1)
    history, cache = taps(out, draft), out.past_key_values
    root = int(out.logits[0, -1].argmax())
    emitted, trace = [], []
    while len(emitted) < CAP:
        p = history.shape[1]
        with drafting('D0'):
            tree = draft_tree(draft, target, history, root)
        ids, attention, pos, ix = tree_inputs(root, tree, p)
        out = target(ids, attention_mask=attention.to(target.dtype), position_ids=pos, past_key_values=cache,
                     cache_position=torch.arange(p, p + ids.shape[1], device='cuda'), use_cache=True, output_hidden_states=True)
        choice = out.logits[0].argmax(-1).tolist()
        kept, path = walk(lambda node: choice[ix[node]], ix, root, len(emitted))
        indices = [ix[path[:d]] for d in range(len(path) + 1)]
        trace.append([len(emitted), len(kept)])
        emitted.extend(kept)
        root = choice[indices[-1]]
        if emitted[-1] in LLAMA.stop_ids or len(emitted) == CAP:
            break
        idx = torch.tensor(indices, device='cuda')
        if not _copy_selected_tree_cache(SimpleNamespace(layers=list(cache.layers)), p, idx):
            raise RuntimeError('cache compaction failed')
        history = torch.cat([history, taps(out, draft).index_select(1, idx)], 1)
    return {'tokens': emitted, 'trace': trace}


@torch.no_grad()
def one_arm(target, full, drafts, tap, head, rec, arm, lists_out):
    started = time.monotonic()
    prompt = rec['prompt_ids']
    p = len(prompt)
    use(arm)
    seq, features, cache, fine = reference(target, drafts['D0'], tap, head, prompt)
    tokens = seq['tokens']
    n = len(tokens)
    archive = rec['tokens']
    where = first_difference(tokens, archive)
    result = {'answer_tokens': n, 'tokens': tokens, 'margins': seq['margins'], 'top_two': seq['top_two'],
              'same_as_archive': where is None, 'first_difference_from_archive': where}

    # The unquantized target on the arm's own answer: how far is each decision from the original model?
    logits = full(ids_tensor(prompt + tokens[:-1]), use_cache=False, logits_to_keep=n).logits[0].float()
    a, b = logits.log_softmax(-1), fine.log_softmax(-1)
    result['bf16'] = {'kl': [round(float(x), 5) for x in (a.exp()*(a - b)).sum(-1)],
                      'same_choice': ''.join('1' if x else '0' for x in (logits.argmax(-1) == fine.argmax(-1)).tolist())}
    del logits, a, b

    # The same step again, alone and as 32 identical rows: nothing changes but the batch shape.
    probe = {'steps': [], 'batched': [], 'alone': []}
    for j in range(1, n, PROBE_STRIDE):
        for batch, key in ((PROBE_BATCH, 'batched'), (1, 'alone')):
            if key == 'alone' and (j - 1) % (4*PROBE_STRIDE):
                continue
            tap.rows = []
            target(ids_tensor([tokens[j - 1]]).expand(batch, -1), past_key_values=view_of(cache, layers_of(cache, upto=p + j - 1, batch=batch), p + j - 1),
                   use_cache=True, logits_to_keep=1)
            again = fine_logits(tap, head)
            probe[key].append([j, int(again.argmax()) == int(fine[j].argmax()), round(float((again - fine[j]).abs().max()), 5), round(divergence(fine[j], again), 6)])
        probe['steps'].append(j)
    result['probe'] = probe
    del cache

    # Drafter lists at every answer offset, from this arm's features, and their DDTree replay.
    result['rounds'], result['top1_by_slot'], result['in_top10_by_slot'] = {}, {}, {}
    slots = [0]*HORIZON
    for which, draft in drafts.items():
        lists, top1, top10 = [], [0]*HORIZON, [0]*HORIZON
        ids_all, lp_all = [], []
        for offset in range(n):
            with drafting(which):
                ids, lp, _ = topk_with_argmax_first(block_logits(draft, target, features[:, :p + offset], tokens[offset]), 32)
            lists.append((ids.tolist(), lp.tolist()))
            ids_all.append(ids.to(torch.int32).cpu())
            lp_all.append(lp.to(torch.float16).cpu())
            for d, truth in enumerate(tokens[offset + 1:offset + 1 + HORIZON]):
                top1[d] += int(ids[d, 0]) == truth
                top10[d] += truth in ids[d, :10].tolist()
                if which == 'D0':
                    slots[d] += 1
        result['rounds'][which] = {str(rows): replay_rounds(tokens, lists, rows) for rows in ROWS}
        result['top1_by_slot'][which], result['in_top10_by_slot'][which] = top1, top10
        lists_out[f'{arm}/{which}'] = {'ids': torch.stack(ids_all), 'lp': torch.stack(lp_all)}
    result['decisions_by_slot'] = slots
    lists_out[f'{arm}/tokens'] = torch.tensor(tokens)

    # Today's live decoder under this arm, against this arm's sequential answer.
    use(arm)
    live = packed(target, drafts['D0'], rec)
    where = first_difference(live['tokens'], tokens)
    inside = where is not None and where < n
    result['packed'] = {'same_as_sequential': where is None, 'first_difference': where, 'rounds': len(live['trace']), 'tokens': len(live['tokens']),
                        'sequential_margin_there': seq['margins'][where] if inside else None}
    result['seconds'] = round(time.monotonic() - started, 1)
    use('T0')
    return result


def run(save, have, questions):
    todo = [q for q in questions if not have(f'q{q}')]
    if not todo:
        return
    target, draft, _tokenizer, quant, _original = setup()
    todo_records = records(todo)
    check = make_switchable(target, draft, quant, todo_records[0]['prompt_ids'])
    print('switch check', check, flush=True)
    assert check['T0_reproduces_installed_target'] and check['T1_changes_logits']
    tap = HeadTap(target.lm_head)
    head = target.lm_head.weight.float()
    plain_draft = AutoModel.from_pretrained(LLAMA.dflash, revision=LLAMA.dflash_revision, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                            device_map='cuda', attn_implementation='eager').eval().requires_grad_(False)
    hooks = sum(len(m._forward_pre_hooks) for m in plain_draft.modules())
    assert hooks == 0, 'the second drafter must carry no quantizer hooks'
    drafts = {'D0': draft, 'D1': plain_draft}
    # Loading the second drafter must not have undone the first one's attention quantization (both share one module).
    rec0 = todo_records[0]
    feats, root = rec0['features'][:, :len(rec0['prompt_ids'])].cuda(), rec0['tokens'][0]
    with drafting('D0'):
        quantized = block_logits(draft, target, feats, root)
    with drafting('D1'):
        loose = block_logits(draft, target, feats, root)
        plain = block_logits(plain_draft, target, feats, root)
    check['drafter_attention_quantization_is_live'] = not bool(torch.equal(quantized, loose))
    check['unquantized_drafter_differs'] = not bool(torch.equal(quantized, plain))
    check['drafter_top1_same_as_unquantized'] = int((quantized.argmax(-1) == plain.argmax(-1)).sum())
    print('drafter check', check, flush=True)
    assert check['drafter_attention_quantization_is_live'] and check['unquantized_drafter_differs']
    del feats, quantized, loose, plain
    full = AutoModelForCausalLM.from_pretrained(LLAMA.target, revision=LLAMA.target_revision, torch_dtype=torch.bfloat16, device_map='cuda',
                                                attn_implementation='sdpa').eval().requires_grad_(False)
    import os
    os.makedirs(FOLDER + '/lists', exist_ok=True)
    for rec in todo_records:
        q = rec['question_id']
        arms = ['T0', 'T1'] + (['T2'] if q % 10 in (0, 5) else [])
        lists_out = {}
        out = {'question_id': q, 'prompt_tokens': len(rec['prompt_ids']), 'archive_tokens': len(rec['tokens']), 'switch_check': check, 'arms': {}}
        for arm in arms:
            out['arms'][arm] = one_arm(target, full, drafts, tap, head, rec, arm, lists_out)
        torch.save(lists_out, f'{FOLDER}/lists/q{q}.pt')
        save(f'q{q}', out)
        show = {arm: (r['answer_tokens'], r['rounds']['D0']['24'], r['rounds']['D1']['24'],
                      sum(1 - x[1] for x in r['probe']['batched']), len(r['probe']['batched']),
                      round(sum(r['bf16']['kl'])/len(r['bf16']['kl']), 4), r['packed']['same_as_sequential'], r['seconds']) for arm, r in out['arms'].items()}
        print('prompt', q, 'arm: (tokens, rounds D0@24, rounds D1@24, batched flips, probes, mean KL to BF16, packed == sequential, seconds)', show, flush=True)
