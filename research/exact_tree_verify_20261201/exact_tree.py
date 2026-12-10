"""Why does live tree verification differ from sequential decoding, and can it be made equal?  (card H01)

Runs on a GPU inside Modal (modal_exact.py).  Raw forward passes only; real DFlash drafts, real commits.

Two suspects.  (1) The quantizer scales attention values in blocks of 64 KEYS, so in a packed tree pass a row's
ancestors share a block with siblings and later rows it cannot see.  (2) The simulation computes in bfloat16,
whose results depend on the GPU kernel a batch shape selects; the quantizer then rounds those results onto a
16-level grid with scales snapped to 8 steps per octave, which can turn a last-bit difference into a large one.

Two parts.

  part 2, free-running on the five prompts of CLAIMS.md A14, bfloat16 intermediates as in every earlier run
    sequential        one token per pass: the reference
    packed            every tree row in one pass (research/sphinx_quality_20261130/live.py: today's decoder)
    row-local         each row computed on exactly the keys sequential decoding would give it (committed
                      prefix, its ancestors, itself, at their sequential positions); rows of one tree depth
                      are evaluated together.  This removes suspect 1 and keeps suspect 2.
    row-local, one    the same with every row in a call of its own: the call shape of sequential decoding,
    row per call      so both suspects are removed.
  part 1, teacher-forced on saved answers, FLOAT32 intermediates (same quantized weights, same quantizer)
    same step again   one decode step repeated alone and as 32 identical rows: batch shape only
    windows           12 tokens in one pass on the exact prefix
    whole sequence    the whole prompt and answer in one pass
  The bfloat16 version of part 1 is in research/weight_sparse_verify_20261201 (same prompts).
  part 2 again with float32 intermediates: sequential, packed and row-local (rows of a depth together).

On hardware the row-local rule is one pass in which each row quantizes the open tail of its key list on its
own; here it is simulated depth by depth, which gives the same numbers.
"""
import copy
from types import SimpleNamespace

import torch

from decoders.medusa_speculative_decoder import _copy_selected_tree_cache
from depth import LLAMA, TEST, best_tree, ids_tensor, protocol, records, setup, topk_with_argmax_first
from live import tree_inputs
from tools.shared_backbone_probe import DraftLinear

VALID = [q for q in range(81, 161) if q % 10 == 5]
CAP = 160                                                     # the length of the saved answers
WINDOW = 12
PROBE_BATCH = 32


class HeadTap:
    def __init__(self, head):
        self.rows = None
        head.register_forward_pre_hook(self.hook)

    def hook(self, _module, args):
        if self.rows is not None:
            self.rows.append(args[0].detach())

    def take(self):
        rows, self.rows = self.rows, None
        return rows


def view_of(template, layers, length):
    """A cache object whose layer i holds `layers[i]` = (keys, values), shaped [batch, heads, length, dim]."""
    view = copy.copy(template)
    view.layers = []
    for layer, (keys, values) in zip(template.layers, layers):
        new = copy.copy(layer)
        new.keys, new.values = keys, values
        view.layers.append(new)
    assert view.get_seq_length() == length
    return view


def layers_of(cache, row=None, upto=None, batch=1):
    out = []
    for l in cache.layers:
        keys, values = (l.keys, l.values) if row is None else (l.keys[row:row + 1], l.values[row:row + 1])
        if upto is not None:
            keys, values = keys[:, :, :upto].expand(batch, -1, -1, -1), values[:, :, :upto].expand(batch, -1, -1, -1)
        out.append((keys, values))
    return out


def taps(out, draft):
    return torch.cat([out.hidden_states[i + 1] for i in draft.target_layer_ids], -1)


@torch.no_grad()
def draft_tree(draft, target, history, root):
    """One frozen DFlash block pass and a 24-row DDTree.  The drafter stays in bfloat16 whatever the target uses."""
    adapters = [m for m in draft.modules() if isinstance(m, DraftLinear)]
    assert not adapters
    kind = next(draft.parameters()).dtype
    ids = torch.tensor([[root] + [draft.mask_token_id]*12], device='cuda')
    positions = torch.arange(history.shape[1] + 13, device='cuda')[None]
    hidden = draft(target_hidden=history.to(kind), noise_embedding=target.get_input_embeddings()(ids).to(kind),
                   position_ids=positions, use_cache=False)
    logits = target.lm_head(hidden[:, 1:].to(target.dtype))[0]
    top, lp, _ = topk_with_argmax_first(logits, 32)
    return best_tree(top.tolist(), lp.tolist(), 23)


def fine_logits(tap, head, row=0):
    return tap.take()[0][row, -1].float() @ head.T


def divergence(ref, other):
    a, b = ref.log_softmax(-1), other.log_softmax(-1)
    return float((a.exp()*(a - b)).sum(-1))


# ---------------------------------------------------------------- part 1: teacher forced

@torch.no_grad()
def teacher_forced(target, tap, head, rec):
    prompt, tokens = rec['prompt_ids'], rec['tokens']
    p, n = len(prompt), len(tokens)
    tap.rows = []
    out = target(ids_tensor(prompt), use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    seq = [fine_logits(tap, head)]
    own = [int(out.logits[0, -1].argmax())]
    for j in range(1, n):
        tap.rows = []
        out = target(ids_tensor([tokens[j - 1]]), past_key_values=cache, use_cache=True, logits_to_keep=1)
        seq.append(fine_logits(tap, head))
        own.append(int(out.logits[0, -1].argmax()))
    seq = torch.stack(seq)
    pair = seq.topk(2, -1).values
    result = {'question_id': rec['question_id'], 'answer_tokens': n, 'choices_equal_to_archive': sum(a == b for a, b in zip(own, tokens)),
              'sequential_margin': [round(float(m), 4) for m in pair[:, 0] - pair[:, 1]]}

    def compare(logits, j):
        return (int(logits.argmax()) == int(seq[j].argmax()), round(float((logits - seq[j]).abs().max()), 5), round(divergence(seq[j], logits), 6))

    again = {'steps': [], 'alone': [], 'batched': []}
    for j in range(1, n, 4):
        for batch, key in ((1, 'alone'), (PROBE_BATCH, 'batched')):
            tap.rows = []
            target(ids_tensor([tokens[j - 1]]).expand(batch, -1), past_key_values=view_of(cache, layers_of(cache, upto=p + j - 1, batch=batch), p + j - 1),
                   use_cache=True, logits_to_keep=1)
            again[key].append(compare(fine_logits(tap, head), j))
        again['steps'].append(j)
    result['same_step_again'] = again

    windows = []
    for s in range(0, n - 1, WINDOW):
        length = min(WINDOW, n - 1 - s)
        tap.rows = []
        target(ids_tensor(tokens[s:s + length]), past_key_values=view_of(cache, layers_of(cache, upto=p + s), p + s), use_cache=True)
        logits = tap.take()[0][0].float() @ head.T                    # [length, vocabulary]
        windows += [(s + 1 + i,) + compare(logits[i], s + 1 + i) for i in range(length)]
    result['windows'] = windows
    tap.rows = []
    target(ids_tensor(prompt + tokens[:-1]), use_cache=False, logits_to_keep=n)
    logits = tap.take()[0][0].float() @ head.T
    result['whole_sequence'] = [compare(logits[j], j) for j in range(n)]
    return result


# ---------------------------------------------------------------- part 2: free running

@torch.no_grad()
def sequential(target, tap, head, rec):
    """Greedy, one token per pass.  The choice uses the model's own logits, as every saved answer did."""
    tokens, margins, runner, cache = [], [], [], None
    while True:
        tap.rows = []
        if cache is None:
            out = target(ids_tensor(rec['prompt_ids']), use_cache=True, logits_to_keep=1)
            cache = out.past_key_values
        else:
            out = target(ids_tensor([tokens[-1]]), past_key_values=cache, use_cache=True, logits_to_keep=1)
        pair = fine_logits(tap, head).topk(2)
        token = int(out.logits[0, -1].argmax())
        tokens.append(token)
        margins.append(round(float(pair.values[0] - pair.values[1]), 4))
        runner.append([int(pair.indices[0]), int(pair.indices[1])])
        if token in LLAMA.stop_ids or len(tokens) == CAP:
            return {'tokens': tokens, 'margins': margins, 'top_two': runner}


def walk(predict, tree_index, root, emitted):
    """Follow the verifier's choices down the tree.  Returns (kept tokens, accepted path)."""
    kept, path = [root], ()
    while kept[-1] not in LLAMA.stop_ids and emitted + len(kept) < CAP:
        nxt = predict(path)
        if path + (nxt,) not in tree_index:
            break
        path += (nxt,)
        kept.append(nxt)
    return kept, path


@torch.no_grad()
def packed(target, draft, rec):
    """Today's live decoder: all 24 rows in one pass, the keys of siblings side by side."""
    out = target(ids_tensor(rec['prompt_ids']), use_cache=True, output_hidden_states=True, logits_to_keep=1)
    history, cache = taps(out, draft), out.past_key_values
    root = int(out.logits[0, -1].argmax())
    emitted, trace = [], []
    while len(emitted) < CAP:
        p = history.shape[1]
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
def row_local(target, draft, rec, one_at_a_time=False):
    """Tree verification in which each row is computed on its own path's keys (see the module docstring).

    one_at_a_time=True evaluates every row in a batch of one: the same call shape as sequential decoding."""
    out = target(ids_tensor(rec['prompt_ids']), use_cache=True, output_hidden_states=True, logits_to_keep=1)
    history, template = taps(out, draft), out.past_key_values
    prefix = layers_of(template)                                  # the committed keys and values, batch of one
    root = int(out.logits[0, -1].argmax())
    emitted, trace, widest = [], [], 0
    while len(emitted) < CAP:
        p = history.shape[1]
        tree = draft_tree(draft, target, history, root)
        paths = [()] + sorted(tree, key=lambda path: (len(path), path))
        index = set(paths)
        state = {}                                                # path -> (its keys and values per layer, its feature taps, its choice)
        depth = 0
        while True:
            level = [path for path in paths if len(path) == depth]
            if not level:
                break
            widest = max(widest, len(level))
            groups = [[path] for path in level] if one_at_a_time else [level]
            for group in groups:
                parents = [prefix if depth == 0 else state[path[:-1]][0] for path in group]
                layers = [(torch.cat([par[i][0] for par in parents]), torch.cat([par[i][1] for par in parents])) for i in range(len(prefix))]
                tokens = [root if depth == 0 else path[-1] for path in group]
                out = target(torch.tensor(tokens, device='cuda')[:, None], past_key_values=view_of(template, layers, p + depth),
                             use_cache=True, output_hidden_states=True)
                choice = out.logits[:, -1].argmax(-1).tolist()
                features = taps(out, draft)
                for row, path in enumerate(group):
                    state[path] = (layers_of(out.past_key_values, row), features[row:row + 1], choice[row])
            depth += 1
        kept, path = walk(lambda node: state[node][2], index, root, len(emitted))
        trace.append([len(emitted), len(kept)])
        emitted.extend(kept)
        root = state[path][2]
        if emitted[-1] in LLAMA.stop_ids or len(emitted) == CAP:
            break
        prefix = [(k.clone(), v.clone()) for k, v in state[path][0]]      # exactly the keys sequential decoding would hold
        history = torch.cat([history] + [state[path[:d]][1] for d in range(len(path) + 1)], 1)
        del state
    return {'tokens': emitted, 'trace': trace, 'most_rows_evaluated_together': 1 if one_at_a_time else widest}


def first_difference(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def free_running(target, draft, tokenizer, tap, head, rec, one_at_a_time=True):
    seq = sequential(target, tap, head, rec)
    result = {'question_id': rec['question_id'], 'cap': CAP, 'sequential': seq}
    decoders = [('packed', packed), ('row_local', row_local)]
    if one_at_a_time:
        decoders.append(('row_local_one_at_a_time', lambda t, d, r: row_local(t, d, r, True)))
    for name, decoder in decoders:
        got = decoder(target, draft, rec)
        where = first_difference(got['tokens'], seq['tokens'])
        inside = where is not None and where < len(seq['margins'])
        got.update(same_as_sequential=where is None, first_difference=where, rounds=len(got['trace']),
                   sequential_margin_there=seq['margins'][where] if inside else None,
                   sequential_top_two_there=seq['top_two'][where] if inside else None,
                   token_there=got['tokens'][where] if where is not None and where < len(got['tokens']) else None,
                   text=tokenizer.decode(got['tokens'], skip_special_tokens=True))
        result[name] = got
    seq['text'] = tokenizer.decode(seq['tokens'], skip_special_tokens=True)
    return result


def run(save, have):
    target, draft, tokenizer, _quant, _original = setup()
    tap = HeadTap(target.lm_head)
    head = target.lm_head.weight.float()
    # Part 2 in bfloat16, as every earlier run: sequential, packed, row-local (rows of a depth together), row-local (one row per call).
    for rec in records(TEST):
        key = f'bf16_free_q{rec["question_id"]}'
        if not have(key):
            result = free_running(target, draft, tokenizer, tap, head, rec)
            save(key, result)
            print(key, len(result['sequential']['tokens']), {name: (result[name]['same_as_sequential'], result[name]['first_difference'],
                  result[name]['sequential_margin_there']) for name in ('packed', 'row_local', 'row_local_one_at_a_time')}, flush=True)
    # Part 1 with float32 intermediates: does a last-bit difference a thousand times smaller give the same disagreement?
    target.float()                                            # the quantized weights are exactly representable; only intermediates change
    head = target.lm_head.weight.float()
    for rec in records(VALID[:4]):
        key = f'fp32_forced_q{rec["question_id"]}'
        if not have(key):
            result = teacher_forced(target, tap, head, rec)
            save(key, result)
            again = result['same_step_again']
            print(key, 'archive', result['choices_equal_to_archive'], '/', result['answer_tokens'],
                  'alone', sum(x[0] for x in again['alone']), 'batched', sum(x[0] for x in again['batched']), 'of', len(again['steps']),
                  'windows', sum(x[1] for x in result['windows']), '/', len(result['windows']), flush=True)
    # Part 2 again with float32 intermediates: the reference is this precision's own sequential output.
    for rec in records(TEST):
        key = f'fp32_free_q{rec["question_id"]}'
        if not have(key):
            result = free_running(target, draft, tokenizer, tap, head, rec, one_at_a_time=False)
            save(key, result)
            print(key, len(result['sequential']['tokens']), {name: (result[name]['same_as_sequential'], result[name]['first_difference'],
                  result[name]['sequential_margin_there']) for name in ('packed', 'row_local')}, flush=True)
