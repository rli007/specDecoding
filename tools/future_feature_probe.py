"""Bounded Llama experiments: DPara-style endpoint grids and shared future banks.

Acceptance is replayed against sequential BF16 target references. This does not
measure overlapped GPU throughput or establish quantized verifier correctness.
The grid adapts a public DFlash checkpoint, not the paper's trained DSpark model.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.eagle3_search import write_json
from tools.sd_targets import DEFAULT, TARGETS, get
from tools.shared_backbone_probe import DraftLinear

# The Llama pair, kept under these names; main() takes --target (tools/sd_targets.py).
LLAMA = TARGETS[DEFAULT]
TARGET, TARGET_REVISION = LLAMA.target, LLAMA.target_revision
DRAFT, REVISION = LLAMA.dflash, LLAMA.dflash_revision


def split(qid):
    return 'heldout' if qid % 10 in (2, 3) else 'tuning' if qid % 10 == 1 else 'train'


def prefix_match(proposed, reference):
    n = 0
    for a, b in zip(proposed, reference):
        if a != b:
            break
        n += 1
    return n


def grid_layout(context, spine, endpoints, horizon, *, device, dtype):
    """Feature-less causal spine plus isolated future groups, skipping bonus.

    Endpoint e is the number of spine tokens accepted (1..spine). The unknown
    bonus occupies context+e; the first forecast occupies context+e+1.
    Context columns are committed target features, not current verifier states.
    """
    if context < 0 or min(spine, horizon) < 1 or not endpoints:
        raise ValueError('Empty layout')
    if any(not 1 <= e <= spine for e in endpoints):
        raise ValueError('Endpoint outside spine')
    rows = spine + len(endpoints) * horizon
    visible = torch.zeros(rows, context + rows, dtype=torch.bool, device=device)
    visible[:, :context] = True
    visible[:spine, context:context+spine] = torch.ones(spine, spine, device=device).tril().bool()
    positions = list(range(context + spine))
    for i, e in enumerate(endpoints):
        start = spine + i*horizon
        visible[start:start+horizon, context:context+e] = True
        visible[start:start+horizon, context+start:context+start+horizon] = True
        positions.extend(range(context+e+1, context+e+1+horizon))
    mask = torch.zeros_like(visible, dtype=dtype).masked_fill(~visible, torch.finfo(dtype).min)
    return mask[None, None], torch.tensor([positions], device=device)


class LateHead(nn.Module):
    """Trainable rank-64 correction; selected-vocabulary execution is optional.

    The full output matrix is streamed once per selected predecessor at inference.
    Report this cost; it is not assumed resident or free on Sphinx.
    """
    def __init__(self, hidden, vocab, rank=64, max_endpoint=32):
        super().__init__()
        self.prev = nn.Linear(hidden, rank, bias=False)
        self.context = nn.Linear(hidden, rank, bias=False)
        self.endpoint = nn.Embedding(max_endpoint+1, rank)
        self.output = nn.Linear(rank, vocab, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, previous_embeddings, hidden, endpoint, candidates=None):
        # Token embeddings and final hidden states have very different scales.
        # Without normalization the hidden stream can drown out the actual bonus.
        normalize = lambda x: F.rms_norm(x.float(), (x.shape[-1],)).to(x.dtype)
        z = torch.tanh(self.prev(normalize(previous_embeddings)) + self.context(normalize(hidden))
                       + self.endpoint.weight[endpoint])
        if candidates is None:
            return self.output(z)
        return (self.output.weight[candidates] * z.unsqueeze(-2)).sum(-1)


def install_adapters(model, rank=8, include_fc=False, all_projections=False):
    model.requires_grad_(False)
    result = []
    names = ('q_proj','v_proj')
    if all_projections:
        names += ('k_proj','o_proj','gate_proj','up_proj','down_proj')
    for name, module in list(model.named_modules()):
        if isinstance(module, nn.Linear) and (name.endswith(names) or (include_fc and name == 'fc')):
            parent, _, child = name.rpartition('.')
            adapter = DraftLinear(module, rank)
            setattr(model.get_submodule(parent) if parent else model, child, adapter)
            result.append(adapter)
    if not result:
        raise ValueError('No adapters installed')
    return result


class EndpointGrid(nn.Module):
    def __init__(self, draft, target, rank=8):
        super().__init__()
        self.draft = draft
        # Avoid registering/forking the entire frozen target in checkpoints.
        object.__setattr__(self, 'target', target)
        self.adapters = install_adapters(draft, rank, include_fc=True)
        self.head = LateHead(target.config.hidden_size, target.config.vocab_size).to(
            device=target.device, dtype=target.dtype)

    def forward(self, features, spine, horizon, endpoints=None):
        endpoints = endpoints or list(range(1, len(spine)+1))
        device, dtype = self.target.device, self.target.dtype
        ids = torch.tensor([spine + [self.draft.mask_token_id]*(len(endpoints)*horizon)], device=device)
        mask, positions = grid_layout(features.shape[1], len(spine), endpoints, horizon, device=device, dtype=dtype)
        for a in self.adapters:
            a.start = 0
        hidden = self.draft(target_hidden=features, noise_embedding=self.target.get_input_embeddings()(ids),
                            attention_mask=mask, position_ids=positions, use_cache=False)
        return hidden[:, len(spine):].reshape(len(endpoints), horizon, -1)


class FutureBank(nn.Module):
    """Frozen target GEMMs shared by verifier rows and forecast-only adapters.

    Each view sees the entire proposed spine, including untrusted suffixes.
    Its position offset is fixed before verification. The selected endpoint
    state and actual bonus are used only by the late mixer/head.
    """
    def __init__(self, target, horizon=12, views=4, rank=8, mask_id=128002, all_projections=False):
        super().__init__()
        self.target = target
        self.adapters = install_adapters(target.model, rank, all_projections=all_projections)
        self.horizon, self.views = horizon, views
        seed = target.get_input_embeddings().weight[mask_id].detach()
        self.masks = nn.Parameter(seed.repeat(views, horizon, 1) + torch.randn(views, horizon, seed.numel(),
                                   device=seed.device, dtype=seed.dtype)*.01)
        self.mixer = nn.Linear(2*seed.numel(), views).to(device=seed.device, dtype=seed.dtype)
        nn.init.zeros_(self.mixer.weight)
        nn.init.zeros_(self.mixer.bias)
        self.head = LateHead(seed.numel(), target.config.vocab_size).to(device=seed.device, dtype=seed.dtype)

    def forward(self, prefix, spine, horizon, views, cache=None):
        if not 1 <= views <= self.views or not 1 <= horizon <= self.horizon:
            raise ValueError('Bank exceeds trained capacity')
        p, s = len(prefix), len(spine)
        cached = cache is not None
        if cached and cache.get_seq_length() != p:
            raise ValueError('Only the committed prefix may be cached')
        ids = torch.tensor([spine if cached else prefix+spine], device=self.masks.device)
        embeddings = self.target.get_input_embeddings()(ids)
        incoming = torch.cat((embeddings, self.masks[:views, :horizon].reshape(1, views*horizon, -1)), 1)
        total = p+s+views*horizon
        visible = torch.zeros(total, total, dtype=torch.bool, device=ids.device)
        visible[:p+s, :p+s] = torch.ones(p+s, p+s, device=ids.device).tril().bool()
        positions = list(range(p+s))
        for v in range(views):
            start = p+s+v*horizon
            visible[start:start+horizon, :p+s] = True
            visible[start:start+horizon, start:start+horizon] = True
            anchor = 1 + round(v*(s-1)/max(1, views-1))
            positions.extend(range(p+anchor+1, p+anchor+1+horizon))
        mask = torch.zeros_like(visible, dtype=incoming.dtype).masked_fill(~visible, torch.finfo(incoming.dtype).min)
        if cached:
            mask = mask[p:]
            positions = positions[p:]
        for a in self.adapters:
            a.start = s if cached else p+s
        try:
            hidden = self.target.model(inputs_embeds=incoming, attention_mask=mask[None, None],
                        position_ids=torch.tensor([positions], device=ids.device),
                        past_key_values=cache, use_cache=cached).last_hidden_state
        finally:
            for a in self.adapters:
                a.start = None
        start = 0 if cached else p
        return hidden[:, start+s:].reshape(views, horizon, -1), hidden[0, start:start+s]

    def mixture(self, bank, endpoint_state, bonus):
        embedding = self.target.get_input_embeddings()(torch.tensor(bonus, device=bank.device))
        return self.mixer(torch.cat((endpoint_state, embedding)))[:bank.shape[0]].float().softmax(0)

    def select(self, bank, endpoint_state, bonus):
        scores = self.mixture(bank, endpoint_state, bonus)
        return (bank * scores[:, None, None].to(bank.dtype)).sum(0)


def parameters(model):
    return [p for p in model.parameters() if p.requires_grad]


def save_trainable(model, path):
    torch.save({n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}, path)


def load_trainable(model, path):
    state = torch.load(path, map_location='cpu', weights_only=True)
    expected = {n for n, p in model.named_parameters() if p.requires_grad}
    if set(state) != expected:
        raise ValueError('Checkpoint trainable parameter names differ')
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in state:
                p.copy_(state[n])


@torch.no_grad()
def native_logits(draft, target, features, root, horizon):
    """One frozen DFlash block pass: [horizon, vocab] logits for the masked positions."""
    adapters = [m for m in draft.modules() if isinstance(m, DraftLinear)]
    previous = [a.start for a in adapters]
    for a in adapters:
        a.start = None
    try:
        ids = torch.tensor([[root] + [draft.mask_token_id]*horizon], device=target.device)
        positions = torch.arange(features.shape[1]+horizon+1, device=target.device)[None]
        hidden = draft(target_hidden=features, noise_embedding=target.get_input_embeddings()(ids),
                       position_ids=positions, use_cache=False)
        return target.lm_head(hidden[:, 1:])[0]
    finally:
        for a, start in zip(adapters, previous):
            a.start = start


@torch.no_grad()
def native(draft, target, features, root, horizon):
    return native_logits(draft, target, features, root, horizon).argmax(-1).tolist()


def topk_with_argmax_first(logits, k):
    """Top-k ids/log-probs per position, forcing rank 0 to equal argmax (the native chain).

    BF16 logits can tie; topk's order among ties is unspecified while argmax takes the
    first index, so rank 0 is pinned to argmax to keep the chain replay exact.
    """
    logprobs = torch.log_softmax(logits.float(), -1)
    values, ids = logprobs.topk(k, -1)
    best = logits.argmax(-1)
    for row in range(ids.shape[0]):
        if ids[row, 0] != best[row]:
            hit = (ids[row] == best[row]).nonzero()
            j = int(hit[0]) if len(hit) else k-1
            ids[row, 1:j+1] = ids[row, :j].clone()
            values[row, 1:j+1] = values[row, :j].clone()
            ids[row, 0], values[row, 0] = best[row], logprobs[row, best[row]]
    return ids, values, best


@torch.no_grad()
def topk_lists(records, target, draft, horizons, k, parts=None):
    """Per-offset DFlash top-k lists. Under greedy reference replay the drafter input at an
    offset is fixed (root = reference token), so these serve every tree shape offline.
    With `parts`, each question is saved as it finishes and reused on a rerun."""
    out = {}
    for rec in records:
        part = parts/f"{rec['question_id']}.pt" if parts is not None else None
        if part is not None and part.exists():
            saved = torch.load(part, weights_only=True)
            if all(f'h{h}' in saved for h in horizons):
                out[rec['question_id']] = saved
                print('topk reuse', rec['question_id'], flush=True)
                continue
        features = rec['features'].to(target.device)
        entry = {'question_id':rec['question_id'], 'split':rec['split'], 'category':rec['category'],
                 'tokens':rec['tokens']}
        if 'target_topk' in rec:
            entry['target_topk'] = rec['target_topk']
        for h in horizons:
            ids, logprobs, best = [], [], []
            for offset in range(len(rec['tokens'])):
                end = len(rec['prompt_ids'])+offset
                i, v, b = topk_with_argmax_first(
                    native_logits(draft, target, features[:, :end], rec['tokens'][offset], h), k)
                ids.append(i.int().cpu()); logprobs.append(v.half().cpu()); best.append(b.int().cpu())
            entry[f'h{h}'] = {'ids':torch.stack(ids), 'logprobs':torch.stack(logprobs),
                              'argmax':torch.stack(best)}
        out[rec['question_id']] = entry
        if part is not None:
            part.parent.mkdir(parents=True, exist_ok=True)
            torch.save(entry, part)
        print('topk', rec['question_id'], len(rec['tokens']), flush=True)
        del features
    return out


def feature_prefix(record, offset, device):
    end = len(record['prompt_ids'])+offset
    return record['features'][:, :end].to(device)


def quantize_sphinx(target, draft, maps, compile_kernel=True):
    """Sphinx mixed precision, as tools/eagle3_search.py `sphinx_mixed`: target NF4-in-INT6 weights and
    linear inputs, INT6 attention operands and lm_head input; drafter NF4 weights with INT6 linear
    inputs, attention and head. HF models keep the two attention matmuls in a module-level
    `eager_attention_forward`, so that function is re-bound with a quantizing `torch` first (models
    must be loaded with eager attention); `install` then copies the patched globals. KV stays floating."""
    import sys as _sys
    import types
    from tools.eagle3_quantization import AttentionTorch, Quantizer, install
    quantizer = Quantizer(maps, next(target.parameters()).device, compile_kernel=compile_kernel)
    patched = []
    for model in (target, draft):
        assert model.config._attn_implementation == 'eager', 'quantized attention needs eager attention'
        for m in model.modules():
            module = _sys.modules[type(m).__module__]
            if not type(m).__name__.endswith('Attention') or module.__name__ in patched:
                continue
            f = module.eager_attention_forward
            namespace = dict(f.__globals__)
            namespace['torch'] = AttentionTorch(quantizer, 'int6')
            module.eager_attention_forward = types.FunctionType(f.__code__, namespace, f.__name__,
                                                                f.__defaults__, f.__closure__)
            patched.append(module.__name__)
    return {'target': install(target, quantizer, 'nf4_6'), 'draft': install(draft, quantizer, 'int6'),
            'eager_attention_patched': patched}


SYSTEM_PROMPT = 'You are a helpful assistant.'   # tools/eagle3_search.py --prompt-format system


def prompt_ids(tokenizer, question, prompt_format, template_kwargs=None):
    """user_only: E43's prompts. system: built exactly as tools/eagle3_search.py does by default.
    template_kwargs: the target's extra chat-template arguments (Qwen3: thinking off)."""
    extra = template_kwargs or {}
    if prompt_format == 'system':
        text = tokenizer.apply_chat_template([{'role': 'system', 'content': SYSTEM_PROMPT},
                                              {'role': 'user', 'content': question}],
                                             tokenize=False, add_generation_prompt=True, **extra)
        return tokenizer(text, add_special_tokens=False, return_tensors='pt').input_ids
    out = tokenizer.apply_chat_template([{'role': 'user', 'content': question}],
                                        add_generation_prompt=True, return_tensors='pt', **extra)
    return out['input_ids'] if hasattr(out, 'keys') else out   # transformers 5 returns a BatchEncoding


def prepare(target, draft, tokenizer, prompts, directory, max_tokens, limit, quantize='none',
            prompt_format='user_only', question_ids=None, spec=LLAMA, target_topk=0):
    directory.mkdir(parents=True, exist_ok=True)
    manifest = {'target': spec.target, 'target_revision': target.config._commit_hash, 'draft': spec.dflash,
                'draft_revision': spec.dflash_revision, 'max_tokens': max_tokens, 'limit': limit,
                'prompts_sha256': hashlib.sha256(prompts.read_bytes()).hexdigest(), 'records': []}
    if quantize != 'none':
        manifest['quantize'] = quantize   # references and features come from the quantized target
    if prompt_format != 'user_only':
        manifest['prompt_format'] = prompt_format
    if question_ids:
        manifest['question_ids'] = sorted(question_ids)
    if spec.template_kwargs:
        manifest['template_kwargs'] = spec.template_kwargs
    if target_topk:
        manifest['target_topk'] = target_topk   # the target's own top tokens and log chances, beside each reference token
    if (directory/'manifest.json').exists():
        old = json.loads((directory/'manifest.json').read_text())
        if any(old.get(k) != manifest[k] for k in manifest if k != 'records'):
            raise ValueError('Dataset provenance changed; use a new data stage')
    items = [json.loads(line) for line in prompts.read_text().splitlines()]
    items = [i for i in items if i['question_id'] in question_ids] if question_ids else items[:limit]
    for item in items:
        qid = item['question_id']
        path = directory/f'{qid}.pt'
        if not path.exists():
            ids = prompt_ids(tokenizer, item['turns'][0], prompt_format, spec.template_kwargs).to(target.device)
            if ids.shape[1] > 1024:
                raise ValueError('Unexpected long prompt; do not silently truncate it')
            tokens, parts, cache, own = [], [], None, []
            incoming = ids
            with torch.no_grad():
                for _ in range(max_tokens):
                    out = target(incoming, past_key_values=cache, use_cache=True,
                                 output_hidden_states=True, logits_to_keep=1)
                    parts.append(torch.cat([out.hidden_states[i+1] for i in draft.target_layer_ids], -1).cpu())
                    cache = out.past_key_values
                    incoming = out.logits[:, -1:].argmax(-1)
                    if target_topk:   # from the very logits that chose the token, so rank 0 is the reference token
                        i, v, _ = topk_with_argmax_first(out.logits[0, -1:], target_topk)
                        own.append((i.int().cpu(), v.half().cpu()))
                    token = int(incoming.item())
                    tokens.append(token)
                    if token in spec.stop_ids:
                        break
            record = {'question_id':qid, 'split':split(qid), 'category':item['category'],
                      'prompt_ids':ids[0].tolist(), 'tokens':tokens, 'features':torch.cat(parts, 1)}
            if target_topk:
                record['target_topk'] = {'ids':torch.cat([i for i, _ in own]), 'logprobs':torch.cat([v for _, v in own])}
            torch.save(record, path)
            del cache, out, parts
        record = torch.load(path, weights_only=True)
        manifest['records'].append({k:record[k] for k in ('question_id','split','category')})
        print('reference', qid, len(record['tokens']), flush=True)
    write_json(directory/'manifest.json', manifest)


def load_records(directory):
    manifest = json.loads((directory/'manifest.json').read_text())
    return [torch.load(directory/f"{r['question_id']}.pt", weights_only=True) for r in manifest['records']]


@torch.no_grad()
def diagnostics(model, rec, case):
    target, h = model.target, 7
    spine, offset = case['spine'], case['offset']
    if isinstance(model, EndpointGrid):
        features = feature_prefix(rec,offset,target.device)
        all_branches = model(features,spine,h)
        changed = [spine[0]] + [(t+17) % target.config.vocab_size for t in spine[1:]]
        perturbed = model(features,changed,h)
        single = model(features,spine,h,[1])[0]
        result = {'earliest_endpoint_isolated_from_rejected_suffix':torch.equal(all_branches[0],perturbed[0]),
                  'packed_vs_single_endpoint_max_abs':float((single-all_branches[0]).abs().max()),
                  'packed_vs_single_endpoint_top1_agreement':float((target.lm_head(single).argmax(-1)==
                                                        target.lm_head(all_branches[0]).argmax(-1)).float().mean())}
        hidden = all_branches[0,0]
    else:
        prefix = rec['prompt_ids']+rec['tokens'][:offset]
        bank, original = model(prefix,spine,h,4)
        saved = model.masks.detach().clone()
        model.masks.add_(7)
        _, changed = model(prefix,spine,h,4)
        model.masks.copy_(saved)
        ordinary = target.model(torch.tensor([prefix+spine],device=target.device)).last_hidden_state[0,-len(spine):]
        result = {'verification_isolated_from_forecast_values':torch.equal(original,changed),
                  'packed_vs_causal_verification_max_abs':float((ordinary-original).abs().max()),
                  'packed_vs_causal_verification_top1_agreement':float((target.lm_head(original).argmax(-1)==
                                                            target.lm_head(ordinary).argmax(-1)).float().mean())}
        hidden = bank[0,0]
    bonus = case['bonus']
    embedding = target.get_input_embeddings()
    a = model.head(embedding(torch.tensor(bonus,device=target.device)),hidden,1)
    b = model.head(embedding(torch.tensor((bonus+1)%target.config.vocab_size,device=target.device)),hidden,1)
    result['late_head_bonus_changes_logits_max_abs'] = float((a-b).abs().max())
    result['head_output_weight_bytes'] = model.head.output.weight.numel()*model.head.output.weight.element_size()
    if not next(v for k,v in result.items() if 'isolated' in k):
        raise AssertionError(f'Unsafe attention dependency: {result}')
    return result


@torch.no_grad()
def make_cases(records, target, draft, horizon, directory):
    path = directory/f'cases_h{horizon}.json'
    if path.exists():
        return json.loads(path.read_text())
    cases = []
    for rec in records:
        for offset in range(0, len(rec['tokens'])-horizon-2, 16):
            h = 7 if (offset//16) % 2 == 0 else horizon
            spine = [rec['tokens'][offset]] + native(draft, target, feature_prefix(rec, offset, target.device), rec['tokens'][offset], h)
            e = prefix_match(spine, rec['tokens'][offset:])
            labels = rec['tokens'][offset+e+1:offset+e+1+horizon]
            if not labels:
                continue
            cases.append({'question_id':rec['question_id'], 'offset':offset, 'spine':spine, 'endpoint':e,
                          'bonus':rec['tokens'][offset+e], 'labels':labels})
        print('cases',rec['question_id'],len(cases),flush=True)
    write_json(path, cases)
    return cases


def corrected_logits(model, hidden, previous, endpoint, target):
    embedding = target.get_input_embeddings()(previous)
    return target.lm_head(hidden) + model.head(embedding, hidden, endpoint)


@torch.no_grad()
def next_policy_case(model, rec, case, horizon):
    """Train on a second round whose proposed spine comes from this student.

    References enter only through the verifier and subsequent training labels.
    The proposal computation receives historical tokens and the known bonus.
    """
    offset, e = case['offset'], case['endpoint']
    if isinstance(model,FutureBank):
        bank, states = model(rec['prompt_ids']+rec['tokens'][:offset],case['spine'],horizon,2)
        hidden = model.select(bank,states[e-1],case['bonus'])
    else:
        branches = model(feature_prefix(rec,offset,model.target.device),case['spine'],horizon)
        hidden = branches[e-1]
    proposed,_ = choose(model,hidden,case['bonus'],e,model.target)
    offset += e
    spine = [case['bonus']]+proposed
    e = prefix_match(spine,rec['tokens'][offset:])
    if offset+e+1 >= len(rec['tokens']):
        return case
    return {'question_id':rec['question_id'],'offset':offset,'spine':spine,'endpoint':e,
            'bonus':rec['tokens'][offset+e], 'labels':rec['tokens'][offset+e+1:offset+e+1+horizon]}


@torch.no_grad()
def choose(model, hidden, bonus, endpoint, target, shortlist=0, use_head=True, base_logits=None):
    base = target.lm_head(hidden) if base_logits is None else base_logits
    selected, previous = [], bonus
    for j in range(hidden.shape[0]):
        logits = base[j]
        candidates = logits.topk(shortlist).indices if shortlist else None
        if use_head:
            prev = target.get_input_embeddings()(torch.tensor(previous, device=hidden.device))
            correction = model.head(prev, hidden[j], endpoint, candidates)
            logits = logits + correction if candidates is None else logits[candidates] + correction
        elif candidates is not None:
            logits = logits[candidates]
        previous = int(logits.argmax()) if candidates is None else int(candidates[logits.argmax()])
        selected.append(previous)
    return selected, base


def train(model, records, cases, steps, output, teacher=None, horizon=12, distill=False):
    by_id = {r['question_id']:r for r in records}
    training = [c for c in cases if split(c['question_id']) == 'train']
    if not training:
        raise ValueError('No training cases')
    random.shuffle(training)
    target = model.target
    head_ids = {id(p) for p in model.head.parameters()}
    optimizer = torch.optim.AdamW([
        {'params':[p for p in parameters(model) if id(p) not in head_ids], 'lr':2e-4},
        {'params':list(model.head.parameters()), 'lr':2e-3}], weight_decay=.01)
    history, started = [], time.monotonic()
    model.eval()  # no dropout; gradients remain enabled
    for step in range(steps):
        case = training[step % len(training)] if step < len(training) else random.choice(training)
        if (isinstance(model,FutureBank) or distill) and step >= 200 and step % 4 == 0:
            case = next_policy_case(model,by_id[case['question_id']],case,horizon)
        rec, e = by_id[case['question_id']], case['endpoint']
        labels = case['labels'][:random.choice((7, horizon))]
        h = len(labels)
        if isinstance(model, EndpointGrid):
            hidden = model(feature_prefix(rec, case['offset'], target.device), case['spine'], h, [e])[0]
            feature_loss = hidden.sum()*0
        else:
            prefix = rec['prompt_ids'] + rec['tokens'][:case['offset']]
            views = random.choice((2, 4))
            bank, states = model(prefix, case['spine'], h, views)
            hidden = model.select(bank, states[e-1], case['bonus'])
            # Teacher has exactly the same historical features and proposal spine.
            with torch.no_grad():
                desired = teacher(feature_prefix(rec, case['offset'], target.device), case['spine'], h, [e])[0]
            feature_loss = F.mse_loss(F.normalize(hidden.float(),dim=-1), F.normalize(desired.float(),dim=-1))*hidden.shape[-1]
        previous = torch.tensor([case['bonus']]+labels[:-1], device=target.device)
        logits = corrected_logits(model, hidden, previous, e, target)
        losses = F.cross_entropy(logits.float(), torch.tensor(labels, device=target.device), reduction='none')
        if distill:
            with torch.no_grad():
                if 'final_hidden' not in rec:
                    ids = torch.tensor([rec['prompt_ids']+rec['tokens']],device=target.device)
                    rec['final_hidden'] = target.model(ids,use_cache=False).last_hidden_state[0].cpu()
                start = len(rec['prompt_ids'])+case['offset']+e
                teacher_logits = target.lm_head(rec['final_hidden'][start:start+h].to(target.device))
                teacher_probs = teacher_logits.float().softmax(-1)
            # DPara's probability-distance/CE mixture. This teacher-forced
            # distribution is training supervision only, never proposal input.
            distance = (logits.float().softmax(-1)-teacher_probs).abs().sum(-1)
            losses = .1*losses + .9*distance
        weights = torch.exp(-torch.arange(h, device=target.device)/4)
        loss = (losses*weights).sum()/weights.sum() + .1*feature_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        norm = nn.utils.clip_grad_norm_(parameters(model), 1.0)
        if not torch.isfinite(loss) or not torch.isfinite(norm):
            raise FloatingPointError('Non-finite training state')
        optimizer.step()
        if step % 25 == 0 or step+1 == steps:
            item = {'step':step+1, 'loss':float(loss), 'feature_loss':float(feature_loss),
                    'elapsed_seconds':time.monotonic()-started}
            history.append(item)
            print('train',json.dumps(item),flush=True)
            write_json(output/'training.json',history)
        if (step+1) % 200 == 0:
            save_trainable(model, output/'checkpoint.pt')
    save_trainable(model, output/'checkpoint.pt')
    return history


@torch.no_grad()
def replay(records, target, draft, model, horizon, *, views=0, shortlist=0, use_head=True):
    turns = []
    for rec in records:
        offset, rounds = 0, []
        spine = None
        cache = None
        if isinstance(model, FutureBank):
            cache = target.model(torch.tensor([rec['prompt_ids']], device=target.device), use_cache=True).past_key_values
        started = time.monotonic()
        while offset < len(rec['tokens']):
            features = feature_prefix(rec, offset, target.device)
            if spine is None or model is None:
                root = rec['tokens'][offset]  # pending token supplied by prior verification
                spine = [root] + native(draft, target, features, root, horizon)
            # Precompute BEFORE accessing the verification result/bonus.
            if isinstance(model, EndpointGrid):
                future = model(features, spine, horizon)
                future_logits = target.lm_head(future)
                row_count = len(spine)*(horizon+1)
            elif isinstance(model, FutureBank):
                future, states = model(rec['prompt_ids']+rec['tokens'][:offset], spine, horizon, views, cache)
                # One shared vocabulary projection, before the endpoint is known.
                joint = target.lm_head(torch.cat((states, future.reshape(-1,future.shape[-1])),0))
                future_logits = joint[len(spine):].reshape(views,horizon,-1)
                row_count = len(spine)+views*horizon
            else:
                row_count = len(spine)
            e = prefix_match(spine, rec['tokens'][offset:])
            if e < 1:
                raise AssertionError('Known root was not retained')
            step = {'offset':offset, 'appended':e, 'verify_rows':len(spine), 'precompute_rows':row_count}
            offset += e
            if cache is not None:
                cache.crop(len(rec['prompt_ids'])+offset)
            if offset < len(rec['tokens']) and model is not None:
                bonus = rec['tokens'][offset]
                if isinstance(model, EndpointGrid):
                    hidden, base = future[e-1], future_logits[e-1]
                else:
                    weights = model.mixture(future,states[e-1],bonus)
                    hidden = (future*weights[:,None,None].to(future.dtype)).sum(0)
                    # Linear LM projection commutes with mixing mathematically;
                    # BF16 reduction order may differ. Measure this implementation.
                    base = (future_logits*weights[:,None,None].to(future_logits.dtype)).sum(0)
                proposed, base = choose(model, hidden, bonus, e, target, shortlist, use_head, base)
                # Diagnostic only, evaluated after proposals are fixed.
                labels = rec['tokens'][offset+1:offset+1+horizon]
                candidate_ids = base.topk(32).indices.tolist()
                oracle = 0
                for ids, correct in zip(candidate_ids, labels):
                    if correct not in ids:
                        break
                    oracle += 1
                step['top32_oracle_future_prefix'] = oracle
                step['next_proposal_prefix'] = prefix_match(proposed, labels)
                spine = [bonus] + proposed
            rounds.append(step)
        turns.append({'question_id':rec['question_id'], 'category':rec['category'], 'tokens':len(rec['tokens']),
                      'rounds':len(rounds), 'steps':rounds, 'replay_seconds':time.monotonic()-started})
        print('replay',rec['question_id'],len(rec['tokens'])/len(rounds),flush=True)
    tokens, rounds = sum(t['tokens'] for t in turns), sum(t['rounds'] for t in turns)
    return {'tokens':tokens, 'rounds':rounds, 'tokens_per_round':tokens/rounds, 'turns':turns}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=('prepare','grid','bank','topk','prepare_topk'), required=True)
    parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--prompts',type=Path,default=Path('/opt/EAGLE/eagle/data/mt_bench/question.jsonl'))
    parser.add_argument('--grid',type=Path)
    parser.add_argument('--resume',type=Path)
    parser.add_argument('--distill',action='store_true')
    parser.add_argument('--bank-all-projections',action='store_true')
    parser.add_argument('--steps',type=int,default=600)
    parser.add_argument('--max-tokens',type=int,default=160)
    parser.add_argument('--limit',type=int,default=80)
    parser.add_argument('--horizon',type=int,default=12)
    parser.add_argument('--topk-horizons',default='12')
    parser.add_argument('--topk-k',type=int,default=32)
    parser.add_argument('--quantize',choices=('none','sphinx'),default='none',
                        help='sphinx: NF4/INT6 target and drafter (fake-quant, floating KV); needs eager attention')
    parser.add_argument('--quantization-maps',type=Path,default=Path('/repo/quantization_maps.json'))
    parser.add_argument('--prompt-format',choices=('user_only','system'),default='user_only',
                        help="system = EAGLE's default template (system: 'You are a helpful assistant.')")
    parser.add_argument('--question-ids',default='',help='comma list; overrides --limit for prepare')
    parser.add_argument('--target-topk',type=int,default=0,
                        help='prepare_topk: also save the target\'s own top tokens and log chances at every reference position')
    parser.add_argument('--target',choices=sorted(TARGETS),default=DEFAULT,
                        help='target + DFlash drafter pair from tools/sd_targets.py')
    args = parser.parse_args()
    spec = get(args.target)
    if args.phase == 'bank' and spec.key != DEFAULT:
        raise ValueError("The future bank seeds its mask rows from a Llama reserved token; only the default target is wired")
    torch.manual_seed(17); random.seed(17); torch.set_num_threads(2)
    if not torch.cuda.is_available():
        raise RuntimeError('Use Modal for the 8B experiment; CPU unit tests cover mechanics')
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    attention = 'eager' if args.quantize != 'none' else 'sdpa'
    target = AutoModelForCausalLM.from_pretrained(spec.target, revision=spec.target_revision, torch_dtype=torch.bfloat16,
                device_map='cuda', attn_implementation=attention).eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(spec.target, revision=spec.target_revision)
    draft = AutoModel.from_pretrained(spec.dflash, revision=spec.dflash_revision, trust_remote_code=True,
                torch_dtype=torch.bfloat16, device_map='cuda', attn_implementation=attention).eval().requires_grad_(False)
    shape = lambda c: (c.vocab_size, c.hidden_size)
    if shape(draft.config) != shape(target.config) or draft.config.num_target_layers != target.config.num_hidden_layers:
        raise ValueError(f'{spec.dflash} was not built for the shape of {spec.target}')
    manifest_file = args.data/'manifest.json'
    if manifest_file.exists() and json.loads(manifest_file.read_text()).get('target', TARGET) != spec.target:
        raise ValueError('The data stage holds references from another target')
    quantization = quantize_sphinx(target, draft, args.quantization_maps) if args.quantize == 'sphinx' else None
    args.output.mkdir(parents=True,exist_ok=True)
    metadata = {'status':'running', 'phase':args.phase, 'precision':'BF16', 'oracle_replay':True,
                'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'target':spec.target,'draft':spec.dflash,
                'draft_revision':spec.dflash_revision,'target_revision':target.config._commit_hash,
                'steps':args.steps,'horizon':args.horizon,'configuration':vars(args).copy()}
    import transformers
    metadata.update(torch_version=str(torch.__version__), transformers_version=transformers.__version__,
                    gpu=torch.cuda.get_device_name(), seed=17,
                    head_lr=.002, adapter_lr=.0002,
                    bank_second_round_training='one in four updates after update 200')
    metadata['configuration'] = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    metadata['quantization'] = quantization
    if quantization:
        metadata['precision'] = 'Sphinx NF4/INT6 target and drafter (fake-quant, floating KV)'
    write_json(args.output/'summary.json',metadata)
    if args.phase in ('topk', 'prepare_topk'):
        if args.phase == 'prepare_topk':
            prepare(target,draft,tokenizer,args.prompts,args.data,args.max_tokens,args.limit,args.quantize,
                    args.prompt_format,{int(q) for q in args.question_ids.split(',')} if args.question_ids else None,
                    spec=spec, target_topk=args.target_topk)
        records = load_records(args.data)
        records = records if args.question_ids else records[:args.limit]
        horizons = [int(h) for h in args.topk_horizons.split(',')]
        started = time.monotonic()
        lists = topk_lists(records,target,draft,horizons,args.topk_k,parts=args.output/'topk_parts')
        torch.save({'k':args.topk_k,'horizons':horizons,'draft':spec.dflash,'draft_revision':spec.dflash_revision,
                    'quantize':args.quantize,
                    'data_manifest_sha256':hashlib.sha256((args.data/'manifest.json').read_bytes()).hexdigest(),
                    'records':lists}, args.output/'topk.pt')
        metadata.update(records=len(lists), positions=sum(len(r['tokens']) for r in lists.values()),
                        topk_seconds=time.monotonic()-started,
                        data_manifest_sha256=hashlib.sha256((args.data/'manifest.json').read_bytes()).hexdigest())
    elif args.phase == 'prepare':
        prepare(target,draft,tokenizer,args.prompts,args.data,args.max_tokens,args.limit,args.quantize,spec=spec)
        records = load_records(args.data)
        cases = make_cases(records,target,draft,args.horizon,args.data)
        metadata['data_manifest_sha256'] = hashlib.sha256((args.data/'manifest.json').read_bytes()).hexdigest()
        metadata['cases'] = len(cases)
    else:
        records = load_records(args.data)
        cases = make_cases(records,target,draft,args.horizon,args.data)
        grid = EndpointGrid(draft,target)
        if args.phase == 'bank':
            if args.grid is None:
                raise ValueError('Bank training requires its adapted grid teacher')
            load_trainable(grid,args.grid/'checkpoint.pt')
            grid.requires_grad_(False)
            model = FutureBank(target,args.horizon,all_projections=args.bank_all_projections)
            model.head.load_state_dict(grid.head.state_dict())
        else:
            model = grid
        if args.resume:
            load_trainable(model,args.resume)
        metadata['trainable_parameters'] = sum(p.numel() for p in parameters(model))
        metadata['training_cases'] = sum(split(c['question_id'])=='train' for c in cases)
        tuning = [r for r in records if r['split']=='tuning']
        heldout = [r for r in records if r['split']=='heldout']
        if args.phase == 'grid':
            initial = {str(h):replay(tuning,target,draft,model,h) for h in (7,args.horizon)}
            write_json(args.output/'initial.json',initial)
        train(model,records,cases,args.steps,args.output,grid if args.phase=='bank' else None,args.horizon,args.distill)
        case = next(c for c in cases if split(c['question_id'])=='train')
        rec = next(r for r in records if r['question_id']==case['question_id'])
        metadata['diagnostics'] = diagnostics(model,rec,case)
        write_json(args.output/'summary.json',metadata)
        results = {}
        configs = []
        for h in (7,args.horizon):
            if args.phase == 'grid':
                configs += [(f'grid_h{h}',h,0,0,True),(f'grid_h{h}_top32',h,0,32,True),
                            (f'grid_h{h}_no_head',h,0,0,False)]
            else:
                configs += [(f'bank_v{v}_h{h}',h,v,0,True) for v in (2,4)]
        for name,h,v,k,head in configs:
            results[name] = {'configuration':{'horizon':h,'views':v,'shortlist':k,'use_head':head},
                            'tuning':replay(tuning,target,draft,model,h,views=v,shortlist=k,use_head=head)}
            write_json(args.output/'results.json',results)
        # Selection uses tuning only. Report a single selected held-out model.
        best = max(results,key=lambda n:results[n]['tuning']['tokens_per_round'])
        cfg = results[best]['configuration']
        training_check = [r for r in records if r['split']=='train' and r['question_id']%10==4]
        results[best]['training_diagnostic'] = replay(training_check,target,draft,model,**cfg)
        results[best]['heldout'] = replay(heldout,target,draft,model,**cfg)
        native_results = {}
        for h in (7,9,args.horizon):
            native_results[str(h)] = {'tuning':replay(tuning,target,draft,None,h)}
        best_native = max(native_results,key=lambda n:native_results[n]['tuning']['tokens_per_round'])
        native_results[best_native]['heldout'] = replay(heldout,target,draft,None,int(best_native))
        write_json(args.output/'results.json',results)
        write_json(args.output/'native.json',native_results)
        metadata.update(selected=best, heldout=results[best]['heldout']['tokens_per_round'],
                        selected_native=best_native, native_heldout=native_results[best_native]['heldout']['tokens_per_round'])
    metadata['status']='complete'
    write_json(args.output/'summary.json',metadata)
    print(json.dumps(metadata),flush=True)


if __name__ == '__main__':
    main()
