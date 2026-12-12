"""Which drafter work can go without costing accepted tokens?  (card H10, mechanisms d and e)

Runs on a GPU inside Modal (modal_draft.py).  Raw forward passes only.  The target is used only for its
embeddings and output head; the saved reference answers and target features are replayed, so every number is
an oracle replay of acceptance, never a quality claim.  The drafter can never make the output wrong.

For every answer offset of every prompt one batched drafter pass produces the 12 slots' logits for:

  control            the unchanged quantized drafter (must reproduce the saved lists)
  gate@f             each layer keeps a fraction f of its FFN neurons, one set for the block's rows, chosen from
                     the block's own gate activations (the gate projection is streamed in full)
  oracle@f           the same with the true contribution sizes (a ceiling for any selection rule)
  static@f           a fixed set ranked on the fit prompts (the non-contextual control)
  noffn L, noattn L  the FFN, or the attention output, of drafter layer L removed (layer contributions)

and, from the control's final states, a low-rank preview of the output head:

  preview kind/r/N   project the state on r directions, score all tokens with the head restricted to those
                     directions, keep each slot's best N tokens, and use the exact scores of those N only

Each variant's lists are then replayed with a 24-row and a 64-row DDTree against the saved answer.
"""
import torch
from torch.nn import functional as F

from depth import records, setup
from gpu_pilot import best_tree, accepted
from tools.future_feature_probe import topk_with_argmax_first

FIT = [81, 91, 101, 111, 121, 131, 141, 151]
VALID = [q for q in range(81, 161) if q % 10 == 5]
TEST = [q for q in range(81, 161) if q % 10 in (0, 2, 6, 7, 9)]
HORIZON = 12
KEEP = (0.25, 0.5, 0.75)
PREVIEW_RANKS = (128, 256, 512)
PREVIEW_TOPS = (256, 1024, 4096)
FOLDER = '/results/draft_economy_20261201/drafter'


class ThinDraft:
    """Patches every FFN of the drafter once.  `scales[b]` says what batch row b does in each layer."""

    def __init__(self, draft):
        self.mlps = [m for m in draft.modules() if all(hasattr(m, a) for a in ('gate_proj', 'up_proj', 'down_proj'))]
        self.outs = [m for name, m in draft.named_modules() if name.endswith('o_proj')]
        assert len(self.mlps) == len(self.outs) and len(self.mlps) >= 1, (len(self.mlps), len(self.outs))
        self.neurons = self.mlps[0].gate_proj.out_features
        self.down_norm = [m.down_proj.weight.float().norm(dim=0) for m in self.mlps]
        self.gate_scale = [m.up_proj.weight.float().norm(dim=1)*d for m, d in zip(self.mlps, self.down_norm)]
        self.specs = None                # list of (kind, value) per batch row, or None for the unchanged drafter
        self.static = None               # [layers, neurons] ranking statistic from the fit prompts
        self.collect = None              # [layers, neurons] accumulator while fitting
        for i, mlp in enumerate(self.mlps):
            self.check(mlp)
            mlp.forward = self.ffn(i, mlp)
            self.outs[i].register_forward_hook(self.attention(i))

    @staticmethod
    def check(mlp):
        """The patch assumes the usual gated FFN.  Compare with the module's own forward on random input."""
        x = torch.randn(2, 3, mlp.gate_proj.in_features, device=mlp.gate_proj.weight.device, dtype=mlp.gate_proj.weight.dtype)*0.05
        mine = mlp.down_proj(F.silu(mlp.gate_proj(x))*mlp.up_proj(x))
        torch.testing.assert_close(mine, mlp(x), rtol=0, atol=0)

    def ffn(self, i, mlp):
        def forward(x):
            g = mlp.gate_proj(x)
            h = F.silu(g)*mlp.up_proj(x)
            if self.collect is not None:
                c = h.float().abs()*self.down_norm[i]
                self.collect[i] += (c/c.norm(dim=-1, keepdim=True).clamp_min(1e-9)).square().sum(tuple(range(c.dim() - 1)))
            if self.specs is not None:
                h = h*self.keep(i, g, h)
            return mlp.down_proj(h)
        return forward

    def keep(self, i, g, h):
        keep = torch.ones(h.shape, dtype=torch.bool, device=h.device)
        for b, (kind, value) in enumerate(self.specs):
            if kind == 'noffn' and value == i:
                keep[b] = False
            elif kind in ('gate', 'oracle', 'static'):
                k = max(1, round(value*self.neurons))
                if kind == 'static':
                    agg = self.static[i]
                else:
                    score = (F.silu(g[b].float()).abs()*self.gate_scale[i]) if kind == 'gate' else (h[b].float().abs()*self.down_norm[i])
                    score = score.reshape(-1, self.neurons)                   # every row of the block
                    agg = (score/score.norm(dim=-1, keepdim=True).clamp_min(1e-9)).square().sum(0)
                keep[b] = (agg >= agg.topk(k).values[-1]).expand_as(keep[b])
        return keep

    def attention(self, i):
        def hook(_module, _args, out):
            if self.specs is None:
                return out
            off = [b for b, (kind, value) in enumerate(self.specs) if kind == 'noattn' and value == i]
            if not off:
                return out
            out = out.clone()
            out[off] = 0
            return out
        return hook


def variant_specs(layers):
    specs = [('control', 0)]
    specs += [('gate', f) for f in KEEP] + [('oracle', f) for f in KEEP] + [('static', f) for f in (0.5,)]
    specs += [('noffn', i) for i in range(layers)] + [('noattn', i) for i in range(layers)]
    return specs


def label(kind, value):
    return kind if kind == 'control' else f'{kind}@{value:g}' if kind in ('gate', 'oracle', 'static') else f'{kind} {value}'


@torch.no_grad()
def block_states(draft, target, features, root, batch):
    """Final drafter states of the 12 masked slots, [batch, 12, hidden]; the same call as tools' native_logits."""
    ids = torch.tensor([[root] + [draft.mask_token_id]*HORIZON], device=target.device)
    positions = torch.arange(features.shape[1] + HORIZON + 1, device=target.device)[None]
    noise = target.get_input_embeddings()(ids)
    hidden = draft(target_hidden=features.expand(batch, -1, -1), noise_embedding=noise.expand(batch, -1, -1),
                   position_ids=positions.expand(batch, -1), use_cache=False)
    return hidden[:, 1:]


def replay_rounds(tokens, lists, rows):
    """lists[offset] = (ids, log-probs) per slot.  Rounds needed with a `rows`-row DDTree (rows=0: the best chain)."""
    offset, rounds = 0, 0
    while offset < len(tokens):
        ids, lp = lists[offset]
        if rows:
            tree = best_tree(ids, lp, rows - 1)
        else:
            tree = {tuple(slot[0] for slot in ids[:d + 1]): 0 for d in range(len(ids))}
        offset += accepted(tree, tokens[offset + 1:])
        rounds += 1
    return rounds


def top_directions(gram, count):
    values, vectors = torch.linalg.eigh(gram)
    return vectors[:, values.argsort(descending=True)[:count]].float()


@torch.no_grad()
def fit(target, draft, thin, save):
    """Static neuron ranking and the input-side basis for the head preview, from the eight fit prompts."""
    hidden = target.config.hidden_size
    seen = torch.zeros(hidden, hidden, dtype=torch.float64, device='cuda')
    thin.collect = torch.zeros(len(thin.mlps), thin.neurons, device='cuda')
    states_seen = 0
    for rec in records(FIT):
        features = rec['features'].cuda()
        for offset in range(0, len(rec['tokens']), 4):
            states = block_states(draft, target, features[:, :len(rec['prompt_ids']) + offset], rec['tokens'][offset], 1)[0]
            seen += states.double().T @ states.double()
            states_seen += len(states)
        print('fit', rec['question_id'], flush=True)
    static, thin.collect = thin.collect, None
    weight = target.lm_head.weight
    gram = torch.zeros(hidden, hidden, dtype=torch.float64, device='cuda')
    for start in range(0, weight.shape[0], 16384):
        part = weight[start:start + 16384].double()
        gram += part.T @ part
    bases = {'weights': top_directions(gram, max(PREVIEW_RANKS)), 'inputs': top_directions(seen, max(PREVIEW_RANKS))}
    torch.save({'static': static.cpu(), 'bases': {k: v.cpu() for k, v in bases.items()}}, FOLDER + '/static.pt')
    save('fit', {'questions': FIT, 'states': states_seen, 'drafter_layers': len(thin.mlps), 'ffn_neurons': thin.neurons})
    return static, bases


@torch.no_grad()
def one_prompt(target, draft, thin, rec, specs, previews, saved):
    tokens, prompt = rec['tokens'], rec['prompt_ids']
    features = rec['features'].cuda()
    names = [label(*s) for s in specs]
    lists = {name: [] for name in names}
    preview_names = [f'preview {kind}/{rank}/{top}' for kind in previews for rank in PREVIEW_RANKS for top in PREVIEW_TOPS]
    lists.update({name: [] for name in preview_names})
    recall = {name: [0, 0, 0, 0] for name in preview_names}       # exact top-1 kept, exact top-10 kept, of, reference kept
    reference_seen = 0
    control_match = control_slots = 0
    for offset in range(len(tokens)):
        thin.specs = specs
        states = block_states(draft, target, features[:, :len(prompt) + offset], tokens[offset], len(specs))
        thin.specs = None
        logits = target.lm_head(states)                               # [variants, 12, vocabulary]
        for b, name in enumerate(names):
            ids, lp, _ = topk_with_argmax_first(logits[b], 32)
            lists[name].append((ids.tolist(), lp.tolist()))
        if saved is not None:                                         # the control must reproduce the archived lists
            mine = lists['control'][-1][0]
            theirs = saved['ids'][offset].tolist()
            control_slots += len(mine)
            control_match += sum(a[0] == b[0] for a, b in zip(mine, theirs))
        exact = logits[0].float()
        logp = exact.log_softmax(-1)
        top10 = exact.topk(10, -1).indices
        truth = tokens[offset + 1:offset + 1 + HORIZON]
        head_in = states[0].float()
        for kind, (basis, projected) in previews.items():
            coords = head_in @ basis
            for rank in PREVIEW_RANKS:
                approx = coords[:, :rank] @ projected[:, :rank].T
                for top in PREVIEW_TOPS:
                    name = f'preview {kind}/{rank}/{top}'
                    kept = torch.zeros_like(exact, dtype=torch.bool).scatter_(1, approx.topk(top, -1).indices, True)
                    masked = logp.masked_fill(~kept, float('-inf'))
                    ids, lp, _ = topk_with_argmax_first(masked, 32)
                    lists[name].append((ids.tolist(), lp.tolist()))
                    hit = kept.gather(1, top10)
                    r = recall[name]
                    r[0] += int(hit[:, 0].sum())
                    r[1] += int(hit.sum())
                    r[2] += len(hit)
                    r[3] += sum(bool(kept[d, t]) for d, t in enumerate(truth))
                del approx
        reference_seen += len(truth)
    out = {'question_id': rec['question_id'], 'answer_tokens': len(tokens), 'prompt_ids': prompt,
           'control_top1_matches_archive': [control_match, control_slots], 'rounds': {}, 'preview_recall': {}}
    for name, per_offset in lists.items():
        out['rounds'][name] = {str(rows): replay_rounds(tokens, per_offset, rows) for rows in (0, 24, 64)}
    for name, (one, ten, slots, ref) in recall.items():
        out['preview_recall'][name] = {'exact_top1_kept': one, 'exact_top10_kept': ten, 'slots': slots,
                                       'reference_kept': ref, 'reference_slots': reference_seen}
    return out


@torch.no_grad()
def combo_prompt(target, draft, thin, rec, previews):
    """The two survivors together: half the drafter's FFN neurons (gate-chosen) AND a previewed head."""
    tokens, prompt = rec['tokens'], rec['prompt_ids']
    features = rec['features'].cuda()
    specs = [('control', 0), ('gate', 0.5)]
    basis, projected = previews['inputs']
    arms = {'control': [], 'gate@0.5': [], 'preview inputs/512/1024': [], 'gate@0.5 + preview inputs/512/1024': [],
            'preview inputs/256/1024': [], 'gate@0.5 + preview inputs/256/1024': []}
    union_rows = {512: 0, 256: 0}
    for offset in range(len(tokens)):
        thin.specs = specs
        states = block_states(draft, target, features[:, :len(prompt) + offset], tokens[offset], len(specs))
        thin.specs = None
        logits = target.lm_head(states)
        for b, name in enumerate(('control', 'gate@0.5')):
            ids, lp, _ = topk_with_argmax_first(logits[b], 32)
            arms[name].append((ids.tolist(), lp.tolist()))
            logp = logits[b].float().log_softmax(-1)
            coords = states[b].float() @ basis
            for rank in (512, 256):
                approx = coords[:, :rank] @ projected[:, :rank].T
                top = approx.topk(1024, -1).indices
                kept = torch.zeros_like(logp, dtype=torch.bool).scatter_(1, top, True)
                ids, lp, _ = topk_with_argmax_first(logp.masked_fill(~kept, float('-inf')), 32)
                arms[('gate@0.5 + ' if b else '') + f'preview inputs/{rank}/1024'].append((ids.tolist(), lp.tolist()))
                if b == 0:
                    union_rows[rank] += int(kept.any(0).sum())            # distinct head rows the 12 slots need exactly
                del approx
    return {'question_id': rec['question_id'], 'answer_tokens': len(tokens),
            'rounds': {name: {str(rows): replay_rounds(tokens, per_offset, rows) for rows in (0, 24, 64)} for name, per_offset in arms.items()},
            'mean_exact_head_rows': {str(rank): total/len(tokens) for rank, total in union_rows.items()}}


def run_combo(save, have, questions):
    target, draft, _tokenizer, _quant, _original = setup()
    thin = ThinDraft(draft)
    saved = torch.load(FOLDER + '/static.pt', weights_only=True)
    thin.static = saved['static'].cuda()
    head = target.lm_head.weight.float()
    previews = {name: (basis.cuda(), head @ basis.cuda()) for name, basis in saved['bases'].items()}
    for rec in records([q for q in questions if not have(f'combo_q{q}')]):
        result = combo_prompt(target, draft, thin, rec, previews)
        save(f'combo_q{rec["question_id"]}', result)
        r = result['rounds']
        print('combo', rec['question_id'], 'control', r['control']['24'], 'both', r['gate@0.5 + preview inputs/512/1024']['24'],
              'exact head rows', result['mean_exact_head_rows'], flush=True)


def run(save, have, questions):
    target, draft, _tokenizer, _quant, _original = setup()
    thin = ThinDraft(draft)
    if have('fit'):
        saved = torch.load(FOLDER + '/static.pt', weights_only=True)
        static, bases = saved['static'].cuda(), {k: v.cuda() for k, v in saved['bases'].items()}
    else:
        static, bases = fit(target, draft, thin, save)
    thin.static = static
    head = target.lm_head.weight.float()
    previews = {name: (basis, head @ basis) for name, basis in bases.items()}
    specs = variant_specs(len(thin.mlps))
    from common import archive
    archived = archive()
    for rec in records([q for q in questions if not have(f'q{q}')]):
        q = rec['question_id']
        saved = archived[q]['h12'] if archived[q]['tokens'] == rec['tokens'] else None
        result = one_prompt(target, draft, thin, rec, specs, previews, saved)
        save(f'q{q}', result)
        r = result['rounds']
        print('prompt', q, result['answer_tokens'], 'control', r['control']['24'], 'gate@0.5', r['gate@0.5']['24'],
              'archive top-1', result['control_top1_matches_archive'], flush=True)
