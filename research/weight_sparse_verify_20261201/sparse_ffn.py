"""What does each token's decision lose when only part of every FFN is streamed?  (cards H13 and H15)

Runs on a GPU inside Modal (see modal_run.py).  Raw forward passes only.  For each prompt:

  1. sequential pass  the full quantized target re-decodes its saved answer one token at a time (teacher
                      forced), which gives the exact state, the reference logits, and per-neuron statistics;
  2. packing probes   the same single step repeated in a batch of 1 and of 32 identical rows: separates the
                      effect of batch shape from the effect of other tokens sharing a quantization block;
  3. window pass      12-token windows restart from the exact state; a batch holds a full-model control and
                      every thinned variant, so each comparison is paired and has the same batch shape;
  4. whole pass       the whole answer is run thin after an exact prompt (the never-re-checked case);
  5. BF16 yardstick   the unquantized target on the same tokens;
  6. head preview     where the target's chosen token ranks under a low-rank preview of the output head.

Logits are recomputed in float32 from the output head's quantized input, so near-ties are not rounded to
bfloat16 steps of 0.125.  The archive check alone uses the model's own bfloat16 logits, as the archive did.

A "variant" keeps a fraction of each layer's FFN neurons (rows of gate/up, columns of down), chosen by a rule:

  oracle      per token, by the true size of each neuron's contribution (needs the full FFN: a ceiling)
  gate_tok    per token, from the gate activation only (the gate projection is streamed in full)
  lr_u        per token, gate in full and the up projection previewed through 256 input directions
  lr_gu       per token, both gate and up previewed through 256 input directions
  gate_win    one set for the whole window, from the window's gate activations
  prefix_all  one set fixed before the window, from every earlier token's exact activations
  prompt      the same from the prompt only (never updated)
  static      a fixed set ranked on other prompts (the non-contextual control)
  *_blk       the same rule choosing whole blocks of 64 adjacent neurons
  skipffn     whole FFNs removed in the k layers whose removal hurt least on the fit prompts
  skipattn    the attention output zeroed in k layers (the cache entries are still produced: optimistic)
"""
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM

from common import prefix_view
from depth import ids_tensor, records, setup
from gpu_pilot import LLAMA

FIT = [81, 91, 101, 111, 121, 131, 141, 151]
VALID = [q for q in range(81, 161) if q % 10 == 5]
TEST = [q for q in range(81, 161) if q % 10 in (0, 2, 6)]        # 24 of the 40 test prompts: three per category
CHUNK, STRIDE = 12, 6
KEEPS = (0.25, 0.5, 0.75)
ZERO_KINDS = {'resid_attn': 'q_proj', 'attn_out': 'o_proj', 'resid_mlp': 'gate_proj', 'ffn_hidden': 'down_proj'}
WINDOWS = (1, 4, 12, 24)
PREVIEW_RANKS = (64, 128, 256, 512)
SELECTOR_RANK = 256
PROBE_BATCH = 32
FOLDER = '/results/weight_sparse_verify_20261201/target_v2'
PER_TOKEN = ('oracle', 'gate_tok', 'gate_win', 'lr_u', 'lr_gu', 'oracle_win', 'lr_u_win')
GROUPS = (1, 2, 4, 8, 12)                                   # rows sharing one stream, for the union of per-token sets


def name_of(kind, value):
    return kind if kind == 'full' else f'{kind}@{value:g}'


def window_specs():
    specs = [('full', 0)]
    specs += [('oracle', f) for f in (0.125, 0.25, 0.5, 0.75, 0.9, 0.99)]
    specs += [('gate_tok', f) for f in (0.25, 0.5, 0.75, 0.875)]
    specs += [('lr_u', f) for f in KEEPS] + [('lr_gu', f) for f in KEEPS]
    specs += [('gate_win', f) for f in (0.5, 0.75)]
    specs += [('prefix_all', f) for f in KEEPS]
    specs += [('prompt', f) for f in (0.5, 0.75)] + [('static', f) for f in (0.5, 0.75)] + [('prefix_all_blk', 0.5)]
    specs += [('skipffn', k) for k in (1, 2, 4, 8)]
    specs += [('skipattn', k) for k in (2, 4, 8, 16)]
    return specs


def whole_specs():
    specs = [('full', 0)]
    specs += [('oracle', f) for f in (0.25, 0.5, 0.75, 0.9)]
    specs += [('gate_tok', f) for f in (0.5, 0.75, 0.875)]
    specs += [('lr_u', f) for f in (0.5, 0.75)] + [('lr_gu', f) for f in (0.5, 0.75)]
    specs += [('prompt', 0.5), ('static', 0.5)]
    specs += [('skipffn', k) for k in (1, 2, 4)]
    specs += [('skipattn', k) for k in (2, 4, 8)]
    return specs


class Plan:
    """Which neurons each batch row keeps, in a form the patched FFNs can apply quickly."""

    def __init__(self, specs, neurons, layers, ffn_rank=None, attn_rank=None, device='cuda'):
        self.specs = specs
        self.names = [name_of(*s) for s in specs]
        self.token_groups, self.fixed_rows = {}, {}
        self.ffn_off = torch.zeros(len(specs), layers, dtype=torch.bool, device=device)
        self.attn_scale = torch.ones(len(specs), layers, device=device)
        for b, (kind, value) in enumerate(specs):
            if kind in PER_TOKEN:
                self.token_groups.setdefault((kind, max(1, round(value*neurons))), []).append(b)
            elif kind == 'skipffn':
                self.ffn_off[b, ffn_rank[:value]] = True
            elif kind == 'skipattn':
                self.attn_scale[b, attn_rank[:value]] = 0
            elif kind != 'full':
                self.fixed_rows[b] = (kind, value)
        self.token_groups = {key: torch.tensor(rows, device=device) for key, rows in self.token_groups.items()}
        self.any_attn = bool((self.attn_scale != 1).any())
        self.any_ffn = bool(self.ffn_off.any())


class Thin:
    """Patches every FFN of the target once; `plan`, `record` and `thin_from` steer each forward."""

    def __init__(self, target):
        self.layers = target.model.layers
        self.neurons = self.layers[0].mlp.gate_proj.out_features
        self.down_norm = [l.mlp.down_proj.weight.float().norm(dim=0) for l in self.layers]
        # A neuron's gate activation is all a gate-first rule sees; static norms stand in for the rest.
        self.gate_scale = [l.mlp.up_proj.weight.float().norm(dim=1)*d for l, d in zip(self.layers, self.down_norm)]
        self.plan = None           # None = the unchanged model
        self.record = None         # dict of per-layer lists while recording (batch of one)
        self.inputs_seen = None    # per-layer [hidden, hidden] sums of FFN inputs, only while fitting
        self.count_from = 0        # FFN-input rows before this are left out of inputs_seen (the prompt)
        self.thin_from = 0         # sequence positions before this stay full (the exact prompt)
        self.fixed = {}            # (kind, keep) -> [layers, neurons] bool
        self.selector = None       # per layer (directions, gate rows in them, up rows in them)
        self.union = None          # {(kind, neurons kept): [sum of union shares per group size, count]} while measuring
        for i, layer in enumerate(self.layers):
            layer.mlp.forward = self.ffn(i, layer.mlp)
            layer.self_attn.o_proj.register_forward_hook(self.attention(i))
            for kind, module in ZERO_KINDS.items():
                owner = layer.mlp if module in ('gate_proj', 'down_proj') else layer.self_attn
                # Registered after the quantizing pre-hook, so this hook sees the quantized input.
                getattr(owner, module).register_forward_pre_hook(self.zeros(kind, i))

    def ffn(self, i, mlp):
        def forward(x):
            g = mlp.gate_proj(x)
            h = F.silu(g)*mlp.up_proj(x)
            if self.inputs_seen is not None:
                rows = x[0, self.count_from:].double()
                self.inputs_seen[i] += rows.T @ rows
            if self.record is not None:
                c = h[0].float().abs()*self.down_norm[i]
                self.record['rel2'][i].append((c/c.norm(dim=-1, keepdim=True).clamp_min(1e-9)).square())
            if self.plan is not None:
                h = h*self.keep(i, x, g, h)
            return mlp.down_proj(h)
        return forward

    def keep(self, i, x, g, h):
        plan = self.plan
        keep = torch.ones(h.shape, dtype=torch.bool, device=h.device)
        for (kind, k), rows in plan.token_groups.items():
            if kind in ('oracle', 'oracle_win'):
                score = h[rows].float().abs()*self.down_norm[i]
            elif kind in ('gate_tok', 'gate_win'):
                score = F.silu(g[rows].float()).abs()*self.gate_scale[i]
            else:
                basis, gate_rows, up_rows = self.selector[i]
                coords = x[rows].float() @ basis                             # [rows, tokens, rank]
                gate = coords @ gate_rows.T if kind == 'lr_gu' else g[rows].float()
                score = (F.silu(gate)*(coords @ up_rows.T)).abs()*self.down_norm[i]
            if kind.endswith('_win'):                                        # one set for every row of the pass
                live = score[:, self.thin_from:]
                agg = (live/live.norm(dim=-1, keepdim=True).clamp_min(1e-9)).square().sum(1)
                keep[rows] = (agg >= agg.topk(k, dim=-1).values[:, -1:])[:, None, :]
            else:
                mine = score >= score.topk(k, dim=-1).values[..., -1:]
                keep[rows] = mine
                if self.union is not None and mine.shape[1] == max(GROUPS):  # full windows only
                    entry = self.union.setdefault((kind, k), [torch.zeros(len(GROUPS), device=h.device), 0])
                    for slot, size in enumerate(GROUPS):
                        usable = (mine.shape[1]//size)*size
                        grouped = mine[0, :usable].view(-1, size, mine.shape[-1]).any(1)      # the first row of the group is enough: rows are copies
                        entry[0][slot] += grouped.float().mean()
                    entry[1] += 1
        for b, key in plan.fixed_rows.items():
            keep[b] = self.fixed[key][i][None, :]
        if plan.any_ffn:
            keep[plan.ffn_off[:, i]] = False
        if self.thin_from:
            keep[:, :self.thin_from] = True
        return keep

    def attention(self, i):
        def hook(_module, _args, out):
            plan = self.plan
            if plan is None or not plan.any_attn:
                return out
            scale = plan.attn_scale[:, i].to(out.dtype)[:, None, None].expand(-1, out.shape[1], 1).clone()
            if self.thin_from:
                scale[:, :self.thin_from] = 1
            return out*scale
        return hook

    def zeros(self, kind, i):
        def hook(_module, args):
            if self.record is not None:
                self.record[kind][i].append(args[0][0] == 0)
        return hook

    def start_record(self):
        self.record = {key: [[] for _ in self.layers] for key in ('rel2', *ZERO_KINDS)}

    def stop_record(self):
        out = {key: [torch.cat(rows) for rows in per_layer] for key, per_layer in self.record.items()}
        self.record = None
        return out

    def set_fixed(self, stats):
        """stats: {rule: [layers, neurons] float}.  Builds the masks for every keep fraction in use."""
        self.fixed = {}
        for rule, stat in stats.items():
            for f in KEEPS:
                thr = stat.topk(max(1, round(f*self.neurons)), dim=-1).values[:, -1:]
                self.fixed[(rule, f)] = stat >= thr
        if 'prefix_all' in stats:
            blocks = stats['prefix_all'].view(len(self.layers), -1, 64).sum(-1)
            for f in KEEPS:
                thr = blocks.topk(max(1, round(f*blocks.shape[1])), dim=-1).values[:, -1:]
                self.fixed[('prefix_all_blk', f)] = (blocks >= thr).repeat_interleave(64, dim=1)

    def set_selector(self, bases):
        """bases: [layers, hidden, rank].  Precomputes each layer's gate and up rows in those directions."""
        self.selector = []
        for layer, basis in zip(self.layers, bases):
            basis = basis.float()
            self.selector.append((basis, layer.mlp.gate_proj.weight.float() @ basis, layer.mlp.up_proj.weight.float() @ basis))


class HeadTap:
    """Captures the output head's input (after its quantizing pre-hook) while `rows` is a list."""

    def __init__(self, head):
        self.rows = None
        head.register_forward_pre_hook(self.hook)

    def hook(self, _module, args):
        if self.rows is not None:
            self.rows.append(args[0].detach())

    def take(self):
        rows, self.rows = self.rows, None
        return rows


def top_directions(gram, count):
    """The `count` leading eigenvectors of a symmetric matrix, strongest first."""
    values, vectors = torch.linalg.eigh(gram)
    return vectors[:, values.argsort(descending=True)[:count]].float()


def kl(ref_logp, logp):
    return (ref_logp.exp()*(ref_logp - logp)).sum(-1)


def bits(flags):
    return ''.join('1' if x else '0' for x in flags)


def rounded(values, places=4):
    return [round(float(v), places) for v in values]


@torch.no_grad()
def fit(target, thin, tap, save):
    """From the eight fit prompts: the fixed neuron ranking, the order in which whole FFNs or attention outputs
    are removed, the input directions of every FFN (for the low-rank selectors), and two low-rank bases for
    previewing the output head (one from the head's weights, one from its inputs)."""
    count = len(thin.layers)
    hidden = target.config.hidden_size
    seen = torch.zeros(hidden, hidden, dtype=torch.float64, device='cuda')
    static = torch.zeros(count, thin.neurons, device='cuda')
    kl_ffn, kl_attn, positions = torch.zeros(count, device='cuda'), torch.zeros(count, device='cuda'), 0
    singles = ['full'] + [f'ffn {i}' for i in range(count)] + [f'attention {i}' for i in range(count)]
    thin.inputs_seen = [torch.zeros(hidden, hidden, dtype=torch.float64, device='cuda') for _ in range(count)]
    for rec in records(FIT):
        prompt, tokens = rec['prompt_ids'], rec['tokens']
        p, n = len(prompt), len(tokens)
        ids = ids_tensor(prompt + tokens[:-1])
        thin.plan, thin.thin_from, thin.count_from = None, 0, p
        thin.start_record()
        target(ids, use_cache=False, logits_to_keep=1)
        got = thin.stop_record()
        static += torch.stack([r[p:].sum(0) for r in got['rel2']])
        del got
        collected, thin.inputs_seen = thin.inputs_seen, None             # the batched forward below must not be counted
        plan = Plan([('full', 0)]*len(singles), thin.neurons, count)
        for i in range(count):
            plan.ffn_off[1 + i, i] = True
            plan.attn_scale[1 + count + i, i] = 0
        plan.any_attn = plan.any_ffn = True
        thin.plan, thin.thin_from = plan, p
        tap.rows = []
        logits = target(ids.expand(len(singles), -1), use_cache=False, logits_to_keep=n).logits
        states = tap.take()[0][0].double()                               # the control row's head inputs, [n, hidden]
        seen += states.T @ states
        ref = logits[0].float().log_softmax(-1)
        for i in range(count):
            kl_ffn[i] += kl(ref, logits[1 + i].float().log_softmax(-1)).sum()
            kl_attn[i] += kl(ref, logits[1 + count + i].float().log_softmax(-1)).sum()
        positions += n
        thin.plan, thin.inputs_seen = None, collected
        del logits
        print('fit', rec['question_id'], n, flush=True)
    collected, thin.inputs_seen = thin.inputs_seen, None
    selector = torch.stack([top_directions(gram, SELECTOR_RANK) for gram in collected])       # [layers, hidden, rank]
    kl_ffn, kl_attn = kl_ffn/positions, kl_attn/positions
    out = {'questions': FIT, 'positions': positions, 'kl_single_ffn_skip': rounded(kl_ffn), 'kl_single_attention_skip': rounded(kl_attn),
           'ffn_order': kl_ffn.argsort().tolist(), 'attention_order': kl_attn.argsort().tolist(), 'selector_rank': SELECTOR_RANK}
    weight = target.lm_head.weight
    gram = torch.zeros(hidden, hidden, dtype=torch.float64, device='cuda')
    for start in range(0, weight.shape[0], 16384):
        part = weight[start:start + 16384].double()
        gram += part.T @ part
    bases = {'weights': top_directions(gram, max(PREVIEW_RANKS)), 'inputs': top_directions(seen, max(PREVIEW_RANKS))}
    torch.save({'static': static.cpu(), 'bases': {k: v.cpu() for k, v in bases.items()}, 'selector': selector.half().cpu()},
               FOLDER + '/static.pt')                                    # before save(), which commits the volume
    save('fit', out)
    return static, bases, selector, out


def decisions(states, head):
    """Float32 logits from the head's (quantized) inputs: [..., hidden] -> [..., vocabulary]."""
    return states.float() @ head.T


@torch.no_grad()
def one_prompt(target, full_precision, thin, tap, head, rec, static, previews, order):
    prompt, tokens = rec['prompt_ids'], rec['tokens']
    p, n = len(prompt), len(tokens)
    count = len(thin.layers)
    truth = torch.tensor(tokens, device='cuda')

    # 1. sequential pass: exact state, reference logits, per-neuron statistics, exact zeros
    thin.plan, thin.thin_from = None, 0
    thin.start_record()
    tap.rows = []
    out = target(ids_tensor(prompt), use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    own = [int(out.logits[0, -1].argmax())]
    for j in range(1, n):
        out = target(ids_tensor([tokens[j - 1]]), past_key_values=cache, use_cache=True, logits_to_keep=1)
        own.append(int(out.logits[0, -1].argmax()))
    got = thin.stop_record()
    head_in = torch.cat([r.reshape(-1, r.shape[-1]) for r in tap.take()])     # [n, hidden]: one row per decision
    assert head_in.shape[0] == n
    seq = decisions(head_in, head)
    seq_logp = seq.log_softmax(-1)
    top = seq.topk(16, -1)
    result = {'question_id': rec['question_id'], 'prompt_tokens': p, 'answer_tokens': n,
              'sequential_matches_archive': sum(a == b for a, b in zip(own, tokens)),          # bfloat16 logits, as the archive
              'sequential_float_matches_archive': int((seq.argmax(-1) == truth).sum()),
              'archive': tokens, 'sequential_top_ids': top.indices.tolist(),
              'sequential_top_logits': [rounded(r, 3) for r in top.values]}

    cum = [r.cumsum(0) for r in got['rel2']]                       # [p+n-1, neurons] per layer
    zeros = {}
    for kind in ZERO_KINDS:
        per_window = {}
        for w in WINDOWS:
            fracs = []
            for mask in got[kind]:
                live = mask[p:]                                    # the answer tokens' rows
                usable = (len(live)//w)*w
                fracs.append(round(float(live[:usable].view(-1, w, live.shape[-1]).all(1).float().mean()), 4) if usable else None)
            per_window[str(w)] = fracs
        zeros[kind] = per_window
    result['exact_zero_share'] = zeros
    del got

    # 6. head preview: rank of the full head's winner when only `rank` directions of the head are used
    best = seq.argmax(-1, keepdim=True)
    preview_ranks = {}
    for name, (basis, projected) in previews.items():
        coords = head_in.float() @ basis                           # [n, max rank]
        preview_ranks[name] = {}
        for rank in PREVIEW_RANKS:
            approx = coords[:, :rank] @ projected[:, :rank].T      # [n, vocabulary]
            preview_ranks[name][str(rank)] = (approx > approx.gather(1, best)).sum(-1).tolist()
            del approx
    result['head_preview_rank_of_winner'] = preview_ranks

    # 2. packing probes: the same step again, alone and as 32 identical rows.  No other token shares a block.
    probes = {'positions': [], 'alone_matches': '', 'batched_matches': '', 'alone_max_logit_change': [], 'batched_max_logit_change': []}
    for j in range(1, n, 4):
        for batch, key in ((1, 'alone'), (PROBE_BATCH, 'batched')):
            tap.rows = []
            target(ids_tensor([tokens[j - 1]]).expand(batch, -1), past_key_values=prefix_view(cache, p + j - 1, batch),
                   use_cache=True, logits_to_keep=1)
            again = decisions(tap.take()[0][0, -1], head)
            probes[f'{key}_matches'] += '1' if int(again.argmax()) == int(seq[j].argmax()) else '0'
            probes[f'{key}_max_logit_change'].append(round(float((again - seq[j]).abs().max()), 4))
        probes['positions'].append(j)
    result['packing_probes'] = probes

    # 3. window pass
    specs = window_specs()
    plan = Plan(specs, thin.neurons, count, order['ffn_order'], order['attention_order'])
    chunks = []
    for s in range(0, n - 1, STRIDE):
        length = min(CHUNK, n - 1 - s)
        last = p + s - 1                                           # last row whose exact activations are known
        thin.set_fixed({'prefix_all': torch.stack([c[last] for c in cum]), 'prompt': torch.stack([c[p - 1] for c in cum]), 'static': static})
        thin.plan, thin.thin_from = plan, 0
        ids = ids_tensor(tokens[s:s + length]).expand(len(specs), -1)
        tap.rows = []
        target(ids, past_key_values=prefix_view(cache, p + s, len(specs)), use_cache=True)
        thin.plan = None
        logits = decisions(tap.take()[0], head)                    # [variants, length, vocabulary]
        logp = logits.log_softmax(-1)
        choice = logits.argmax(-1)
        want = truth[s + 1:s + 1 + length]
        pair = logits[0].topk(2, -1).values
        chunk = {'start': s, 'length': length, 'control': choice[0].tolist(),
                 'control_margin': rounded(pair[:, 0] - pair[:, 1], 3),
                 'control_matches_sequential': bits(choice[0] == want),
                 'control_matches_sequential_float': bits(choice[0] == seq[s + 1:s + 1 + length].argmax(-1)),
                 'kl_sequential_to_control': rounded(kl(seq_logp[s + 1:s + 1 + length], logp[0])),
                 'agree': {}, 'kl': {}, 'ratio': {}}
        peak = logp[0].max(-1).values
        for b, label in enumerate(plan.names[1:], 1):
            chunk['agree'][label] = bits(choice[b] == choice[0])
            chunk['kl'][label] = rounded(kl(logp[0], logp[b]))
            # How likely the full target finds the variant's choice, relative to its own choice (1 = the same token).
            chunk['ratio'][label] = rounded((logp[0].gather(1, choice[b][:, None])[:, 0] - peak).exp(), 3)
        chunks.append(chunk)
        del logits, logp
    result['variants'] = plan.names[1:]
    result['windows'] = chunks

    # 4. whole pass: exact prompt, thin answer, never re-checked
    specs = whole_specs()
    plan = Plan(specs, thin.neurons, count, order['ffn_order'], order['attention_order'])
    thin.set_fixed({'prompt': torch.stack([c[p - 1] for c in cum]), 'static': static})
    thin.plan, thin.thin_from = plan, p
    ids = ids_tensor(prompt + tokens[:-1])
    tap.rows = []
    target(ids.expand(len(specs), -1), use_cache=False, logits_to_keep=n)
    thin.plan = None
    states = tap.take()[0]                                         # [variants, n, hidden]
    control = decisions(states[0], head).log_softmax(-1)
    whole = {'control_matches_sequential': bits(control.argmax(-1) == truth),
             'kl_sequential_to_control': rounded(kl(seq_logp, control)), 'agree': {}, 'kl': {}, 'ratio': {}}
    peak = control.max(-1).values
    for b, label in enumerate(plan.names[1:], 1):
        logp = decisions(states[b], head).log_softmax(-1)
        pick = logp.argmax(-1)
        whole['agree'][label] = bits(pick == control.argmax(-1))
        whole['kl'][label] = rounded(kl(control, logp))
        whole['ratio'][label] = rounded((control.gather(1, pick[:, None])[:, 0] - peak).exp(), 3)
        del logp
    result['whole_variants'] = plan.names[1:]
    result['whole'] = whole
    del states

    # 5. the unquantized target on the same tokens: how far quantization itself moved the output
    logp = full_precision(ids, use_cache=False, logits_to_keep=n).logits[0].float().log_softmax(-1)
    result['bf16'] = {'matches_sequential': bits(logp.argmax(-1) == truth), 'kl_sequential_to_bf16': rounded(kl(seq_logp, logp)),
                      'kl_bf16_to_sequential': rounded(kl(logp, seq_logp))}
    del cum, cache
    return result


def union_specs():
    specs = [('full', 0)]
    for kind in ('oracle', 'gate_tok', 'lr_u'):
        specs += [(kind, f) for f in KEEPS]
    for kind in ('oracle_win', 'lr_u_win', 'gate_win'):
        specs += [(kind, f) for f in KEEPS]
    return specs


@torch.no_grad()
def union_prompt(target, thin, tap, head, rec):
    """Per-token sets against one shared set.  How large is the union of per-token sets over the rows of a pass,
    and what does a single shared set cost in agreement, for passes of 12 rows and of 4 rows?"""
    prompt, tokens = rec['prompt_ids'], rec['tokens']
    p, n = len(prompt), len(tokens)
    count = len(thin.layers)
    thin.plan, thin.thin_from = None, 0
    tap.rows = []
    out = target(ids_tensor(prompt), use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    for j in range(1, n):
        target(ids_tensor([tokens[j - 1]]), past_key_values=cache, use_cache=True, logits_to_keep=1)
    seq = decisions(torch.cat([r.reshape(-1, r.shape[-1]) for r in tap.take()]), head)
    seq_logp = seq.log_softmax(-1)
    specs = union_specs()
    plan = Plan(specs, thin.neurons, count)
    result = {'question_id': rec['question_id'], 'answer_tokens': n, 'variants': plan.names[1:], 'passes': {}}
    for rows_in_pass in (12, 4):
        thin.union = {} if rows_in_pass == 12 else None
        chunks = []
        for s in range(0, n - 1, rows_in_pass):
            length = min(rows_in_pass, n - 1 - s)
            thin.plan, thin.thin_from = plan, 0
            tap.rows = []
            target(ids_tensor(tokens[s:s + length]).expand(len(specs), -1), past_key_values=prefix_view(cache, p + s, len(specs)), use_cache=True)
            thin.plan = None
            logits = decisions(tap.take()[0], head)
            logp = logits.log_softmax(-1)
            choice = logits.argmax(-1)
            chunk = {'start': s, 'length': length, 'kl_sequential_to_control': rounded(kl(seq_logp[s + 1:s + 1 + length], logp[0])),
                     'control_matches_sequential_float': bits(choice[0] == seq[s + 1:s + 1 + length].argmax(-1)), 'agree': {}, 'kl': {}}
            for b, label in enumerate(plan.names[1:], 1):
                chunk['agree'][label] = bits(choice[b] == choice[0])
                chunk['kl'][label] = rounded(kl(logp[0], logp[b]))
            chunks.append(chunk)
            del logits, logp
        result['passes'][str(rows_in_pass)] = chunks
        if thin.union is not None:
            result['union_share'] = {name_of(kind, round(k/thin.neurons, 3)): {str(g): round(float(v), 5) for g, v in zip(GROUPS, total/(seen))}
                                     for (kind, k), (total, seen) in thin.union.items()}
            thin.union = None
    return result


def run_union(save, have, questions):
    target, _draft, _tokenizer, _quant, _original = setup()
    thin = Thin(target)
    tap = HeadTap(target.lm_head)
    saved = torch.load(FOLDER + '/static.pt', weights_only=True)             # written by the main phase
    thin.set_selector(saved['selector'].cuda())
    head = target.lm_head.weight.float()
    for rec in records([q for q in questions if not have(f'union_q{q}')]):
        result = union_prompt(target, thin, tap, head, rec)
        save(f'union_q{rec["question_id"]}', result)
        print('union', rec['question_id'], {k: v.get('12') for k, v in result['union_share'].items()}, flush=True)


def run(save, have, questions):
    target, _draft, _tokenizer, _quant, _original = setup()
    thin = Thin(target)
    tap = HeadTap(target.lm_head)
    if have('fit'):
        import json
        from pathlib import Path
        order = json.loads(Path(FOLDER + '/fit.json').read_text())
        saved = torch.load(FOLDER + '/static.pt', weights_only=True)
        static, bases, selector = saved['static'].cuda(), {k: v.cuda() for k, v in saved['bases'].items()}, saved['selector'].cuda()
    else:
        static, bases, selector, order = fit(target, thin, tap, save)
    thin.set_selector(selector)
    head = target.lm_head.weight.float()
    previews = {name: (basis, head @ basis) for name, basis in bases.items()}       # (directions, head rows in those directions)
    todo = [q for q in questions if not have(f'q{q}')]
    if not todo:
        return
    full_precision = AutoModelForCausalLM.from_pretrained(
        LLAMA.target, revision=LLAMA.target_revision, torch_dtype=torch.bfloat16, device_map='cuda',
        attn_implementation='sdpa').eval().requires_grad_(False)
    for rec in records(todo):
        result = one_prompt(target, full_precision, thin, tap, head, rec, static, previews, order)
        save(f'q{rec["question_id"]}', result)
        windows = result['windows']
        total = max(1, sum(w['length'] for w in windows))
        show = lambda name: round(sum(w['agree'][name].count('1') for w in windows)/total, 3)
        print('prompt', rec['question_id'], result['answer_tokens'], 'archive', result['sequential_matches_archive'],
              'windowed full target vs sequential', round(sum(w['control_matches_sequential'].count('1') for w in windows)/total, 3),
              'oracle@0.5', show('oracle@0.5'), 'lr_u@0.5', show('lr_u@0.5'), 'gate_tok@0.75', show('gate_tok@0.75'), flush=True)
