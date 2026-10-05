"""Bounded BF16 pilot: frozen Llama backbone, forecast-only LoRA and mask rows.

This measures clean-endpoint proposal agreement, an optimistic precursor to a
joint decoder. It does not model endpoint misses, quantify NF4 acceptance, or
claim that forecast KV can be committed. No target weights are trained.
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
from tools.eagle3_search import TARGET, TRAIN, HELDOUT, write_json


def packed_layout(verify_rows, endpoints, horizon, *, device, dtype):
    """Causal verification + independent bidirectional mask groups.

    Endpoint is a prefix LENGTH, not a token index. Each forecast group can
    see only its designated prefix and its own placeholders. In inference,
    cached committed prefix columns can be prepended as all-visible columns.
    """
    if verify_rows < 1 or horizon < 1 or not endpoints:
        raise ValueError('Empty layout')
    if any(e < 1 or e > verify_rows for e in endpoints):
        raise ValueError('Endpoint outside verification prefix')
    total = verify_rows + len(endpoints) * horizon
    visible = torch.zeros(total, total, dtype=torch.bool, device=device)
    visible[:verify_rows, :verify_rows] = torch.ones(verify_rows, verify_rows, device=device).tril().bool()
    positions = list(range(verify_rows))
    for group, endpoint in enumerate(endpoints):
        start = verify_rows + group * horizon
        visible[start:start+horizon, :endpoint] = True
        visible[start:start+horizon, start:start+horizon] = True
        positions.extend(range(endpoint, endpoint+horizon))
    mask = torch.zeros(total, total, dtype=dtype, device=device)
    mask.masked_fill_(~visible, torch.finfo(dtype).min)
    return mask[None, None], torch.tensor([positions], device=device)


class DraftLinear(nn.Module):
    """One base GEMM for every row, adapter GEMMs only for forecast rows."""
    def __init__(self, base, rank):
        super().__init__()
        self.base = base
        self.start = None
        self.down = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        self.up = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device, dtype=base.weight.dtype)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        y = self.base(x)
        if self.start is None or self.start == x.shape[-2]:
            return y
        extra = self.up(self.down(x[..., self.start:, :]))
        return torch.cat((y[..., :self.start, :], y[..., self.start:, :] + extra), dim=-2)


class SharedForecaster(nn.Module):
    def __init__(self, model, horizon=12, rank=8):
        super().__init__()
        if rank < 1 or horizon < 1:
            raise ValueError('Rank and horizon must be positive')
        self.model = model.eval().requires_grad_(False)
        self.horizon = horizon
        self.adapters = []
        for name, module in list(model.named_modules()):
            if isinstance(module, nn.Linear) and name.endswith(('q_proj', 'v_proj')):
                parent, child = name.rsplit('.', 1)
                adapter = DraftLinear(module, rank)
                setattr(model.get_submodule(parent), child, adapter)
                self.adapters.append(adapter)
        if not self.adapters:
            raise ValueError('Expected a Llama-style q_proj/v_proj backbone')
        embedding = model.get_input_embeddings().weight
        seed = embedding.detach().mean(0).repeat(horizon, 1)
        self.masks = nn.Parameter(seed + torch.randn_like(seed) * .01)

    def forward(self, ids, endpoints=None):
        verify_rows = ids.shape[1]
        endpoints = endpoints or [verify_rows]
        prefix = self.model.get_input_embeddings()(ids)
        masks = self.masks.repeat(len(endpoints), 1)[None]
        mask, positions = packed_layout(verify_rows, endpoints, self.horizon,
                                        device=ids.device, dtype=prefix.dtype)
        for adapter in self.adapters:
            adapter.start = verify_rows
        try:
            hidden = self.model.model(inputs_embeds=torch.cat((prefix, masks), dim=1),
                                      attention_mask=mask, position_ids=positions,
                                      use_cache=False, return_dict=True).last_hidden_state
            # Only forecast logits need the expensive vocabulary projection
            # in this training/acceptance probe. A joint verifier also needs
            # ordinary verification logits; its deployment cost remains open.
            return self.model.lm_head(hidden[:, verify_rows:]), hidden[:, :verify_rows]
        finally:
            for adapter in self.adapters:
                adapter.start = None


@torch.no_grad()
def evaluate(forecaster, references, ids, horizons):
    output = {}
    device = forecaster.masks.device
    for horizon in horizons:
        counts, turns, survival = [], [], [0] * horizon
        for qid in ids:
            record = references[str(qid)]
            tokens, prompt = record['tokens'], record['prompt_ids']
            offset, local = 0, []
            while offset < len(tokens):
                prefix = torch.tensor([prompt + tokens[:offset+1]], device=device)
                logits, _ = forecaster(prefix)
                draft = logits[0, :horizon].argmax(-1).tolist()
                accepted = 0
                for j, proposal in enumerate(draft):
                    if offset+1+j >= len(tokens) or proposal != tokens[offset+1+j]:
                        break
                    accepted += 1
                    survival[j] += 1
                offset += 1 + accepted
                local.append(1 + accepted)
            counts.extend(local)
            turns.append({'question_id': qid, 'tokens': len(tokens), 'rounds': len(local),
                          'tokens_per_round': len(tokens)/len(local)})
        output[str(horizon)] = {'tokens': sum(counts), 'rounds': len(counts),
                               'tokens_per_round': sum(counts)/len(counts),
                               'prefix_survival': [x/len(counts) for x in survival], 'turns': turns}
    return output


@torch.no_grad()
def jacobi_decode(model, prompt, maximum, horizon, stops=(128001, 128009)):
    """Persistent target-refined guesses; only the verified prefix retains KV.

    This is a simple single-chain Jacobi control, not a reproduction of the
    Lookahead paper's n-gram pool. Rejected suffix predictions may seed the
    next draft, but rejected suffix KV is always discarded.
    """
    if not prompt or maximum < 0 or horizon < 1:
        raise ValueError('Require a prompt, nonnegative output length, and positive horizon')
    if maximum == 0:
        return {'tokens': [], 'steps': []}
    device = model.get_input_embeddings().weight.device
    prefill = model.model(input_ids=torch.tensor([prompt], device=device), use_cache=True)
    cache = prefill.past_key_values
    pending = int(model.lm_head(prefill.last_hidden_state[:, -1:]).argmax(-1).item())
    guesses, emitted, rounds = [pending] * horizon, [], []
    while len(emitted) < maximum:
        block = [pending] + guesses[:min(horizon, maximum-len(emitted)-1)]
        hidden = model.model(input_ids=torch.tensor([block], device=device),
                             past_key_values=cache, use_cache=True)
        cache = hidden.past_key_values
        predictions = model.lm_head(hidden.last_hidden_state)[0].argmax(-1).tolist()
        accepted = 1
        while accepted < len(block) and block[accepted] == predictions[accepted-1]:
            accepted += 1
        for i, token in enumerate(block[:accepted]):
            if token in stops:
                accepted = i+1
                break
        emitted.extend(block[:accepted])
        cache.crop(len(prompt) + len(emitted))
        rounds.append({'nodes': len(block), 'appended': accepted})
        if emitted[-1] in stops:
            break
        pending = predictions[accepted-1]
        guesses = predictions[accepted:]
        guesses.extend([guesses[-1] if guesses else pending] * (horizon-len(guesses)))
    return {'tokens': emitted, 'steps': rounds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prompts', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=120)
    parser.add_argument('--max-tokens', type=int, default=96)
    parser.add_argument('--horizon', type=int, default=12)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--jacobi-only', action='store_true')
    args = parser.parse_args()
    from transformers import AutoModelForCausalLM
    torch.manual_seed(0)
    random.seed(0)
    torch.set_num_threads(2)
    started = time.monotonic()
    if not torch.cuda.is_available():
        raise RuntimeError('The 8B pilot requires CUDA; use the unit test for CPU structural checks')
    model = AutoModelForCausalLM.from_pretrained(TARGET, torch_dtype=torch.bfloat16,
              device_map='cuda', attn_implementation='eager').eval()
    prompt_data = json.loads(args.prompts.read_text())
    if args.jacobi_only:
        # The caller supplies references produced by this same BF16 backend.
        result = {'status': 'running', 'model': TARGET, 'precision': 'BF16',
                  'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  'reference_sha256': hashlib.sha256(args.prompts.read_bytes()).hexdigest(),
                  'method': 'persistent single-chain Jacobi, repeated-token initialization', 'candidates': []}
        for horizon in (8, 16, 32):
            records = []
            for qid in TRAIN + HELDOUT:
                ref = prompt_data[str(qid)]
                record = jacobi_decode(model, ref['prompt_ids'], len(ref['tokens']), horizon)
                record.update(question_id=qid, greedy_equal=record['tokens'] == ref['tokens'])
                records.append(record)
            result['candidates'].append({'horizon': horizon, 'records': records})
            write_json(args.output/'jacobi.json', result)
            print('JACOBI', horizon, sum(len(r['tokens']) for r in records)/sum(len(r['steps']) for r in records),
                  'equal', sum(r['greedy_equal'] for r in records), flush=True)
        result.update(status='complete', elapsed_seconds=time.monotonic()-started)
        write_json(args.output/'jacobi.json', result)
        return
    references = {}
    # Fresh references match this BF16 backend. Only prompt IDs are reused
    # from the quantized campaign; none of its labels enter this pilot.
    with torch.no_grad():
        for qid in TRAIN + HELDOUT:
            prompt = prompt_data[str(qid)]['prompt_ids']
            input_ids = torch.tensor([prompt], device='cuda')
            generated = model.generate(input_ids, attention_mask=torch.ones_like(input_ids),
                                       do_sample=False, max_new_tokens=args.max_tokens,
                                       pad_token_id=128009, eos_token_id=[128001, 128009])
            references[str(qid)] = {'prompt_ids': prompt, 'tokens': generated[0, len(prompt):].tolist()}
    write_json(args.output/'bf16_references.json', references)
    forecaster = SharedForecaster(model, args.horizon, args.rank)
    trainable = [p for p in forecaster.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=2e-3)
    train_samples = [(qid, offset) for qid in TRAIN
                     for offset in range(max(0, len(references[str(qid)]['tokens'])-args.horizon))]
    if not train_samples:
        raise ValueError('No full-horizon training examples')
    result = {'status': 'running', 'model': TARGET, 'precision': 'BF16, eager attention, floating KV',
              'seed': 0, 'steps': args.steps, 'horizon': args.horizon, 'rank': args.rank,
              'train_ids': list(TRAIN), 'heldout_ids': list(HELDOUT),
              'trainable_parameters': sum(p.numel() for p in trainable),
              'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'limitations': ['Tiny six-prompt clean-endpoint training pilot; no endpoint recovery training.',
                             'Acceptance assumes an available forecast at the correct endpoint.',
                             'No NF4, mixed-mask compiler cost, or end-to-end speed measurement.'],
              'losses': []}
    for step in range(args.steps):
        qid, offset = random.choice(train_samples)
        record = references[str(qid)]
        tokens = record['tokens']
        prefix = torch.tensor([record['prompt_ids'] + tokens[:offset+1]], device='cuda')
        labels = torch.tensor(tokens[offset+1:offset+1+args.horizon], device='cuda')
        logits, _ = forecaster(prefix)
        losses = F.cross_entropy(logits[0].float(), labels, reduction='none')
        weights = .9 ** torch.arange(args.horizon, device='cuda')
        loss = (losses * weights).sum() / weights.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        if step % 20 == 0 or step+1 == args.steps:
            result['losses'].append({'step': step+1, 'loss': float(loss.detach())})
            print('TRAIN', step+1, float(loss.detach()), flush=True)
            write_json(args.output/'forecast.json', result)
    # Evaluate the tuning split before the held-out split. Horizon selection
    # is based exclusively on tuning acceptance; no held-out retraining.
    horizons = sorted(set([min(4, args.horizon), min(8, args.horizon), args.horizon]))
    result['training'] = evaluate(forecaster, references, TRAIN, horizons)
    write_json(args.output/'forecast.json', result)
    selected = max(horizons, key=lambda h: result['training'][str(h)]['tokens_per_round'])
    result['selected_horizon'] = selected
    result['heldout'] = evaluate(forecaster, references, HELDOUT, [selected])
    write_json(args.output/'forecast.json', result)
    # Separate dependency isolation from batch-shape floating-point drift.
    # Perturb forecasting rows at an IDENTICAL packed shape; verification
    # must be bitwise unchanged. Also report unpadded causal comparison.
    with torch.no_grad():
        prefix = torch.tensor([references[str(TRAIN[0])]['prompt_ids'][:24]], device='cuda')
        expected = model(prefix, use_cache=False).logits
        _, hidden = forecaster(prefix, [3, 7, 12])
        actual = model.lm_head(hidden).float()
        saved_masks = forecaster.masks.clone()
        forecaster.masks.add_(1)
        _, changed_hidden = forecaster(prefix, [3, 7, 12])
        forecaster.masks.copy_(saved_masks)
        changed = model.lm_head(changed_hidden).float()
        result['verification_isolation'] = {
            'max_abs_logit_difference': float((actual-expected).abs().max()),
            'causal_vs_packed_argmax_equal': bool(torch.equal(actual.argmax(-1), expected.argmax(-1))),
            'causal_vs_packed_argmax_mismatches': int((actual.argmax(-1) != expected.argmax(-1)).sum()),
            'forecast_perturbation_bitwise_equal': bool(torch.equal(actual, changed)),
            'verify_rows': 24, 'forecast_rows': 3*args.horizon}
        write_json(args.output/'forecast.json', result)
        if not result['verification_isolation']['forecast_perturbation_bitwise_equal']:
            raise AssertionError('Forecast values influenced verification')
    result.update(status='complete', elapsed_seconds=time.monotonic()-started)
    write_json(args.output/'forecast.json', result)
    print('FORECAST', json.dumps(result['heldout']), flush=True)


if __name__ == '__main__':
    main()
