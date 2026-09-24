"""Measure durable effects of precision pulses through actual draft KV state.

Teacher-forced cached decoding with real mixed histories, never trace splicing.
Activation precision changes; cache STORAGE remains FP32. A cache-reset control
tests whether post-pulse differences are mediated by KV, not a policy label.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from transformers import AutoModelForCausalLM
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
from tools.research_layer_precision_probe import quant


def refine_cache(model, cache, stash, positions, policy):
    """Reproject accepted KV from recorded *draft* inputs, without trunk replay.

    This creates a new approximate draft state, NOT a canonical A8 model cache.
    The target is never modified. Activation capture includes only one shared
    pre-quantization QKV input per layer/token. CPU capture is FP32 here.
    """
    macs = 0
    weight_elements = 0
    for layer, inputs in stash.items():
        if policy == 'late_layer4' and layer != 4:
            continue
        hidden = torch.cat(inputs, dim=1)
        attn = model.model.layers[layer].self_attn
        source = quant(hidden, 8)
        cos, sin = model.model.rotary_emb(hidden, positions[None])
        for role in ('k', 'v'):
            if policy == 'late_k8' and role == 'v' or policy == 'late_v8' and role == 'k':
                continue
            projection = getattr(attn, role+'_proj')
            result = torch.nn.functional.linear(source, projection.weight, projection.bias)
            result = result.reshape(1, len(positions), -1, attn.head_dim).transpose(1, 2)
            if role == 'k':
                result, _ = apply_rotary_pos_emb(result, result, cos, sin)
            dest = getattr(cache.layers[layer], 'keys' if role == 'k' else 'values')
            dest[:, :, positions] = result
            macs += hidden.numel()*projection.out_features
            weight_elements += projection.weight.numel()
    return macs, weight_elements


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT/'voyager_out/research_novelty_20260923/precision_memory.json')
    ap.add_argument('--steps', type=int, default=64)
    ap.add_argument('--pulse', type=int, default=8)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--late', action='store_true', help='test commit-time projection replay')
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(230923)
    start = time.monotonic()
    writing = ROOT/'run_logs/standard_sd_search_20260907/results/jack160_mxnf4_int6_kivi_turns10/agreement.json'
    mixed = next((ROOT/'run_logs/standard_sd_search_20260908/diverse5').rglob('jack160_mxnf4_int6_kivi_turns10_diverse5/agreement.json'))
    records = []
    for path, domain in [(writing, 'writing'), (mixed, 'mixed')]:
        for r in json.loads(path.read_text())['records']:
            if r['turn_index'] == 1:
                records.append((r, 'train' if domain == 'writing' and r['question_id'] <= 83 else domain+'_eval'))
    if args.quick:
        records = records[:1]
    model = AutoModelForCausalLM.from_pretrained('JackFram/llama-160m', local_files_only=True,
                        dtype=torch.float32, attn_implementation='eager').eval()
    state = dict(mode='a4', upgraded_macs=0, upgraded_input_elements=0, capture=False, stash={})
    hooks = []
    with torch.no_grad():
        for name, module in model.named_modules():
            if not isinstance(module, torch.nn.Linear):
                continue
            module.weight.copy_(quant(module.weight, 4))
            layer = int(name.split('.')[2]) if name.startswith('model.layers.') else -1
            op = name.split('.')[-1]
            def hook(module, inp, layer=layer, op=op):
                if state['capture'] and op == 'k_proj':
                    state['stash'].setdefault(layer, []).append(inp[0].detach().clone())
                mode = state['mode']
                upgrade = layer >= 0 and (mode == 'all8' or (mode == 'kv8' and op in ('k_proj','v_proj'))
                    or (mode == 'qo8' and op in ('q_proj','o_proj')) or (mode == 'layer4' and layer == 4))
                if upgrade:
                    state['upgraded_macs'] += inp[0].numel()*module.out_features
                    state['upgraded_input_elements'] += inp[0].numel()
                return (quant(inp[0], 8 if layer == -1 or upgrade else 4),)+inp[1:]
            hooks.append(module.register_forward_pre_hook(hook))
    policies = ['a4', 'pulse_all8', 'pulse_kv8', 'pulse_qo8', 'pulse_layer4',
                'pulse_all8_reset', 'all8_low_history', 'all8_high_history']
    if args.late:
        policies = ['a4', 'late_kv8', 'late_k8', 'late_v8', 'late_layer4', 'late_kv8_reset']
    results = []
    with torch.inference_mode():
        for record, split in records:
            target = record['target_tokens']
            history = record['prompt_ids'] + target[:24]
            state['mode'] = 'a4'
            low_cache = model(torch.tensor([history]), use_cache=True).past_key_values
            state['mode'] = 'all8'
            high_cache = model(torch.tensor([history]), use_cache=True).past_key_values
            base_boundary = None
            base_predictions = None
            row = dict(question_id=record['question_id'], split=split,
                       target=target[25:25+args.steps], history_tokens=len(history), policies={})
            for policy in policies:
                cache = copy.deepcopy(high_cache if policy == 'all8_high_history' else low_cache)
                state['upgraded_macs'] = state['upgraded_input_elements'] = 0
                state['stash'] = {}
                replayed_macs, replayed_weights, captured_bytes = 0, 0, 0
                pred, nll, differences = [], [], []
                boundary_distance = None
                for i in range(args.steps):
                    state['capture'] = policy.startswith('late_') and i < args.pulse
                    if policy.startswith('late_') and i == args.pulse:
                        positions = torch.arange(len(history), len(history)+args.pulse)
                        replayed_macs, replayed_weights = refine_cache(model, cache, state['stash'], positions, policy.removesuffix('_reset'))
                        captured_bytes = sum(t.numel()*t.element_size() for tensors in state['stash'].values() for t in tensors)
                        boundary_distance = sum(float((a.keys-b.keys).square().sum() +
                            (a.values-b.values).square().sum()) for a,b in zip(cache.layers, base_boundary.layers))
                        state['stash'] = {}
                        if policy.endswith('_reset'):
                            cache = copy.deepcopy(base_boundary)
                    if policy == 'pulse_all8_reset' and i == args.pulse:
                        cache = copy.deepcopy(base_boundary)
                    if policy.startswith('all8_'):
                        state['mode'] = 'all8'
                    elif policy.startswith('pulse_') and i < args.pulse:
                        state['mode'] = policy.removeprefix('pulse_').removesuffix('_reset')
                    else:
                        state['mode'] = 'a4'
                    out = model(torch.tensor([[target[24+i]]]), past_key_values=cache, use_cache=True)
                    cache = out.past_key_values
                    logits = out.logits[0, -1].float()
                    pred.append(int(logits.argmax()))
                    nll.append(float(-logits.log_softmax(-1)[target[25+i]]))
                    if i == args.pulse-1:
                        if policy == 'a4':
                            base_boundary = copy.deepcopy(cache)
                        boundary_distance = sum(float((a.keys-b.keys).square().sum() +
                            (a.values-b.values).square().sum()) for a,b in zip(cache.layers, base_boundary.layers))
                if policy == 'a4':
                    base_predictions = pred
                elif policy.endswith('_reset'):
                    assert pred[args.pulse:] == base_predictions[args.pulse:], 'cache reset must erase pulse history'
                row['policies'][policy] = dict(prediction=pred, nll=nll,
                    match=[p == t for p,t in zip(pred, row['target'])],
                    upgraded_macs=state['upgraded_macs'], upgraded_input_elements=state['upgraded_input_elements'],
                    replayed_macs=replayed_macs, replayed_weight_elements=replayed_weights, captured_bytes=captured_bytes,
                    cache_boundary_squared_difference=boundary_distance)
            results.append(row)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(dict(model='JackFram/llama-160m',revision=model.config._commit_hash,
                format='W4 decoder/head; A4 baseline, A8 selected linear inputs; block32 symmetric upward power-of-two scales; FP32 attention and KV storage; lm_head input always A8',
                scope='real cached teacher-forced decoding; pulse changes computation that produces KV, not stored bit width; no actual SD or accelerator timing',
                pulse_steps=args.pulse, total_steps=args.steps, initial_target_history=24,
                note='all8_high_history prefill cost excluded from upgraded_macs; never compare its total deployment cost using these counts',
                rows=results, elapsed_seconds=time.monotonic()-start,
                sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (writing,mixed)}), indent=2)+'\n')
            base = row['policies']['a4']['match']
            print(record['question_id'],split,{p:sum(r['match'][args.pulse:])-sum(base[args.pulse:]) for p,r in row['policies'].items()},flush=True)
    for hook in hooks:
        hook.remove()


if __name__ == '__main__':
    main()
