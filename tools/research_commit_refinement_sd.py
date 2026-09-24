"""Real greedy draft rollouts/rollback with commit-selective KV refinement.

Target verification is an oracle replay of a saved deterministic target path.
Draft wrong suffixes are actually generated. No acceptance-trace splicing and
no target/GPU latency claim. Greedy only, no sampling exactness experiment.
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
from tools.research_layer_precision_probe import quant
from tools.research_precision_memory import refine_cache


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT/'voyager_out/research_novelty_20260923/commit_refinement_sd.json')
    ap.add_argument('--tokens', type=int, default=128)
    ap.add_argument('--k', type=int, default=4)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--policies', nargs='+', default=['a4','all8','kv8','v8','late_kv8','late_v8'])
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
    state = dict(mode='a4', capture=False, stash={}, forward_macs=0, upgraded_macs=0)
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
                upgrade = layer >= 0 and (state['mode'] == 'all8' or
                    state['mode'] == 'kv8' and op in ('k_proj','v_proj') or
                    state['mode'] == 'v8' and op == 'v_proj')
                state['forward_macs'] += inp[0].numel()*module.out_features
                if upgrade:
                    state['upgraded_macs'] += inp[0].numel()*module.out_features
                return (quant(inp[0], 8 if layer == -1 or upgrade else 4),)+inp[1:]
            hooks.append(module.register_forward_pre_hook(hook))
    policies = args.policies
    assert set(policies) <= {'a4','all8','kv8','v8','late_kv8','late_v8'}
    rows = []
    with torch.inference_mode():
        for record, split in records:
            target = record['target_tokens'][:args.tokens]
            prompt = record['prompt_ids']
            for policy in policies:
                state['mode'] = policy if policy in ('all8','kv8','v8') else 'a4'
                state['capture'] = False
                cache = model(torch.tensor([prompt[:-1]]), use_cache=True).past_key_values
                state['forward_macs'] = state['upgraded_macs'] = 0
                state['capture'] = policy.startswith('late_')
                pending = prompt[-1]
                emitted, rounds = [], []
                replayed_macs = replayed_weights = peak_capture = forward_calls = 0
                while len(emitted) < len(target):
                    prefix_length = len(prompt)+len(emitted)
                    assert cache.get_seq_length() == prefix_length-1
                    offset = len(emitted)
                    width = min(args.k, len(target)-offset)
                    state['stash'] = {}
                    candidates = []
                    token = pending
                    for _ in range(width):
                        out = model(torch.tensor([[token]]), past_key_values=cache, use_cache=True)
                        cache = out.past_key_values
                        token = int(out.logits[0,-1].argmax())
                        candidates.append(token)
                        forward_calls += 1
                    accepted = 0
                    while accepted < width and candidates[accepted] == target[offset+accepted]:
                        accepted += 1
                    committed = min(accepted+1, len(target)-offset)
                    emitted.extend(target[offset:offset+committed])
                    rounds.append(dict(offset=offset, proposed=width, accepted=accepted,
                                       committed=committed, candidates=candidates))
                    if len(emitted) == len(target):
                        # No future draft: do not charge pointless final repair.
                        break
                    # Leave the verifier correction/bonus as an uncached pending
                    # token. If all proposals passed, ingest the last accepted
                    # token, which the proposal loop had not yet used as input.
                    if accepted == width:
                        out = model(torch.tensor([[candidates[-1]]]), past_key_values=cache, use_cache=True)
                        cache = out.past_key_values
                        forward_calls += 1
                    cache.crop(prefix_length+accepted)
                    assert cache.get_seq_length() == len(prompt)+len(emitted)-1
                    if policy.startswith('late_'):
                        all_capture = sum(t.numel()*t.element_size() for parts in state['stash'].values() for t in parts)
                        peak_capture = max(peak_capture, all_capture)
                        # Only inputs on the committed path may be refined.
                        stash = {l: parts[:accepted+1] for l,parts in state['stash'].items()}
                        positions = torch.arange(prefix_length-1, prefix_length+accepted)
                        macs, weights = refine_cache(model, cache, stash, positions, policy)
                        replayed_macs += macs
                        replayed_weights += weights
                    pending = emitted[-1]
                assert emitted == target
                rows.append(dict(question_id=record['question_id'], split=split, policy=policy,
                    tokens=len(emitted), rounds=rounds, forward_calls=forward_calls,
                    forward_macs=state['forward_macs'], upgraded_macs=state['upgraded_macs'],
                    replayed_macs=replayed_macs, replayed_weight_elements=replayed_weights,
                    peak_captured_bytes=peak_capture, output_equals_target_trace=True))
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(dict(model='JackFram/llama-160m',revision=model.config._commit_hash,
                    k=args.k, tokens=args.tokens,
                    format='W4 weights; A4 decoder baseline/A8 selected inputs; block32 symmetric power-of-two scales; FP32 attention/KV storage; A8 head; same diagnostic format as precision_memory',
                    scope='real greedy draft candidates, mutable cache, rollback, correction and commit refinement; deterministic saved target path as verifier oracle; no measured target or accelerator latency',
                    cost_scope='counts exclude prefill and include rejected draft work and non-final catchup; replay weights counted per repair for bandwidth model; CPU wall time is experiment runtime only',
                    rows=rows, elapsed_seconds=time.monotonic()-start,
                    sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (writing,mixed)}),indent=2)+'\n')
                print(record['question_id'], split, policy, 'rounds',len(rounds),'draft calls',forward_calls,flush=True)
    for hook in hooks:
        hook.remove()


if __name__ == '__main__':
    main()
