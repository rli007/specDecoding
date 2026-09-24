"""Small real-weight CPU ablation; no network, training, or latency claims.

Isolates *linear activation* precision with fixed W4 weights, FP32 attention,
and no KV quantization. This is a new diagnostic format, not Voyager's NF4
format and not an implementation of the OCP MX standard.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from transformers import AutoModelForCausalLM


def quant(x, bits, block=32):
    """Symmetric integers, per-block upward-rounded power-of-two scale."""
    n = x.shape[-1]
    z = torch.nn.functional.pad(x, (0, (-n) % block))
    z = z.reshape(*x.shape[:-1], -1, block)
    limit = 2 ** (bits - 1) - 1
    raw = z.abs().amax(-1, keepdim=True) / limit
    scale = torch.pow(2., torch.ceil(torch.log2(raw.clamp_min(1e-30))))
    y = (z / scale).round().clamp(-limit, limit) * scale
    return y.reshape(*x.shape[:-1], -1)[..., :n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, default=ROOT/'voyager_out/research_directions_20260923/layer_probe.json')
    ap.add_argument('--tokens', type=int, default=64)
    args = ap.parse_args()
    torch.set_num_threads(4)
    torch.manual_seed(2309)
    start = time.monotonic()
    writing = ROOT/'run_logs/standard_sd_search_20260907/results/jack160_mxnf4_int6_kivi_turns10/agreement.json'
    mixed = next((ROOT/'run_logs/standard_sd_search_20260908/diverse5').rglob('jack160_mxnf4_int6_kivi_turns10_diverse5/agreement.json'))
    records = []
    for path, split in [(writing, 'train'), (mixed, 'heldout')]:
        for r in json.loads(path.read_text())['records']:
            if r['turn_index'] != 1 or (split == 'train' and r['question_id'] > 83):
                continue
            assert len(r['prompt_ids']) + args.tokens < 2048
            records.append((r, split))
    model = AutoModelForCausalLM.from_pretrained('JackFram/llama-160m',
        local_files_only=True, dtype=torch.float32, attn_implementation='eager').eval()
    state = {'mode': 'fp32', 'repair': -1}
    hooks = []
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        layer = int(name.split('.')[2]) if name.startswith('model.layers.') else -1
        def hook(_, inputs, layer=layer):
            if state['mode'] == 'fp32':
                return inputs
            bits = 8 if state['mode'] == 'a8' or layer == -1 or layer == state['repair'] else 4
            return (quant(inputs[0], bits),) + inputs[1:]
        hooks.append(module.register_forward_pre_hook(hook))
    outputs = {}
    modes = ['fp32', 'a8', 'a4'] + [f'repair_{i}' for i in range(12)]
    with torch.inference_mode():
        for mode in modes:
            if mode == 'a8':
                for module in model.modules():
                    if isinstance(module, torch.nn.Linear):
                        module.weight.copy_(quant(module.weight, 4))
            state.update(mode=mode, repair=int(mode.split('_')[1]) if mode.startswith('repair') else -1)
            rows = []
            for r, split in records:
                target = r['target_tokens'][:args.tokens]
                ids = torch.tensor([r['prompt_ids'] + target[:-1]])
                logits = model(ids, use_cache=False).logits[0, len(r['prompt_ids'])-1:].float()
                labels = torch.tensor(target)
                pred = logits.argmax(-1)
                rows.append({'question_id': r['question_id'], 'split': split,
                    'target': target, 'prediction': pred.tolist(),
                    'match': pred.eq(labels).tolist(),
                    'target_nll': torch.nn.functional.cross_entropy(logits, labels, reduction='none').tolist()})
            outputs[mode] = rows
            args.output.parent.mkdir(parents=True, exist_ok=True)
            payload = {'scope': 'real 160M weights, teacher-forced target tokens; CPU numerical probe, not SD execution or timing',
                'format': 'symmetric W4; A4/A8 block32 power-of-two scales; FP32 accumulations/attention; no KV quantization; lm_head A8',
                'model': 'JackFram/llama-160m', 'revision': model.config._commit_hash,
                'train_questions': [81,82,83], 'heldout_questions': [86,96,106,116,126],
                'tokens_per_question': args.tokens, 'results': outputs,
                'sources': {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in [writing,mixed]},
                'elapsed_seconds': time.monotonic()-start}
            args.output.write_text(json.dumps(payload, indent=2)+'\n')
            print(mode, {s: round(sum(sum(r['match']) for r in rows if r['split']==s)/sum(len(r['match']) for r in rows if r['split']==s),4) for s in ['train','heldout']}, flush=True)
    for h in hooks:
        h.remove()


if __name__ == '__main__':
    main()
