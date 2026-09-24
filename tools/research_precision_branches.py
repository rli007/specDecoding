"""Does numerical disagreement buy better branches than ordinary top-2?

Two shared-weight head evaluations, common draft trunk. Teacher-forced coverage
screen only: no SD speed or accepted-length claims. Selection uses writing81-83;
writing84-85 and five mixed questions are evaluation, not a pristine benchmark.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from transformers import AutoModelForCausalLM
from tools.research_layer_precision_probe import quant


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=['jack160', 'qwama'], default='jack160')
    ap.add_argument('--tokens', type=int, default=128)
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    output = args.output or ROOT/f'voyager_out/research_novelty_20260923/precision_branches_{args.model}.json'
    torch.set_num_threads(4)
    torch.manual_seed(230923)
    start = time.monotonic()
    if args.model == 'jack160':
        model_id = 'JackFram/llama-160m'
        writing = ROOT/'run_logs/standard_sd_search_20260907/results/jack160_mxnf4_int6_kivi_turns10/agreement.json'
        mixed = next((ROOT/'run_logs/standard_sd_search_20260908/diverse5').rglob('jack160_mxnf4_int6_kivi_turns10_diverse5/agreement.json'))
    else:
        model_id = 'turboderp/Qwama-0.5B-Instruct'
        writing = ROOT/'run_logs/standard_sd_search_20260907/results/qwama_mxnf4_attn_head_int6_kivi_turns10_quantized/agreement.json'
        mixed = ROOT/'run_logs/standard_sd_search_20260907/results/qwama_mxnf4_attn_head_int6_kivi_turns10_quantized_diverse5/agreement.json'
    records = []
    for path, domain in [(writing, 'writing'), (mixed, 'mixed')]:
        for r in json.loads(path.read_text())['records']:
            if r['turn_index'] == 1:
                records.append((r, 'train' if domain == 'writing' and r['question_id'] <= 83 else domain+'_eval'))
    model = AutoModelForCausalLM.from_pretrained(model_id, local_files_only=True,
                     dtype=torch.float32, attn_implementation='eager').eval()
    # Tied embeddings (Qwama): clone head to avoid quantizing embedding storage.
    head_weight = quant(model.lm_head.weight.detach().clone(), 4)
    hooks = []
    with torch.no_grad():
        for name, module in model.model.named_modules():
            if isinstance(module, torch.nn.Linear):
                module.weight.copy_(quant(module.weight, 4))
                hooks.append(module.register_forward_pre_hook(lambda _, inp: (quant(inp[0], 4),)+inp[1:]))
    rows = []
    alphas = [0., .5, 1., 2., 4.]
    with torch.inference_mode():
        for r, split in records:
            target = r['target_tokens'][:args.tokens]
            ids = torch.tensor([r['prompt_ids'] + target[:-1]])
            h = model.model(ids, use_cache=False).last_hidden_state[0, len(r['prompt_ids'])-1:]
            z8 = quant(h, 8) @ head_weight.T
            z4 = quant(h, 4) @ head_weight.T
            top = z8.topk(3, dim=-1).indices
            labels = torch.tensor(target)
            variants = {}
            # Distinct backup from A4 and Richardson-like quantization response.
            for name, score in [('a4_backup', z4)] + [(f'extrapolate_{a:g}', z8+a*(z8-z4)) for a in alphas]:
                score = score.clone()
                score.scatter_(1, top[:, :1], -torch.inf)
                backup = score.argmax(-1)
                variants[name] = dict(backup=backup.tolist(),
                    covered=(top[:, 0].eq(labels) | backup.eq(labels)).tolist(),
                    differs_top2=backup.ne(top[:, 1]).tolist(),
                    rescue_outside_top2=(backup.eq(labels) & ~top[:, :2].eq(labels[:, None]).any(1)).tolist())
            row = dict(question_id=r['question_id'], split=split, target=target,
                top1=top[:, 0].tolist(), top2=top[:, 1].tolist(),
                top1_match=top[:, 0].eq(labels).tolist(),
                top2_covered=top[:, :2].eq(labels[:, None]).any(1).tolist(),
                a4_argmax=z4.argmax(-1).tolist(), variants=variants)
            rows.append(row)
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(dict(model=model_id, revision=model.config._commit_hash,
                format='W4A4 decoder, W4 head with A8/A4 inputs; symmetric block32 upward power-of-two scales, FP32 attention/accumulation, no KV quantization; embedding preserved',
                scope='teacher-forced target coverage with two candidates; both head projections charged; target fixture unchanged; not actual SD',
                tokens=args.tokens, rows=rows, elapsed_seconds=time.monotonic()-start,
                sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (writing,mixed)}), indent=2)+'\n')
            print(args.model, r['question_id'], split, 'top2', round(sum(row['top2_covered'])/len(target),3), flush=True)
    for hook in hooks:
        hook.remove()


if __name__ == '__main__':
    main()
