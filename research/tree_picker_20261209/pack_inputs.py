#!/usr/bin/env python3
"""Copy everything the harness needs into inputs/ (about 110 MB, not in git, no other backup).  Run once; seconds.

    python research/tree_picker_20261209/pack_inputs.py
"""
import hashlib, json, shutil
from pathlib import Path
import torch
from transformers import AutoTokenizer
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
IN = HERE/'inputs'
RUN = ROOT/'run_logs'
snap = next((Path.home()/'.cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots').glob('*'))
tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
ask = {q['question_id']: q['turns'][0] for q in map(json.loads, (ROOT/'data/mt_bench/question.jsonl').read_text().splitlines())}
src = torch.load(RUN/'dflash_topk_sphinx_20261113/topk.pt', weights_only=True, map_location='cpu')['records']
rounds = {int(q): {'tokens': list(map(int, e['tokens'])), 'category': e['category'], 'question': tok.encode(ask[q], add_special_tokens=False),
                   'ids': e['h12']['ids'].to(torch.int32), 'lp': e['h12']['logprobs'].to(torch.float16)} for q, e in src.items()}
torch.save(rounds, IN/'rounds.pt')
copies = {'text.npz': 'path_prior_20261208/answers_10000.npz', 'pool.pt': 'branch_judge_20261209/pool.pt', 'full_1b.npz': 'branch_judge_20261209/llama32_1b.npz', 'squeezed_1b.npz': 'branch_judge_20261209/chooser_b4_m128.npz', 'suggest_1b.npz': 'branch_judge_20261209/suggest_b4_m128.npz'}
for name, path in copies.items():
    shutil.copyfile(RUN/path, IN/name)
origin = {'rounds.pt': 'dflash_topk_sphinx_20261113/topk.pt and data/mt_bench/question.jsonl', **copies}
json.dump({n: {'from': 'run_logs/' + o if not o.startswith('data') else o, 'bytes': (IN/n).stat().st_size, 'sha256': hashlib.sha256((IN/n).read_bytes()).hexdigest()} for n, o in origin.items()},
          open(IN/'MANIFEST.json', 'w'), indent=1)
json.dump({str(t): tok.decode([t]) for t in sorted({t for r in rounds.values() for t in r['tokens']} | {int(t) for r in rounds.values() for t in r['ids'][:, :, :16].unique()})}, open(IN/'words.json', 'w'))
print({p.name: f'{p.stat().st_size/1e6:.0f} MB' for p in sorted(IN.iterdir())}, len(rounds), 'prompts')
