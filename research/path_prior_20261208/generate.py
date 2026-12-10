"""Target-generated text for DForkTree-style path priors (card H06).  One Modal A100; vLLM; BF16 target.

The path prior needs unigram, bigram and trigram counts over text the target writes.  This writes greedy
answers of Llama-3.1-8B-Instruct (user-only chat prompt, the same template as the saved MT-Bench answers) to
public prompts that are not MT-Bench: UltraChat first turns (chat and general requests), GSM8K training
questions (math) and CodeAlpaca instructions (code).  Only the response token ids are saved.

    MODAL_PROFILE=ryan10035869 modal run --env main research/path_prior_20261208/generate.py --limit 64     # smoke
    MODAL_PROFILE=ryan10035869 modal run --env main research/path_prior_20261208/generate.py               # 10,000 answers

Writes /results/path_prior_20261208/answers_<n>.npz on the results volume (flat int32 ids, offsets, source
labels) and a summary JSON; the local entrypoint copies both into run_logs/path_prior_20261208/.
"""
from pathlib import Path
import json
import time

import modal

HERE = Path(__file__).resolve().parent
STAGE = 'path_prior_20261208'
MODEL = 'meta-llama/Llama-3.1-8B-Instruct'
MIX = (('ultrachat', 6000), ('gsm8k', 2000), ('codealpaca', 2000))
MAX_TOKENS = 512
SEED = 20261208

app = modal.App('specdec-path-prior-text')
cache = modal.Volume.from_name('specdecoding-hf-cache')
results = modal.Volume.from_name('specdecoding-results')
image = (modal.Image.from_registry('nvidia/cuda:13.0.2-devel-ubuntu22.04', add_python='3.12')
         .apt_install('git')
         .uv_pip_install('vllm==0.33.0', 'datasets')
         .env({'HF_HOME': '/cache/huggingface'}))


def prompts(limit):
    import random
    from datasets import load_dataset
    rng = random.Random(SEED)
    out = []
    for source, count in MIX:
        if limit:
            count = max(1, round(count*limit/sum(c for _, c in MIX)))
        if source == 'ultrachat':
            ds = load_dataset('HuggingFaceH4/ultrachat_200k', split='train_sft')
            texts = [m[0]['content'] for m in ds['messages'] if m and m[0]['role'] == 'user']
        elif source == 'gsm8k':
            ds = load_dataset('openai/gsm8k', 'main', split='train')
            texts = list(ds['question'])
        else:
            ds = load_dataset('sahil2801/CodeAlpaca-20k', split='train')
            texts = [(i + ('\n\n' + x if x else '')) for i, x in zip(ds['instruction'], ds['input'])]
        texts = [t for t in texts if 20 <= len(t) <= 4000]
        rng.shuffle(texts)
        out += [(source, t) for t in texts[:count]]
    return out


@app.function(image=image, gpu='A100-80GB', cpu=4, memory=65536, timeout=7200, retries=0,
              volumes={'/cache': cache, '/results': results})
def generate(limit: int):
    import numpy as np
    from huggingface_hub import snapshot_download
    started = time.monotonic()
    items = prompts(limit)
    path = snapshot_download(MODEL, local_files_only=True, ignore_patterns=["original/*", "*.pth"])   # cached weights; Meta's original/ checkpoint is not cached or needed
    from vllm import LLM, SamplingParams
    llm = LLM(model=path, dtype='bfloat16', max_model_len=4096, gpu_memory_utilization=0.9, seed=SEED)
    loaded = time.monotonic()
    params = SamplingParams(temperature=0.0, max_tokens=MAX_TOKENS)
    outs = llm.chat([[{'role': 'user', 'content': t}] for _, t in items], params, use_tqdm=False)
    done = time.monotonic()
    ids = [list(o.outputs[0].token_ids) for o in outs]
    flat = np.array([t for seq in ids for t in seq], dtype=np.int32)
    offsets = np.cumsum([0] + [len(s) for s in ids]).astype(np.int64)
    folder = Path('/results')/STAGE
    folder.mkdir(parents=True, exist_ok=True)
    name = f'answers_{len(items)}'
    np.savez_compressed(folder/f'{name}.npz', ids=flat, offsets=offsets, source=np.array([s for s, _ in items]))
    summary = {'model': MODEL, 'snapshot': path, 'answers': len(items), 'mix': dict(MIX), 'limit': limit, 'max_tokens': MAX_TOKENS,
               'greedy': True, 'tokens': int(flat.size), 'truncated_at_cap': int(sum(len(s) == MAX_TOKENS for s in ids)),
               'load_seconds': round(loaded - started, 1), 'generate_seconds': round(done - loaded, 1),
               'output_tokens_per_second': round(flat.size/(done - loaded), 1), 'gpu': 'A100-80GB', 'cpu': 4, 'memory_mib': 65536,
               'function_seconds': round(time.monotonic() - started, 1)}
    (folder/f'{name}.json').write_text(json.dumps(summary, indent=2) + '\n')
    results.commit()
    return name, (folder/f'{name}.npz').read_bytes(), summary


@app.local_entrypoint()
def main(limit: int = 0):
    name, blob, summary = generate.remote(limit)
    out = HERE.parents[1]/'run_logs'/STAGE
    out.mkdir(parents=True, exist_ok=True)
    (out/f'{name}.npz').write_bytes(blob)
    (out/f'{name}.json').write_text(json.dumps(summary, indent=2) + '\n')
    (HERE/f'{name}.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))
