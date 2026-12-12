"""Card H02: collect the fresh prompt set on Modal.  NOT RUN YET; it needs the owner's yes (about $3, see README.md).

    MODAL_PROFILE=ryan10035869 modal run --env main research/fresh_prompts_20261209/collect_modal.py --limit 4     # smoke, about $0.20
    MODAL_PROFILE=ryan10035869 modal run --env main research/fresh_prompts_20261209/collect_modal.py               # all 160 prompts

One A100-80GB function, with the image and the tool of the November run that made the lists for the 80 MT-Bench prompts:
1. Builds the prompts of split.json.  The three public sets are read on Modal at their pinned revisions.
2. tools/future_feature_probe.py --phase prepare_topk --quantize sphinx: the NF4/INT6 target's greedy answer to 160 tokens,
   the drafter's top 32 for 12 slots at every position, and the target's own top 32 with log chances at every position.
3. Everything stays on the volume specdecoding-results under eagle3_search_20260907/fresh_*_20261209.  The laptop gets
   counts (collect.json), the spend (spend.json) and resolved.json: ids, sources, halves and a hash of each prompt, with
   no prompt text and no answers.

A rerun resumes, because finished prompts are kept on the volume.  The locked half is never downloaded.
"""
from pathlib import Path
import json, sys
import modal

HERE = Path(__file__).resolve().parent
TAG = '20261209'
RATE = .000694 + 4*.0000131 + 32*.00000222                       # dollars a second: A100-80GB, 4 CPU, 32 GiB (scripts/run_eagle3_search_on_modal.py)
app = modal.App('specdec-fresh-prompts')
cache = modal.Volume.from_name('specdecoding-hf-cache')
results = modal.Volume.from_name('specdecoding-results')
if modal.is_local():
    sys.path.insert(0, str(HERE.parents[1]))
    from scripts.run_eagle3_search_on_modal import future_image as image
else:
    image = modal.Image.debian_slim(python_version='3.11')


@app.function(image=image, gpu='A100-80GB', cpu=4, memory=32768, timeout=7200, max_containers=1,
              secrets=[modal.Secret.from_name('huggingface')], volumes={'/cache': cache, '/results': results})
def collect(split, vicuna, limit):
    import hashlib, os, shutil, subprocess, time
    os.environ.update(HF_HOME='/cache/huggingface', HF_DATASETS_CACHE='/tmp/datasets')
    from datasets import load_dataset
    base, tail = Path('/results/eagle3_search_20260907'), f'{TAG}_smoke' if limit else TAG
    data, out = base/f'fresh_data_sphinx_{tail}', base/f'fresh_sphinx_topk_{tail}'
    out.mkdir(parents=True, exist_ok=True)
    todo = split['prompts']
    if limit:                                                      # one prompt of each source in turn
        by = {}
        for p in todo:
            by.setdefault(p['source'], []).append(p)
        todo = [by[s][j] for j in range(limit) for s in by if j < len(by[s])][:limit]
    sets = {'vicuna_bench': {q['question_id']: q['turns'][0] for q in map(json.loads, filter(str.strip, vicuna.splitlines()))}}
    rows = {}
    for name, s in split['sources'].items():
        if name == 'vicuna_bench' or not any(p['source'] == name for p in todo):
            continue
        ds = load_dataset(s['dataset'], s['config'], split=s['split'], revision=s['revision'])
        assert len(ds) == s['rows'], (name, len(ds))
        sets[name] = ds
        if 'candidate_rows' in s:                                  # the j-th candidate that passes the length rule
            rows[name] = [r for r in s['candidate_rows'] if s['min_words'] <= len(ds[r]['article'].split()) <= s['max_words']][:s['take']]
            assert len(rows[name]) == s['take'], (name, len(rows[name]))
    items, resolved = [], []
    for p in sorted(todo, key=lambda p: p['question_id']):
        s = split['sources'][p['source']]
        row = p['row'] if p['row'] is not None else rows[p['source']][p['slot']]
        text = (sets[p['source']][row] if p['source'] == 'vicuna_bench' else s['prompt'].format(**sets[p['source']][row])).strip()
        items.append({'question_id': p['question_id'], 'category': p['category'], 'turns': [text]})
        resolved.append({'question_id': p['question_id'], 'source': p['source'], 'row': row, 'half': p['half'], 'category': p['category'],
                         'words': len(text.split()), 'sha256': hashlib.sha256(text.encode()).hexdigest()})
    (out/'prompts.jsonl').write_text(''.join(json.dumps(i) + '\n' for i in items))
    (out/'resolved.json').write_text(json.dumps(resolved, indent=1) + '\n')
    shutil.copyfile('/repo/tools/future_feature_probe.py', out/'source.py')
    command = ['python', '/repo/tools/future_feature_probe.py', '--phase', 'prepare_topk', '--output', str(out), '--data', str(data),
               '--prompts', str(out/'prompts.jsonl'), '--max-tokens', str(split['max_tokens']), '--limit', str(len(items)),
               '--topk-horizons', '12', '--quantize', 'sphinx', '--target-topk', '32']
    started = last = time.monotonic()
    try:
        with (out/'run.log').open('w') as log:
            proc = subprocess.Popen(command, cwd='/repo', env=dict(os.environ, PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2'),
                                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                log.write(line); log.flush(); print(line, end='', flush=True)
                if time.monotonic() - last > 60:
                    results.commit(); last = time.monotonic()
            if proc.wait():
                raise RuntimeError(f'collection failed: see {out}/run.log')
    finally:
        seconds = time.monotonic() - started
        (out/'resource.json').write_text(json.dumps({'elapsed_seconds': seconds, 'command': command}, indent=2))
        results.commit()
    import torch
    lists = torch.load(out/'topk.pt', weights_only=True, map_location='cpu')['records']
    where, count = {p['question_id']: f"{p['source']}, {p['half']}" for p in todo}, {}
    for q, r in lists.items():
        c = count.setdefault(where[int(q)], {'prompts': 0, 'tokens': 0})
        c['prompts'], c['tokens'] = c['prompts'] + 1, c['tokens'] + len(r['tokens'])
    summary = json.loads((out/'summary.json').read_text())
    report = {'stage': out.name, 'data_stage': data.name, 'prompts': len(lists), 'positions': summary.get('positions'), 'gpu': summary.get('gpu'),
              'tool_seconds': round(seconds, 1), 'target_top_32_saved': all('target_topk' in r for r in lists.values()), 'by_source_and_half': count}
    (out/'collect.json').write_text(json.dumps(report, indent=1) + '\n')
    results.commit()
    return report, resolved


@app.local_entrypoint()
def main(limit: int = 0):
    import time
    started = time.monotonic()
    report, resolved = collect.remote(json.loads((HERE/'split.json').read_text()), (HERE/'vicuna_bench_question.jsonl').read_text(), limit)
    seconds = time.monotonic() - started
    print(json.dumps(report, indent=1))
    path = HERE/'spend.json'
    spend = json.loads(path.read_text()) if path.exists() else {'card': 'H02', 'rate_usd_per_second': round(RATE, 8),
                                                                  'rate_basis': 'A100-80GB, 4 CPU, 32 GiB (the formula in scripts/run_eagle3_search_on_modal.py)', 'jobs': []}
    spend['jobs'].append({'stage': report['stage'], 'wall_seconds_from_the_laptop': round(seconds, 1), 'tool_seconds': report['tool_seconds'],
                          'estimated_usd': round(seconds*RATE, 2)})
    spend['estimated_usd'] = round(sum(j['estimated_usd'] for j in spend['jobs']), 2)
    path.write_text(json.dumps(spend, indent=1) + '\n')
    if not limit:
        (HERE/'collect.json').write_text(json.dumps(report, indent=1) + '\n')
        (HERE/'resolved.json').write_text(json.dumps(resolved, indent=1) + '\n')
