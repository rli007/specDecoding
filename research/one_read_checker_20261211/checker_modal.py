"""Card H35: record, train and score the one-read checker on Modal.  NOT RUN YET.  Every run needs the owner's yes.

    MODAL_PROFILE=ryan10035869 modal run --env main research/one_read_checker_20261211/checker_modal.py --smoke     # under $1: the time limit caps it at $0.98
    MODAL_PROFILE=ryan10035869 modal run --env main research/one_read_checker_20261211/checker_modal.py             # about $4 to $5: the time limit caps it at $5.40

What one run does, on one A100-80GB, with raw forward passes only (no generate()):

0. `questions` (a CPU function, cents): the questions behind the 10,000 saved answers of card H06.  Those answers were
   saved without their questions; research/path_prior_20261208/generate.py's own selection, repeated with its seed,
   gives them back.  Kept on the volume.
1. Record.  The 4-bit target (NF4 weights, INT6 inputs: tools/future_feature_probe.quantize_sphinx) reads a question and
   its saved answer in one pass.  An answer is dropped if the target does not follow it after its question (under 60% of
   its tokens, or under half of its first 8, are the target's own choice): the check that question and answer belong
   together.  At 16 random
   places in each answer the 4-bit DFlash drafter guesses the next 12 tokens, exactly as tools/future_feature_probe.py
   does for the saved lists.  Kept for each place: the drafter's 12 final states, its best 128 tokens a slot with their
   log chances, the target's state at the last token, the 12 tokens that follow, and the token the 4-bit target would
   write after each.  Saved to the volume every 100 answers, so a cut-off loses little and a rerun resumes.
2. Train.  checker.Checker at width 1024, then 1024 with words only (the control), then widths 256 and 2048.  The checker is
   shown the true tokens so far and must pick the target's next token among the drafter's 128, or say "none".  The
   word tables are the target's own and stay fixed.  5% of the answers are held out to stop early.
3. Score.  The 80 MT-Bench first turns: the saved 4-bit answers and target states (on the volume since 2026-11-13) and
   the saved 63 guesses a position (research/tree_picker_20261209/inputs/pool.pt).  Each checker reads the round's first
   token and the 63 guesses in one pass, once as trained and once with its own weights at 4 bits and its inputs at 6.
   Files in the form the tree picker's bench reads for the 1B helper (helper_modal.py).

The three steps are plain functions in steps.py, which also runs them dry on a toy target (`python3 steps.py --dry`).
Checks the run makes on itself (in the report): the drafter lists it recomputes against the saved ones; how often the
one-pass target used for recording agrees with the token-by-token target that wrote the saved answers; that a guess on
the true branch scores the same in the tree as in a single branch; how many of the target's tokens sit in the drafter's
top 16, 32, 64 and 128.  The smoke test adds the seconds of every step and what the full run would cost at that pace.
The width-1024 checker is always trained.  A later one is skipped, and any is stopped at the end of an epoch, if the job
is so far along that the scoring step would lose its time; the report says so when it happens.

Nothing here touches the fresh prompts of card H02.  Nothing is priced here: the checker's time needs its own compile.
"""
from pathlib import Path
import json
import sys
import time

import modal

HERE = Path(__file__).resolve().parent
STAGE = 'one_read_checker_20261211'
RATE = .000694 + 4*.0000131 + 32*.00000222                         # dollars a second: A100-80GB, 4 CPU, 32 GiB (scripts/run_eagle3_search_on_modal.py)
CPU_RATE = 2*.0000131 + 64*.00000222                               # the questions function: 2 CPU, 64 GiB
TIMEOUT, SMOKE_TIMEOUT = 6600, 1200
OLD = '/results/eagle3_search_20260907/future_data_sphinx_20261113'  # the 80 MT-Bench first turns: 4-bit answers and target states
TEXT = '/results/path_prior_20261208/answers_10000.npz'
MAPS = '/repo/quantization_maps.json'
MIX, TEXT_SEED = (('ultrachat', 6000), ('gsm8k', 2000), ('codealpaca', 2000)), 20261208      # as research/path_prior_20261208/generate.py
FULL = {'answers': 2500, 'places': 16, 'cap': 256, 'min_agree': .6, 'shard': 100, 'epochs': 6, 'batch': 256, 'lr': 1e-3, 'score_prompts': 0, 'fidelity_prompts': 4,
        'models': [['w1024', 1024, True], ['w1024_words', 1024, False], ['w256', 256, True], ['w2048', 2048, True]],     # the kill rule's model first, then its control
        'record_until': 3800, 'train_start_by': 4500, 'train_stop_by': 5700}                                              # seconds into the job; scoring needs the rest
SMOKE = dict(FULL, answers=8, places=4, shard=4, epochs=2, batch=8, score_prompts=2, fidelity_prompts=2, models=[['w256', 256, True], ['w256_words', 256, False]], record_until=600)

app = modal.App('specdec-one-read-checker')
cache = modal.Volume.from_name('specdecoding-hf-cache')
results = modal.Volume.from_name('specdecoding-results')
if modal.is_local():
    ROOT = HERE.parents[1]
    sys.path.insert(0, str(ROOT))
    from scripts.run_eagle3_search_on_modal import future_image

    image = (future_image.add_local_file(HERE/'checker.py', '/repo/checker.py').add_local_file(HERE/'steps.py', '/repo/steps.py')
             .add_local_file(ROOT/'research/tree_picker_20261209/inputs/pool.pt', '/repo/pool.pt')
             .add_local_file(ROOT/'research/tree_picker_20261209/inputs/rounds.pt', '/repo/rounds.pt'))
else:
    image = modal.Image.debian_slim(python_version='3.11')


@app.function(image=image, cpu=2, memory=65536, timeout=1800, max_containers=1, volumes={'/results': results})
def questions():
    """[source, question] for each of the 10,000 saved answers, in their order."""
    import os
    import random
    os.environ.update(HF_HOME='/tmp/hf', HF_DATASETS_CACHE='/tmp/datasets')
    out = Path('/results')/STAGE/'questions.json'
    if not out.exists():
        from datasets import load_dataset
        rng, items = random.Random(TEXT_SEED), []
        for source, count in MIX:                                  # line for line what generate.py's prompts(0) does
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
            items += [(source, t) for t in texts[:count]]
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(items))
        results.commit()
    return len(json.loads(out.read_text()))


# ---------------------------------------------------------------- inside the GPU container; the steps themselves are in steps.py
def load():
    """The 4-bit target and drafter, as research/sphinx_quality_20261130/depth.py loads them."""
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
    from tools.eagle3_quantization import Quantizer
    from tools.future_feature_probe import LLAMA, quantize_sphinx
    torch.manual_seed(20261211)
    torch.set_num_threads(1)
    target = AutoModelForCausalLM.from_pretrained(LLAMA.target, revision=LLAMA.target_revision, torch_dtype=torch.bfloat16,
                                                  device_map='cuda', attn_implementation='eager').eval().requires_grad_(False)
    draft = AutoModel.from_pretrained(LLAMA.dflash, revision=LLAMA.dflash_revision, trust_remote_code=True, torch_dtype=torch.bfloat16,
                                      device_map='cuda', attn_implementation='eager').eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(snapshot_download(LLAMA.target, revision=LLAMA.target_revision, local_files_only=True), local_files_only=True)
    quantize_sphinx(target, draft, MAPS)
    return target, draft, tokenizer, Quantizer(MAPS, 'cuda')


@app.function(image=image, gpu='A100-80GB', cpu=4, memory=32768, timeout=TIMEOUT, retries=0, max_containers=1,
              volumes={'/cache': cache.with_mount_options(read_only=True), '/results': results})
def work(cfg):
    import os
    os.environ.update(HF_HOME='/cache/huggingface', HF_MODULES_CACHE='/tmp/draft-modules', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1')
    sys.path.insert(0, '/repo')
    import torch
    import steps                                                   # record, train, score: the functions the dry run exercises
    started = time.monotonic()
    results.reload()                                               # the questions were written by another container
    out = Path('/results')/STAGE/cfg['tag']
    out.mkdir(parents=True, exist_ok=True)
    say = lambda text: print(f'[{time.monotonic() - started:6.0f} s] {text}', flush=True)
    report = {'tag': cfg['tag'], 'config': cfg, 'gpu': torch.cuda.get_device_name(), 'seconds': {}}

    def stage(name, fn):
        t = time.monotonic()
        got = fn()
        report['seconds'][name] = round(time.monotonic() - t, 1)
        (out/'report.json').write_text(json.dumps(report, indent=1, default=str) + '\n')
        results.commit()
        return got

    target, draft, tokenizer, quantizer = stage('load', load)
    report['drafter_taps_target_layers'] = list(map(int, draft.target_layer_ids))
    with torch.no_grad():
        report['record'] = stage('record', lambda: steps.record(cfg, target, draft, tokenizer, TEXT, Path('/results')/STAGE/'questions.json', out/'record', started, say, results.commit))
    report['train'], models = stage('train', lambda: steps.train(cfg, target, out/'record', out, say, results.commit, started))
    with torch.no_grad():
        report['score'] = stage('score', lambda: steps.score(cfg, target, draft, quantizer, models, '/repo/pool.pt', OLD, out, say, results.commit, '/repo/rounds.pt'))
    r, s = report['record'], report['seconds']
    if r.get('places'):                                             # what a full run would take at this run's pace
        full_places = FULL['answers']*FULL['places']
        r = dict(r, **r.get('after_the_first_shard', {}))           # the pace after the one-time warm-up, when there is more than one shard
        a_step = sum(m.get('seconds_a_step', 0) for m in report['train']['models'].values())/max(1, len(report['train']['models']))
        guess = {'load': s['load'], 'record': FULL['answers']*r['target_seconds_an_answer'] + full_places*r['drafter_seconds_a_place'],
                 'train': 'not projected: the smoke models are small' if cfg['tag'] == 'smoke' else s['train'],
                 'score': 11485*(report['score']['drafter_seconds_a_position'] + report['score']['checker_seconds_a_position_all_versions']*len(FULL['models'])/max(1, len(cfg['models'])))}
        known = sum(v for v in guess.values() if not isinstance(v, str))
        report['a_full_run_at_this_pace'] = {'seconds': {k: (round(v, 1) if not isinstance(v, str) else v) for k, v in guess.items()}, 'seconds_a_training_step_here': round(a_step, 4),
                                            'usd_without_training': round(known*RATE, 2), 'usd_cap_by_the_time_limit': round(TIMEOUT*RATE, 2)}
    report['seconds']['all'] = round(time.monotonic() - started, 1)
    (out/'report.json').write_text(json.dumps(report, indent=1, default=str) + '\n')
    results.commit()
    return report


@app.function(image=image, cpu=1, memory=4096, timeout=900, volumes={'/results': results})
def fetch(path):
    return (Path('/results')/STAGE/path).read_bytes()


@app.local_entrypoint()
def main(smoke: bool = False, answers: int = 0, places: int = 0, epochs: int = 0):
    cfg = dict(SMOKE if smoke else FULL, tag='smoke' if smoke else 'run')
    for key, value in (('answers', answers), ('places', places), ('epochs', epochs)):
        if value:
            cfg[key] = value
    started = time.monotonic()
    count = questions.remote()
    asked = time.monotonic() - started
    assert count == 10000, count
    started = time.monotonic()
    report = work.with_options(timeout=SMOKE_TIMEOUT if smoke else TIMEOUT).remote(cfg)
    wall = time.monotonic() - started
    print(json.dumps(report, indent=1, default=str))
    (HERE/('smoke.json' if smoke else 'run.json')).write_text(json.dumps(report, indent=1, default=str) + '\n')
    if not smoke:
        keep = ROOT/'run_logs'/STAGE
        keep.mkdir(parents=True, exist_ok=True)
        for name in report['score']['versions']:
            (keep/f'{name}.npz').write_bytes(fetch.remote(f'run/scores/{name}.npz'))
        for name in report['train']['models']:
            (HERE/f'train_{name}.json').write_text(json.dumps(report['train']['models'][name], indent=1) + '\n')
    path = HERE/'spend.json'
    spend = json.loads(path.read_text()) if path.exists() else {'card': 'H35', 'rate_usd_per_second': round(RATE, 8), 'jobs': [], 'estimated_usd': 0.0,
                                                                  'rate_basis': 'A100-80GB, 4 CPU, 32 GiB by the formula in scripts/run_eagle3_search_on_modal.py; start-up included; the Modal dashboard has the bill'}
    usd = round(wall*RATE + asked*CPU_RATE, 2)
    spend['jobs'].append({'stage': f"checker_modal.py, {'smoke' if smoke else 'run'}", 'wall_seconds_from_the_laptop': round(wall, 1), 'questions_seconds': round(asked, 1),
                          'function_seconds': report['seconds']['all'], 'estimated_usd': usd})
    spend['estimated_usd'] = round(spend['estimated_usd'] + usd, 2)
    path.write_text(json.dumps(spend, indent=1) + '\n')
