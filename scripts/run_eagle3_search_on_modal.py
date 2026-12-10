"""Resident A100 EAGLE-3 sweep; upload source code and public configuration only."""
import json
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b"
base_image = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
    .pip_install("numpy<2", "torch==2.6.0", "transformers==4.53.1", "accelerate==0.26.0",
                 "sentencepiece==0.1.99", "protobuf==3.20.3", "fschat==0.2.31", "shortuuid")
    .run_commands("git clone https://github.com/SafeAILab/EAGLE.git /opt/EAGLE")
    .run_commands(f"git -C /opt/EAGLE checkout {COMMIT}")
    .run_commands("pip install --no-deps -e /opt/EAGLE"))
image = (base_image
    .add_local_file(ROOT/"tools/sd_targets.py", "/repo/tools/sd_targets.py")
    .add_local_file(ROOT/"tools/eagle3_search.py", "/repo/tools/eagle3_search.py")
    .add_local_file(ROOT/"tools/eagle3_quantization.py", "/repo/tools/eagle3_quantization.py")
    .add_local_file(ROOT/"tools/eagle3_early_stop.py", "/repo/tools/eagle3_early_stop.py")
    .add_local_file(ROOT/"tools/spare_rows_search.py", "/repo/tools/spare_rows_search.py")
    .add_local_file(ROOT/"tools/shared_backbone_probe.py", "/repo/tools/shared_backbone_probe.py")
    .add_local_file(ROOT/"tools/summarize_eagle3_search.py", "/repo/tools/summarize_eagle3_search.py")
    .add_local_file(ROOT/"tools/standard_sd_search.py", "/repo/tools/standard_sd_search.py")
    .add_local_file(ROOT/"voyager_out/eagle3_search_20260907/quantization_maps.json", "/repo/quantization_maps.json")
    # Tables from calibrated Voyager db08440 with the INT8/FP8/FP4/NVFP4 kinds (2026-11-03).
    .add_local_file(ROOT/"voyager_out/eagle3_search_20261103/quantization_maps.json", "/repo/quantization_maps_20261103.json"))
app = modal.App("eagle3-sphinx-search")
cache = modal.Volume.from_name("specdecoding-hf-cache")
results = modal.Volume.from_name("specdecoding-results")

# Separate dependency layer: preserve the pinned environment of old EAGLE runs.
future_image = (base_image.pip_install('transformers==4.57.3', 'datasets==3.6.0')
    .add_local_file(ROOT/'tools/sd_targets.py', '/repo/tools/sd_targets.py')
    .add_local_file(ROOT/'tools/eagle3_search.py', '/repo/tools/eagle3_search.py')
    .add_local_file(ROOT/'tools/shared_backbone_probe.py', '/repo/tools/shared_backbone_probe.py')
    .add_local_file(ROOT/'tools/future_feature_probe.py', '/repo/tools/future_feature_probe.py')
    .add_local_file(ROOT/'tools/eagle3_quantization.py', '/repo/tools/eagle3_quantization.py')
    .add_local_file(ROOT/'voyager_out/eagle3_search_20260907/quantization_maps.json', '/repo/quantization_maps.json'))

@app.function(image=future_image, gpu='A100-80GB', cpu=4, memory=32768, timeout=3600,
              max_containers=1, secrets=[modal.Secret.from_name('huggingface')],
              volumes={'/cache':cache, '/results':results})
def future_probe(stage, data_stage, phase, steps, max_tokens, limit, grid_stage, resume_stage, distill, all_projections,
                 topk_horizons='12', quantize='none', question_ids='', prompt_format='user_only', target='llama31_8b'):
    import os
    import shutil
    import subprocess
    import sys
    import time
    sys.path.insert(0, '/repo')
    from tools.sd_targets import get
    base = Path('/results')/get(target).results_root   # one results folder per target
    output = base/stage
    if output.exists() and phase not in ('topk', 'prepare_topk'):
        raise ValueError('Choose a fresh result stage; data can be reused separately')
    # top-k phases resume: finished questions are kept in <stage>/topk_parts/ and reused.
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile('/repo/tools/future_feature_probe.py',output/'source.py')
    command = ['python', '/repo/tools/future_feature_probe.py', '--phase', phase,
               '--output', str(output), '--data', str(base/data_stage), '--steps', str(steps),
               '--max-tokens', str(max_tokens), '--limit', str(limit)]
    if grid_stage:
        command += ['--grid', str(base/grid_stage)]
    if resume_stage:
        command += ['--resume', str(base/resume_stage/'checkpoint.pt')]
    if distill:
        command.append('--distill')
    if all_projections:
        command.append('--bank-all-projections')
    if phase in ('topk', 'prepare_topk'):
        command += ['--topk-horizons', topk_horizons]
    if quantize != 'none':
        command += ['--quantize', quantize]
    if question_ids:
        command += ['--question-ids', question_ids]
    if prompt_format != 'user_only':
        command += ['--prompt-format', prompt_format]
    if target != 'llama31_8b':
        command += ['--target', target]
    started = last_commit = time.monotonic()
    env = dict(os.environ, HF_HOME='/cache/huggingface', PYTHONUNBUFFERED='1', OMP_NUM_THREADS='2')
    try:
        with (output/'run.log').open('w') as log:
            process = subprocess.Popen(command, cwd='/repo', env=env, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True)
            for line in process.stdout:
                log.write(line); log.flush(); print(line, end='', flush=True)
                if time.monotonic()-last_commit > 60:
                    results.commit(); last_commit = time.monotonic()
            code = process.wait()
        if code:
            raise RuntimeError(f'Future feature experiment failed: {output}')
    finally:
        (output/'resource.json').write_text(json.dumps({'elapsed_seconds':time.monotonic()-started,
                                                       'command':command}, indent=2))
        results.commit()
    return json.loads((output/'summary.json').read_text())

@app.function(image=image, gpu="A100-80GB", cpu=4, memory=32768, timeout=3600,
              max_containers=1, secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/cache":cache,"/results":results})
def run(stage, question_ids, max_tokens, configs=None, smoke=False, oracle=False, precision='bf16', reference_stage='', verify_bound=0,
        maps='/repo/quantization_maps.json', typical='', no_baseline=False, prompt_format='system',
        target='llama31_8b', draft_rope_theta=0.0):
    import os
    import subprocess
    import sys
    import time
    sys.path.insert(0,'/repo')
    from tools.sd_targets import get
    spec = get(target)
    root = Path("/results")/spec.results_root   # one results folder per target
    output = root/stage
    output.mkdir(parents=True, exist_ok=True)
    # A completed reproduction should not reload or requantize 8B weights.
    from tools.eagle3_search import configurations
    expected = configs if configs else configurations()
    if smoke:
        expected = expected[:1] + [configurations()[6]]
    complete = []
    for config in expected:
        path = output/(config['name']+'.json')
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        matches = (data.get('status')=='complete' and data.get('config')==config
                   and data.get('precision')==precision and data.get('max_tokens')==max_tokens
                   and data.get('oracle_replay',False)==oracle
                   and data.get('prompt_format','system')==prompt_format
                   and data.get('target',get('llama31_8b').target)==spec.target
                   and data.get('typical')==(dict(zip(('temperature','threshold','alpha'),map(float,typical.split(','))))
                                             if typical else None)
                   and {r['question_id'] for r in data.get('records',[])}==set(map(int,question_ids.split(','))))
        if not matches:
            raise ValueError(f'Existing result differs from this request; choose a new stage: {path}')
        complete.append(path)
    if len(complete)==len(expected):
        return {'status':'reused','stage':stage,'configurations':len(complete)}
    command = ["python", "/repo/tools/eagle3_search.py", "--output", str(output),
               "--question-ids", question_ids, "--max-tokens", str(max_tokens)]
    if configs:
        (output/"configs.json").write_text(json.dumps(configs))
        command += ["--configs", str(output/"configs.json")]
    if smoke:
        command += ["--smoke"]
    if oracle:
        command += ['--oracle']
    command += ['--precision',precision,'--quantization-maps',maps]
    command += ['--verify-bound',str(verify_bound)]
    if typical:
        command += ['--typical',typical]
    if no_baseline:
        command += ['--no-baseline']
    command += ['--prompt-format', prompt_format]
    if target != 'llama31_8b':
        command += ['--target', target]
    if draft_rope_theta:
        command += ['--draft-rope-theta', str(draft_rope_theta)]
    if reference_stage:
        command += ['--reference-source',str(root/reference_stage)]
    started = time.monotonic()
    last_commit = started
    env = dict(os.environ, HF_HOME="/cache/huggingface", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2",
               TORCHINDUCTOR_CACHE_DIR='/cache/eagle3_inductor_checked')
    gpu = subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True).strip()
    with (output/"run.log").open("w") as log:
        process = subprocess.Popen(command, cwd="/repo", env=env, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True)
        for line in process.stdout:
            log.write(line); log.flush(); print(line, end="", flush=True)
            if time.monotonic()-last_commit >= 60:
                results.commit()
                last_commit = time.monotonic()
        code = process.wait()
    elapsed = time.monotonic()-started
    metadata = {"gpu":gpu, "elapsed_seconds":elapsed, "exit_code":code, "command":command,
                "estimated_resource_usd":elapsed*(.000694+4*.0000131+32*.00000222)}
    (output/"run_metadata.json").write_text(json.dumps(metadata,indent=2))
    results.commit()
    if code:
        raise RuntimeError(f"EAGLE-3 {stage} failed: {output}")
    return metadata

@app.function(image=image, gpu="A100-80GB", cpu=4, memory=32768, timeout=900,
              max_containers=1, secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/cache":cache,"/results":results})
def forecast_probe(stage, reference_stage, steps, max_tokens, jacobi_only=False):
    import os
    import subprocess
    output = Path('/results/eagle3_search_20260907')/stage
    if output.exists():
        raise ValueError('Choose a fresh stage; forecasting pilots must not overwrite prior results')
    output.mkdir(parents=True)
    reference = Path('/results/eagle3_search_20260907')/reference_stage
    if jacobi_only:
        evidence = json.loads((reference/'forecast.json').read_text())
        if evidence['status'] != 'complete' or not evidence['precision'].startswith('BF16'):
            raise ValueError('Jacobi requires completed matching BF16 reference generation')
    command = ['python', '/repo/tools/shared_backbone_probe.py', '--output', str(output),
               '--prompts', str(reference/('bf16_references.json' if jacobi_only else 'baselines.json')),
               '--steps', str(steps), '--max-tokens', str(max_tokens)]
    if jacobi_only:
        command.append('--jacobi-only')
    try:
        subprocess.run(command, cwd='/repo', check=True,
                       env=dict(os.environ, HF_HOME='/cache/huggingface', PYTHONUNBUFFERED='1'))
    finally:
        results.commit()
    return json.loads((output/('jacobi.json' if jacobi_only else 'forecast.json')).read_text())


@app.local_entrypoint()
def main(stage:str="screen", question_ids:str="81,91,101,111,121,131", max_tokens:int=128,
         configs_file:str="", smoke:bool=False, oracle:bool=False, precision:str='bf16', reference_stage:str='',verify_bound:int=0,
         timeout_seconds:int=3600, probe_steps:int=0, jacobi_only:bool=False,
         future_phase:str='', data_stage:str='', grid_stage:str='', limit_prompts:int=80, resume_stage:str='',
         future_distill:bool=False, bank_all_projections:bool=False, maps:str='/repo/quantization_maps.json',
         typical:str='', no_baseline:bool=False, prompt_format:str='system', topk_horizons:str='12',
         quantize:str='none', future_question_ids:str='', future_prompt_format:str='user_only',
         target:str='llama31_8b', draft_rope_theta:float=0.0):
    if future_phase:
        result = future_probe.with_options(timeout=timeout_seconds).remote(
            stage, data_stage, future_phase, probe_steps or 600, max_tokens, limit_prompts, grid_stage, resume_stage,
            future_distill,bank_all_projections,topk_horizons,quantize,future_question_ids,future_prompt_format,target)
        print(json.dumps(result, indent=2))
        return
    if probe_steps or jacobi_only:
        if target != 'llama31_8b':
            raise ValueError('The forecasting pilots are wired for the Llama target only')
        result = forecast_probe.with_options(timeout=timeout_seconds).remote(
            stage, reference_stage, probe_steps, max_tokens, jacobi_only)
        print(json.dumps({'status': result['status'], 'heldout': result.get('heldout')}, indent=2))
        return
    configs = json.loads(Path(configs_file).read_text()) if configs_file else None
    print(json.dumps(run.with_options(timeout=timeout_seconds).remote(
        stage,question_ids,max_tokens,configs,smoke,oracle,precision,reference_stage,verify_bound,maps,typical,no_baseline,
        prompt_format,target,draft_rope_theta),indent=2))
