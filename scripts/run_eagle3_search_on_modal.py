"""Resident A100 EAGLE-3 sweep; upload source code and public configuration only."""
import json
from pathlib import Path
import modal

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b"
image = (modal.Image.debian_slim(python_version="3.11").apt_install("git")
    .pip_install("numpy<2", "torch==2.6.0", "transformers==4.53.1", "accelerate==0.26.0",
                 "sentencepiece==0.1.99", "protobuf==3.20.3", "fschat==0.2.31", "shortuuid")
    .run_commands("git clone https://github.com/SafeAILab/EAGLE.git /opt/EAGLE")
    .run_commands(f"git -C /opt/EAGLE checkout {COMMIT}")
    .run_commands("pip install --no-deps -e /opt/EAGLE")
    .add_local_file(ROOT/"tools/eagle3_search.py", "/repo/tools/eagle3_search.py")
    .add_local_file(ROOT/"tools/eagle3_quantization.py", "/repo/tools/eagle3_quantization.py")
    .add_local_file(ROOT/"tools/eagle3_early_stop.py", "/repo/tools/eagle3_early_stop.py")
    .add_local_file(ROOT/"voyager_out/eagle3_search_20260907/quantization_maps.json", "/repo/quantization_maps.json"))
app = modal.App("eagle3-sphinx-search")
cache = modal.Volume.from_name("specdecoding-hf-cache")
results = modal.Volume.from_name("specdecoding-results")

@app.function(image=image, gpu="A100-80GB", cpu=4, memory=32768, timeout=3600,
              max_containers=1, secrets=[modal.Secret.from_name("huggingface")],
              volumes={"/cache":cache,"/results":results})
def run(stage, question_ids, max_tokens, configs=None, smoke=False, oracle=False, precision='bf16', reference_stage='', verify_bound=0):
    import os
    import subprocess
    import time
    output = Path("/results/eagle3_search_20260907")/stage
    output.mkdir(parents=True, exist_ok=True)
    # A completed reproduction should not reload or requantize 8B weights.
    import sys
    sys.path.insert(0,'/repo')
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
    command += ['--precision',precision,'--quantization-maps','/repo/quantization_maps.json']
    command += ['--verify-bound',str(verify_bound)]
    if reference_stage:
        command += ['--reference-source',str(Path('/results/eagle3_search_20260907')/reference_stage)]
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

@app.local_entrypoint()
def main(stage:str="screen", question_ids:str="81,91,101,111,121,131", max_tokens:int=128,
         configs_file:str="", smoke:bool=False, oracle:bool=False, precision:str='bf16', reference_stage:str='',verify_bound:int=0):
    configs = json.loads(Path(configs_file).read_text()) if configs_file else None
    print(json.dumps(run.remote(stage,question_ids,max_tokens,configs,smoke,oracle,precision,reference_stage,verify_bound),indent=2))
