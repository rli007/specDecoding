"""Collect reusable wrong-branch scores from already resident public models/traces."""
import json
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parents[1]
COMPILER=ROOT/'scratch/standard_sd_search_20260907/voyager-compiler'
COMMIT='67a0e907f02c8af29ec4061187e786fb89b97d23'
PAIRS={'jack160':('llama2_7b','JackFram/llama-160m'),
       'llama1b':('llama31_8b','meta-llama/Llama-3.2-1B')}
image=(modal.Image.debian_slim(python_version='3.12').apt_install('git','graphviz')
       .pip_install_from_pyproject(str(COMPILER/'pyproject.toml'))
       .add_local_dir(COMPILER,'/opt/voyager-compiler',copy=True,
                      ignore=['.git','build','**/__pycache__','**/*.pyc'])
       .run_commands('python -m pip install --no-deps -e /opt/voyager-compiler')
       .add_local_dir(ROOT/'tools','/repo/tools',ignore=['**/__pycache__'])
       .add_local_dir(ROOT/'decoders','/repo/decoders',ignore=['**/__pycache__']))
cache=modal.Volume.from_name('specdecoding-hf-cache')
results=modal.Volume.from_name('specdecoding-results')

app=modal.App('standard-sd-causal-stopping')


@app.function(image=image,gpu='A100-80GB',cpu=4,memory=32768,timeout=2400,
              max_containers=1,secrets=[modal.Secret.from_name('huggingface')],
              volumes={'/cache':cache,'/results':results})
def collect(key):
    import os,subprocess,time
    if key not in ('jack160','llama1b'):raise ValueError(key)
    source=Path('/results/standard_sd_search_20260907')/f'{key}_mxnf4_int6_kivi_turns10/agreement.json'
    if not source.exists():raise FileNotFoundError(source)
    output=Path('/results/standard_sd_stopping_20260907')/key
    output.mkdir(parents=True,exist_ok=True)
    dest=output/'branches.json'
    if dest.exists() and json.loads(dest.read_text()).get('status')=='complete':
        return {'status':'reused','path':str(dest)}
    cmd=['python','/repo/tools/standard_sd_stopping.py','collect','--agreement',str(source),
         '--output',str(dest),'--draft-model',PAIRS[key][1],'--voyager-root','/opt/voyager-compiler']
    env=dict(os.environ,HF_HOME='/cache/huggingface',PYTHONUNBUFFERED='1',OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    started=time.monotonic()
    with (output/'run.log').open('w') as log:
        proc=subprocess.Popen(cmd,env=env,cwd='/repo',stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        last=started
        for line in proc.stdout:
            log.write(line);log.flush();print(line,end='',flush=True)
            if time.monotonic()-last>60:results.commit();last=time.monotonic()
        code=proc.wait()
    elapsed=time.monotonic()-started
    meta={'exit_code':code,'elapsed_seconds':elapsed,'command':cmd,'voyager_commit':COMMIT,
          'estimated_resource_usd':elapsed*(.000694+4*.0000131+32*.00000222),
          'estimate_excludes':'startup, build, storage; uses campaign resource rates'}
    (output/'run_metadata.json').write_text(json.dumps(meta,indent=2)+'\n');results.commit()
    if code:raise RuntimeError(f'Collection failed: {output}')
    return meta


@app.local_entrypoint()
def main(keys:str='jack160,llama1b'):
    for key in keys.split(','):print(json.dumps(collect.remote(key),indent=2))
