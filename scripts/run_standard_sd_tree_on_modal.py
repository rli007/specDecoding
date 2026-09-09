"""A100 rank collection and finalist rollouts using existing remote traces."""
import json
from pathlib import Path
import modal

ROOT=Path(__file__).resolve().parents[1]
COMPILER=ROOT/"scratch/standard_sd_search_20260907/voyager-compiler"
CAMPAIGN="standard_sd_tree_search_20260907"
MODELS={"jack160":"JackFram/llama-160m","jack68":"JackFram/llama-68m", "llama1b":"meta-llama/Llama-3.2-1B"}
image=(modal.Image.debian_slim(python_version="3.12").apt_install("git","graphviz")
       .pip_install_from_pyproject(str(COMPILER/"pyproject.toml"))
       .add_local_dir(COMPILER,"/opt/voyager-compiler",copy=True,ignore=[".git","build","**/__pycache__","**/*.pyc"])
       .run_commands("python -m pip install --no-deps -e /opt/voyager-compiler")
       .add_local_dir(ROOT/"tools","/repo/tools",ignore=["**/__pycache__"])
       .add_local_dir(ROOT/"decoders","/repo/decoders",ignore=["**/__pycache__"]))
app=modal.App("standard-sd-tree-search")
cache=modal.Volume.from_name("specdecoding-hf-cache")
results=modal.Volume.from_name("specdecoding-results")

@app.function(image=image,gpu="A100-80GB",cpu=4,memory=32768,timeout=3600,max_containers=4,
              secrets=[modal.Secret.from_name("huggingface")],volumes={"/cache":cache,"/results":results})
def run(key,phase="collect",selection=None,turn_limit=0):
    import os
    import subprocess
    import time
    base=Path("/results")/CAMPAIGN/key
    base.mkdir(parents=True,exist_ok=True)
    rank_file=base/"ranks.json"
    if phase=="collect":
        source=Path("/results/standard_sd_search_20260907")/f"{key}_mxnf4_int6_kivi_turns10/agreement.json"
        destination=base
        output=rank_file
        if output.exists() and json.loads(output.read_text()).get("status")=="complete":
            return {"status":"reused","path":str(output)}
    else:
        source=rank_file
        destination=base/"validation"/(selection["name"]+f"_turns{turn_limit or 10}")
        destination.mkdir(parents=True,exist_ok=True)
        output=destination/"validation.json"
        if output.exists() and json.loads(output.read_text()).get("status")=="passed":
            return {"status":"reused","path":str(output)}
        (destination/"selection.json").write_text(json.dumps({"finalists":[selection]}))
    command=["python","/repo/tools/standard_sd_tree_search.py",phase,"--agreement",str(source),
        "--output",str(output),"--draft-model",MODELS[key],"--voyager-root","/opt/voyager-compiler",
        "--turn-limit",str(turn_limit)]
    if selection:
        command += ["--selection",str(destination/"selection.json"),"--policy",selection["name"]]
    env=dict(os.environ,HF_HOME="/cache/huggingface",PYTHONUNBUFFERED="1",OMP_NUM_THREADS="2",MKL_NUM_THREADS="2")
    gpu=subprocess.check_output(["nvidia-smi","--query-gpu=name","--format=csv,noheader"],text=True).strip()
    print(key,gpu,flush=True)
    started=time.monotonic()
    with (destination/"run.log").open("w") as log:
        process=subprocess.Popen(command,cwd="/repo",env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in process.stdout:
            log.write(line);log.flush();print(f"[{key}] {line}",end="",flush=True)
        code=process.wait()
    elapsed=time.monotonic()-started
    metadata={"key":key,"phase":phase,"gpu":gpu,"elapsed_seconds":elapsed,"exit_code":code,
              "estimated_resource_usd":elapsed*(.000694+4*.0000131+32*.00000222),"command":command}
    (destination/"run_metadata.json").write_text(json.dumps(metadata,indent=2))
    results.commit()
    if code: raise RuntimeError(f"Failed {key} {phase}; see {destination}")
    return metadata

@app.local_entrypoint()
def main(keys:str="jack160,llama1b,jack68",phase:str="collect",selection_file:str="",policies:str="",turn_limit:int=0):
    jobs=[]
    if phase=="collect": jobs=[(key,phase,None,turn_limit) for key in keys.split(",")]
    else:
        selection=json.loads(Path(selection_file).read_text())
        wanted=set(policies.split(",")) if policies else {selection["training_selected"]["name"]}
        for item in selection["finalists"]:
            if item["name"] in wanted:
                # Only public rank topology and controller settings are passed;
                # no prompts, tokens or local agreement traces leave the machine.
                shape={k:item[k] for k in ("name","paths","adaptive") if k in item}
                jobs += [(key,phase,shape,turn_limit) for key in keys.split(",")]
    for value in run.starmap(jobs): print(json.dumps(value,indent=2),flush=True)
