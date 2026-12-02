"""Run the depth pilots once on an A100; price inference separately with Voyager."""
from pathlib import Path
import sys
import json
import modal

HERE=Path(__file__).resolve().parent
app=modal.App("specdec-sphinx-quality-depth")
cache=modal.Volume.from_name("specdecoding-hf-cache")
results=modal.Volume.from_name("specdecoding-results")
if modal.is_local():
    sys.path.insert(0,str(HERE.parents[1]))
    from scripts.run_eagle3_search_on_modal import future_image
    image=(future_image.add_local_file(HERE/"depth.py","/repo/depth.py")
           .add_local_file(HERE/"attention_fold.py","/repo/attention_fold.py")
           .add_local_file(HERE/"live.py","/repo/live.py")
           .add_local_file(HERE.parents[1]/"decoders/medusa_speculative_decoder.py","/repo/decoders/medusa_speculative_decoder.py")
           .add_local_file(HERE.parents[1]/"decoders/first_principles_speculative_decoder.py","/repo/decoders/first_principles_speculative_decoder.py")
           .add_local_file(HERE/"protocol.json","/repo/protocol.json")
           .add_local_file(HERE.parent/"row_pilots_20261130/gpu_pilot.py","/repo/gpu_pilot.py"))
else:
    image=modal.Image.debian_slim(python_version="3.11")

@app.function(image=image,gpu="A100-80GB",cpu=2,memory=32768,max_containers=1,timeout=1800,retries=0,
              volumes={"/cache":cache.with_mount_options(read_only=True),"/results":results})
def pilot(phase):
    import os
    os.environ.update(HF_HOME="/cache/huggingface",HF_MODULES_CACHE="/tmp/depth-modules",
                      HF_HUB_OFFLINE="1",TRANSFORMERS_OFFLINE="1",OMP_NUM_THREADS="1")
    sys.path.insert(0,"/repo")
    import depth
    folder=Path("/results/sphinx_quality_20261130")
    folder.mkdir(exist_ok=True)
    def save(key,obj):
        (folder/(key+".json")).write_text(json.dumps(obj)+"\n")
        results.commit()
    def have(key):
        return (folder/(key+".json")).exists()
    if phase=="attention":
        import attention_fold
        attention_fold.run(save,have,depth.protocol["removed_ffns"])
    elif phase=="live":
        import live
        live.run(save,have,json.loads((folder/"selection.json").read_text()))
    else:
        depth.run(save,have)
    def belongs(key):
        if key.startswith("live_"):
            return phase=="live"
        if key.startswith("attention_"):
            return phase=="attention"
        return phase=="depth"
    return {p.stem:json.loads(p.read_text()) for p in folder.glob("*.json") if belongs(p.stem)}

@app.local_entrypoint()
def main(phase: str = "depth"):
    if phase not in ("depth","live","attention"):
        raise ValueError(phase)
    ans=pilot.remote(phase)
    (HERE/(phase+"_results.json")).write_text(json.dumps(ans,indent=2)+"\n")
