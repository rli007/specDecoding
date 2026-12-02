"""One capped GPU allocation, existing cached image and private model/data volumes."""
import json
from pathlib import Path
import sys

import modal

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
app = modal.App("specdec-two-row-pilots")
cache = modal.Volume.from_name("specdecoding-hf-cache")
results = modal.Volume.from_name("specdecoding-results")
if modal.is_local():
    from scripts.run_eagle3_search_on_modal import future_image
    image = (future_image.add_local_file(HERE/"gpu_pilot.py", "/repo/gpu_pilot.py")
             .add_local_file(HERE/"cheap_fork.py", "/repo/cheap_fork.py")
             .add_local_file(HERE/"folded_repair.py", "/repo/folded_repair.py"))
else:
    # Only the local client constructs the cached image and uploads its file mounts.
    image = modal.Image.debian_slim(python_version="3.11")

@app.function(image=image, gpu="A100-80GB", cpu=2, memory=32768, max_containers=1,
              retries=0, timeout=1500, volumes={"/cache":cache.with_mount_options(read_only=True), "/results":results})
def run(phase):
    import os
    import sys
    import time
    os.environ.update(HF_HOME="/cache/huggingface", HF_MODULES_CACHE="/tmp/row-pilot-modules",
                      HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      OMP_NUM_THREADS="1", TOKENIZERS_PARALLELISM="false")
    sys.path.insert(0, "/repo")
    import gpu_pilot
    start = time.monotonic()
    saved = Path("/results/row_pilots_20261130")
    saved.mkdir(exist_ok=True)
    def save(key, obj):
        (saved/f"{key}.json").write_text(json.dumps(obj, indent=2)+"\n")
        results.commit()
    phase_outputs = {"both": ("fork_gpu","ffn_gpu"), "fork": ("fork_gpu",),
                     "ffn": ("ffn_gpu",), "repair": ("folded_gpu",)}
    already_done = all((saved/f"{key}.json").exists() for key in phase_outputs[phase])
    try:
        if not already_done:
            gpu_pilot.main(phase, saved, save)
    except Exception:
        save(f"resource_{phase}_failed_{time.time_ns()}", {"elapsed_seconds":time.monotonic()-start,"gpu":"A100-80GB"})
        raise
    if not already_done:
        save("resource_"+phase, {"elapsed_seconds":time.monotonic()-start,"gpu":"A100-80GB"})
    return {p.stem:json.loads(p.read_text()) for p in saved.glob("*.json")}

@app.function(image=image, cpu=1, memory=4096, timeout=240, retries=0, max_containers=1,
              volumes={"/cache":cache.with_mount_options(read_only=True),
                       "/results":results.with_mount_options(read_only=True)})
def cheap():
    import os
    import time
    os.environ.update(HF_HOME="/cache/huggingface", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
    sys.path.insert(0, "/repo")
    start = time.monotonic()
    from cheap_fork import score
    out = score()
    out["elapsed_seconds"] = time.monotonic()-start
    return out

@app.local_entrypoint()
def main(phase: str = "both"):
    if phase == "cheap":
        (HERE/"cheap_fork.json").write_text(json.dumps(cheap.remote(),indent=2)+"\n")
        return
    if phase not in ("both","fork","ffn","repair"):
        raise ValueError(phase)
    for name, obj in run.remote(phase).items():
        (HERE/(name+".json")).write_text(json.dumps(obj,indent=2)+"\n")
