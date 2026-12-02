from pathlib import Path
import json
import sys
import modal

HERE=Path(__file__).resolve().parent
app=modal.App("specdec-sphinx-quality-root-tree")
if modal.is_local():
    sys.path.insert(0,str(HERE.parents[1]))
    from scripts.run_eagle3_search_on_modal import future_image
    image=(future_image.add_local_file(HERE/"root_tree.py","/repo/root_tree.py")
           .add_local_file(HERE/"protocol.json","/repo/protocol.json")
           .add_local_file(HERE.parent/"row_pilots_20261130/gpu_pilot.py","/repo/gpu_pilot.py"))
else:
    image=modal.Image.debian_slim(python_version="3.11")
results=modal.Volume.from_name("specdecoding-results")

@app.function(image=image,cpu=1,memory=6144,timeout=240,retries=0,max_containers=1,
              volumes={"/results":results.with_mount_options(read_only=True)})
def trial():
    sys.path.insert(0,"/repo")
    from root_tree import run
    return run()

@app.local_entrypoint()
def main():
    (HERE/"root_tree.json").write_text(json.dumps(trial.remote(), indent=2)+"\n")
