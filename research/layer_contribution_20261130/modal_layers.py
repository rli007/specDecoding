from pathlib import Path
import json
import sys
import modal

HERE = Path(__file__).resolve().parent
app = modal.App("specdec-layer-contribution")
cache = modal.Volume.from_name("specdecoding-hf-cache")
results = modal.Volume.from_name("specdecoding-results")
if modal.is_local():
    ROOT = HERE.parents[1]
    sys.path.insert(0, str(ROOT))
    from scripts.run_eagle3_search_on_modal import future_image

    image = future_image
    for f in ["common.py", "causal.py", "branch.py", "cost.json", "taps.py"]:
        image = image.add_local_file(HERE / f, "/repo/" + f)
    for f in ["depth.py", "protocol.json"]:
        image = image.add_local_file(
            HERE.parent / "sphinx_quality_20261130" / f, "/repo/" + f
        )
    image = image.add_local_file(
        HERE.parent / "row_pilots_20261130/gpu_pilot.py", "/repo/gpu_pilot.py"
    )
else:
    image = modal.Image.debian_slim(python_version="3.11")


@app.function(
    image=image,
    gpu="A100-80GB",
    cpu=2,
    memory=32768,
    timeout=1550,
    retries=0,
    max_containers=1,
    volumes={"/cache": cache.with_mount_options(read_only=True), "/results": results},
)
def experiment(phase):
    import os

    os.environ.update(
        HF_HOME="/cache/huggingface",
        HF_MODULES_CACHE="/tmp/layer-modules",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1",
    )
    sys.path.insert(0, "/repo")
    folder = Path("/results/layer_contribution_20261130") / phase
    folder.mkdir(parents=True, exist_ok=True)

    def save(key, obj):
        (folder / (key + ".json")).write_text(
            json.dumps(obj, separators=(",", ":")) + "\n"
        )
        results.commit()

    def have(key):
        return (folder / (key + ".json")).exists()

    if phase == "causal":
        import causal

        causal.run(save, have)
    elif phase == "branch":
        import branch

        branch.run(save, have)
    elif phase == "taps":
        import taps

        taps.run(save, have)
    return {p.stem: json.loads(p.read_text()) for p in folder.glob("*.json")}


@app.local_entrypoint()
def main(phase: str = "causal"):
    if phase not in ("causal", "branch", "taps"):
        raise ValueError(phase)
    obj = experiment.remote(phase)
    (HERE / (phase + ".json")).write_text(json.dumps(obj, separators=(",", ":")) + "\n")
