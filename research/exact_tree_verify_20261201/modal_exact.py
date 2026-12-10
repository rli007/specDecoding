"""Modal entry point for card H01.  One A100; results go to the results volume and are copied here.

    MODAL_PROFILE=ryan10035869 modal run --env main research/exact_tree_verify_20261201/modal_exact.py
"""
from pathlib import Path
import json
import sys
import time
import modal

HERE = Path(__file__).resolve().parent
STAGE = 'exact_tree_verify_20261201'
app = modal.App('specdec-exact-tree-verify')
cache = modal.Volume.from_name('specdecoding-hf-cache')
results = modal.Volume.from_name('specdecoding-results')
if modal.is_local():
    ROOT = HERE.parents[1]
    sys.path.insert(0, str(ROOT))
    from scripts.run_eagle3_search_on_modal import future_image

    quality = HERE.parent/'sphinx_quality_20261130'
    image = (future_image.add_local_file(HERE/'exact_tree.py', '/repo/exact_tree.py')
             .add_local_file(quality/'depth.py', '/repo/depth.py')
             .add_local_file(quality/'live.py', '/repo/live.py')
             .add_local_file(quality/'protocol.json', '/repo/protocol.json')
             .add_local_file(ROOT/'decoders/medusa_speculative_decoder.py', '/repo/decoders/medusa_speculative_decoder.py')
             .add_local_file(ROOT/'decoders/first_principles_speculative_decoder.py', '/repo/decoders/first_principles_speculative_decoder.py')
             .add_local_file(HERE.parent/'row_pilots_20261130/gpu_pilot.py', '/repo/gpu_pilot.py'))
else:
    image = modal.Image.debian_slim(python_version='3.11')


@app.function(image=image, gpu='A100-80GB', cpu=2, memory=32768, timeout=3000, retries=0, max_containers=1,
              volumes={'/cache': cache.with_mount_options(read_only=True), '/results': results})
def experiment():
    import os

    os.environ.update(HF_HOME='/cache/huggingface', HF_MODULES_CACHE='/tmp/exact-modules', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1')
    sys.path.insert(0, '/repo')
    folder = Path('/results')/STAGE
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def save(key, obj):
        (folder/(key + '.json')).write_text(json.dumps(obj, separators=(',', ':')) + '\n')
        results.commit()

    def have(key):
        return (folder/(key + '.json')).exists()

    import exact_tree

    exact_tree.run(save, have)
    save('resource_' + str(int(time.time())), {'elapsed_seconds': time.monotonic() - started, 'gpu': 'A100-80GB'})
    return {p.stem: json.loads(p.read_text()) for p in folder.glob('*.json')}


@app.local_entrypoint()
def main():
    out = experiment.remote()
    folder = HERE/'runs'
    folder.mkdir(parents=True, exist_ok=True)
    for key, obj in out.items():
        (folder/(key + '.json')).write_text(json.dumps(obj, separators=(',', ':')) + '\n')
    print('wrote', len(out), 'files to', folder)
