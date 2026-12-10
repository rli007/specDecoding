"""Modal entry point for card H10 (mechanisms d and e).  One A100; results go to the results volume and are copied here.

    MODAL_PROFILE=ryan10035869 modal run --env main research/draft_economy_20261201/modal_draft.py --limit 1
    MODAL_PROFILE=ryan10035869 modal run --env main research/draft_economy_20261201/modal_draft.py

The per-prompt results are small and are written to research/draft_economy_20261201/drafter/ (tracked).
"""
from pathlib import Path
import json
import sys
import time
import modal

HERE = Path(__file__).resolve().parent
STAGE = 'draft_economy_20261201'
app = modal.App('specdec-draft-economy')
cache = modal.Volume.from_name('specdecoding-hf-cache')
results = modal.Volume.from_name('specdecoding-results')
if modal.is_local():
    ROOT = HERE.parents[1]
    sys.path.insert(0, str(ROOT))
    from scripts.run_eagle3_search_on_modal import future_image

    image = future_image.add_local_file(HERE/'drafter.py', '/repo/drafter.py')
    image = image.add_local_file(HERE.parent/'layer_contribution_20261130/common.py', '/repo/common.py')
    for f in ['depth.py', 'protocol.json']:
        image = image.add_local_file(HERE.parent/'sphinx_quality_20261130'/f, '/repo/' + f)
    image = image.add_local_file(HERE.parent/'row_pilots_20261130/gpu_pilot.py', '/repo/gpu_pilot.py')
else:
    image = modal.Image.debian_slim(python_version='3.11')


@app.function(image=image, gpu='A100-80GB', cpu=2, memory=32768, timeout=3300, retries=0, max_containers=1,
              volumes={'/cache': cache.with_mount_options(read_only=True), '/results': results})
def experiment(limit, combo=False):
    import os

    os.environ.update(HF_HOME='/cache/huggingface', HF_MODULES_CACHE='/tmp/draft-modules', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1')
    sys.path.insert(0, '/repo')
    folder = Path('/results')/STAGE/'drafter'
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def save(key, obj):
        (folder/(key + '.json')).write_text(json.dumps(obj, separators=(',', ':')) + '\n')
        results.commit()

    def have(key):
        return (folder/(key + '.json')).exists()

    import drafter

    questions = drafter.VALID + [q for q in drafter.TEST if q % 10 in (2, 6)]
    if limit:
        questions = questions[:limit]
    (drafter.run_combo if combo else drafter.run)(save, have, questions)
    save('resource_' + str(int(time.time())), {'limit': limit, 'elapsed_seconds': time.monotonic() - started, 'gpu': 'A100-80GB'})
    return {p.stem: json.loads(p.read_text()) for p in folder.glob('*.json')}


@app.local_entrypoint()
def main(limit: int = 0, combo: bool = False):
    out = experiment.remote(limit, combo)
    folder = HERE/'drafter'
    folder.mkdir(parents=True, exist_ok=True)
    for key, obj in out.items():
        (folder/(key + '.json')).write_text(json.dumps(obj, separators=(',', ':')) + '\n')
    print('wrote', len(out), 'files to', folder)
