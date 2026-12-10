"""Modal entry point for card H13.  One A100; results are written to the results volume and copied here.

    MODAL_PROFILE=ryan10035869 modal run --env main research/weight_sparse_verify_20261201/modal_run.py --limit 2
    MODAL_PROFILE=ryan10035869 modal run --env main research/weight_sparse_verify_20261201/modal_run.py

The first version of the experiment (2 prompts, bfloat16 logits, no low-rank selectors) is kept as phase
`target` on the volume and under smoke/ here; `target_v2` is the version the README reports.

The raw per-prompt traces are copied to run_logs/weight_sparse_verify_20261201/<phase>/ (gitignored, this machine
only; the Modal volume keeps the other copy).  analyze.py turns them into the tables the README quotes.
"""
from pathlib import Path
import json
import sys
import time
import modal

HERE = Path(__file__).resolve().parent
STAGE = 'weight_sparse_verify_20261201'
app = modal.App('specdec-weight-sparse-verify')
cache = modal.Volume.from_name('specdecoding-hf-cache')
results = modal.Volume.from_name('specdecoding-results')
if modal.is_local():
    ROOT = HERE.parents[1]
    sys.path.insert(0, str(ROOT))
    from scripts.run_eagle3_search_on_modal import future_image

    image = future_image
    for f in ['sparse_ffn.py']:
        image = image.add_local_file(HERE/f, '/repo/' + f)
    image = image.add_local_file(HERE.parent/'layer_contribution_20261130/common.py', '/repo/common.py')
    for f in ['depth.py', 'protocol.json']:
        image = image.add_local_file(HERE.parent/'sphinx_quality_20261130'/f, '/repo/' + f)
    image = image.add_local_file(HERE.parent/'row_pilots_20261130/gpu_pilot.py', '/repo/gpu_pilot.py')
else:
    image = modal.Image.debian_slim(python_version='3.11')


@app.function(image=image, gpu='A100-80GB', cpu=2, memory=32768, timeout=3300, retries=0, max_containers=1,
              volumes={'/cache': cache.with_mount_options(read_only=True), '/results': results})
def experiment(phase, limit):
    import os

    os.environ.update(HF_HOME='/cache/huggingface', HF_MODULES_CACHE='/tmp/sparse-modules', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1')
    sys.path.insert(0, '/repo')
    folder = Path('/results')/STAGE/phase
    folder.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    def save(key, obj):
        (folder/(key + '.json')).write_text(json.dumps(obj, separators=(',', ':')) + '\n')
        results.commit()

    def have(key):
        return (folder/(key + '.json')).exists()

    if phase == 'target_v2':
        import sparse_ffn

        assert str(folder) == sparse_ffn.FOLDER, (folder, sparse_ffn.FOLDER)
        questions = sparse_ffn.VALID + sparse_ffn.TEST
        if limit:
            questions = questions[:limit]
        sparse_ffn.run(save, have, questions)
    elif phase == 'union':
        import sparse_ffn

        folder = Path(sparse_ffn.FOLDER)                           # shares the main phase's fitted directions
        questions = sparse_ffn.VALID + [q for q in sparse_ffn.TEST if q % 10 == 2]
        if limit:
            questions = questions[:limit]
        sparse_ffn.run_union(save, have, questions)
    else:
        raise ValueError(phase)
    elapsed = time.monotonic() - started
    save('resource_' + str(int(time.time())), {'phase': phase, 'limit': limit, 'elapsed_seconds': elapsed, 'gpu': 'A100-80GB'})
    return {p.stem: json.loads(p.read_text()) for p in folder.glob('*.json')}


@app.local_entrypoint()
def main(phase: str = 'target_v2', limit: int = 0):
    out = experiment.remote(phase, limit)
    folder = HERE.parents[1]/'run_logs'/STAGE/('target_v2' if phase == 'union' else phase)
    folder.mkdir(parents=True, exist_ok=True)
    for key, obj in out.items():
        (folder/(key + '.json')).write_text(json.dumps(obj, separators=(',', ':')) + '\n')
    print('wrote', len(out), 'files to', folder)
