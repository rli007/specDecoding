"""Modal entry point for card H32.  One A100; small JSON files are copied here, drafter lists stay on the results volume.

    MODAL_PROFILE=ryan10035869 modal run --env main research/flip_rate_20261209/modal_flips.py --smoke
    MODAL_PROFILE=ryan10035869 modal run --env main research/flip_rate_20261209/modal_flips.py
"""
from pathlib import Path
import json
import sys
import time
import modal

HERE = Path(__file__).resolve().parent
STAGE = 'flip_rate_20261209'
app = modal.App('specdec-flip-rate')
cache = modal.Volume.from_name('specdecoding-hf-cache')
results = modal.Volume.from_name('specdecoding-results')
if modal.is_local():
    ROOT = HERE.parents[1]
    sys.path.insert(0, str(ROOT))
    from scripts.run_eagle3_search_on_modal import future_image

    quality = HERE.parent/'sphinx_quality_20261130'
    image = (future_image.add_local_file(HERE/'flips.py', '/repo/flips.py')
             .add_local_file(HERE.parent/'target_input_bits_20261201/input_bits.py', '/repo/input_bits.py')
             .add_local_file(HERE.parent/'exact_tree_verify_20261201/exact_tree.py', '/repo/exact_tree.py')
             .add_local_file(quality/'depth.py', '/repo/depth.py')
             .add_local_file(quality/'live.py', '/repo/live.py')
             .add_local_file(quality/'protocol.json', '/repo/protocol.json')
             .add_local_file(ROOT/'decoders/medusa_speculative_decoder.py', '/repo/decoders/medusa_speculative_decoder.py')
             .add_local_file(ROOT/'decoders/first_principles_speculative_decoder.py', '/repo/decoders/first_principles_speculative_decoder.py')
             .add_local_file(HERE.parent/'row_pilots_20261130/gpu_pilot.py', '/repo/gpu_pilot.py'))
else:
    image = modal.Image.debian_slim(python_version='3.11')


@app.function(image=image, gpu='A100-80GB', cpu=2, memory=40960, timeout=1700, retries=0, max_containers=1,
              volumes={'/cache': cache.with_mount_options(read_only=True), '/results': results})
def experiment(jobs, answers):
    import os

    os.environ.update(HF_HOME='/cache/huggingface', HF_MODULES_CACHE='/tmp/bits-modules', HF_HUB_OFFLINE='1',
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

    import flips

    flips.run(save, have, jobs, answers, folder, started + 1600)
    save(f'resource_{int(time.time())}', {'jobs': len(jobs), 'elapsed_seconds': round(time.monotonic() - started, 1), 'gpu': 'A100-80GB'})
    return {p.stem: json.loads(p.read_text()) for p in folder.glob('*.json')}


@app.local_entrypoint()
def main(smoke: bool = False):
    import torch

    rec = torch.load(ROOT/'run_logs/dflash_topk_20261112/topk.pt', weights_only=True, map_location='cpu')['records']
    answers = {str(q): [int(x) for x in r['tokens']] for q, r in rec.items()}
    qs = sorted(int(q) for q in answers)
    jobs = [('T1', 85), ('T1', 107), ('T0', 107)] if smoke else [('T1', q) for q in qs]          # T0 dropped: past the approved cost
    folder = HERE/'runs_gpu'
    folder.mkdir(parents=True, exist_ok=True)
    for key, obj in experiment.remote(jobs, answers).items():
        (folder/(key + '.json')).write_text(json.dumps(obj, separators=(',', ':')) + '\n')
    print('wrote', len(list(folder.glob('T*.json'))), 'prompt files to', folder)
