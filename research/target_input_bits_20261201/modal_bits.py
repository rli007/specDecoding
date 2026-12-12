"""Modal entry point for card H18.  A100s; results go to the results volume and the small JSON files are copied here.

    MODAL_PROFILE=ryan10035869 modal run --env main research/target_input_bits_20261201/modal_bits.py --only 85
    MODAL_PROFILE=ryan10035869 modal run --env main research/target_input_bits_20261201/modal_bits.py

The full run covers the 8 validation prompts (ids ending 5) and the 40 test prompts (ids ending 0, 2, 6, 7, 9),
split over three containers.  Per-prompt results are written to research/target_input_bits_20261201/runs_gpu/.
The drafter lists (about 2 MB per prompt) stay on the volume under target_input_bits_20261201/lists/.
"""
from pathlib import Path
import json
import sys
import time
import modal

HERE = Path(__file__).resolve().parent
STAGE = 'target_input_bits_20261201'
QUESTIONS = [q for q in range(81, 161) if q % 10 in (0, 2, 5, 6, 7, 9)]
app = modal.App('specdec-target-input-bits')
cache = modal.Volume.from_name('specdecoding-hf-cache')
results = modal.Volume.from_name('specdecoding-results')
if modal.is_local():
    ROOT = HERE.parents[1]
    sys.path.insert(0, str(ROOT))
    from scripts.run_eagle3_search_on_modal import future_image

    quality = HERE.parent/'sphinx_quality_20261130'
    image = (future_image.add_local_file(HERE/'input_bits.py', '/repo/input_bits.py')
             .add_local_file(HERE.parent/'exact_tree_verify_20261201/exact_tree.py', '/repo/exact_tree.py')
             .add_local_file(quality/'depth.py', '/repo/depth.py')
             .add_local_file(quality/'live.py', '/repo/live.py')
             .add_local_file(quality/'protocol.json', '/repo/protocol.json')
             .add_local_file(ROOT/'decoders/medusa_speculative_decoder.py', '/repo/decoders/medusa_speculative_decoder.py')
             .add_local_file(ROOT/'decoders/first_principles_speculative_decoder.py', '/repo/decoders/first_principles_speculative_decoder.py')
             .add_local_file(HERE.parent/'row_pilots_20261130/gpu_pilot.py', '/repo/gpu_pilot.py'))
else:
    image = modal.Image.debian_slim(python_version='3.11')


@app.function(image=image, gpu='A100-80GB', cpu=2, memory=40960, timeout=5400, retries=0, max_containers=3,
              volumes={'/cache': cache.with_mount_options(read_only=True), '/results': results})
def experiment(questions):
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
        results.reload()
        return (folder/(key + '.json')).exists()

    import input_bits

    input_bits.run(save, have, questions)
    save(f'resource_{int(time.time())}_q{questions[0]}', {'questions': questions, 'elapsed_seconds': time.monotonic() - started,
                                                          'gpu': 'A100-80GB', 'cpu': 2, 'memory_mib': 40960})
    results.reload()
    wanted = [f'q{q}' for q in questions]
    return {p.stem: json.loads(p.read_text()) for p in folder.glob('*.json') if p.stem in wanted or p.stem.startswith('resource_')}


@app.local_entrypoint()
def main(only: str = '', shards: int = 3):
    questions = [int(q) for q in only.split(',')] if only else QUESTIONS
    parts = [questions[i::shards] for i in range(min(shards, len(questions)))]
    folder = HERE/'runs_gpu'
    folder.mkdir(parents=True, exist_ok=True)
    count = 0
    for out in experiment.map(parts):
        for key, obj in out.items():
            (folder/(key + '.json')).write_text(json.dumps(obj, separators=(',', ':')) + '\n')
            count += 1
    print('wrote', count, 'files to', folder)
