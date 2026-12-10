"""Put the Qwen3 targets and drafters on the Modal weight volume from a CPU container, so no GPU time is spent downloading.

    MODAL_PROFILE=ryan10035869 modal run research/family_sweep_20261209/modal_prefetch.py
"""
from pathlib import Path
import sys

import modal

ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path('/repo')
image = (modal.Image.debian_slim(python_version='3.11').pip_install('huggingface_hub==0.36.0')
         .add_local_file(ROOT/'tools/sd_targets.py', '/repo/tools/sd_targets.py'))
app = modal.App('specdec-prefetch')
cache = modal.Volume.from_name('specdecoding-hf-cache')


@app.function(image=image, cpu=2, memory=4096, timeout=1800, volumes={'/cache': cache})
def fetch(keys):
    import os
    os.environ['HF_HOME'] = '/cache/huggingface'
    sys.path.insert(0, '/repo')
    from huggingface_hub import snapshot_download
    from tools.sd_targets import get
    for key in keys:
        t = get(key)
        for repo, revision, patterns in ((t.target, t.target_revision, None), (t.dflash, t.dflash_revision, None),
                                         (t.eagle, t.eagle_revision, ['config.json', 'pytorch_model.bin'])):
            path = Path(snapshot_download(repo, revision=revision, allow_patterns=patterns, ignore_patterns=['assets/*']))
            print(key, repo, revision[:8], f'{sum(f.stat().st_size for f in path.rglob("*") if f.is_file())/1e9:.2f} GB', flush=True)
        cache.commit()


@app.local_entrypoint()
def main(targets: str = 'qwen3_8b,qwen3_4b'):
    fetch.remote(targets.split(','))
