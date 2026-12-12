"""Cards H39 and H02: score the tree picker on the fresh prompts, on Modal, so that the locked half never reaches the laptop.
Card H39 took its one look with it on 2026-12-10.  Every run needs the owner's yes: it spends money, and a run with --card is that card's one look.

    MODAL_PROFILE=ryan10035869 modal run --env main research/tree_picker_20261209/locked_modal.py --limit 4      # smoke: four OPEN prompts, recorded as no look
    MODAL_PROFILE=ryan10035869 modal run --env main research/tree_picker_20261209/locked_modal.py --card H39     # the look: both halves, locked is the headline

What one run does, with everything frozen in fresh.py (SCORED) and nothing fitted on the fresh prompts:
1. `look`, a CPU function, reads the collection of card H02 from the volume, fits the pickers on the old 80 prompts, and
   builds the 63 guesses the 1B reads at every position.
2. `ask_1b`, an A10 function, is helper_modal.ask: the 4-bit 1B looking back 128 tokens scores the guesses and adds its own.
3. `look` replays today's decoder, judge_look and suggest_1b_grow on the same prompts and returns numbers by half and by
   source.  Per-prompt results, the guesses and the 1B's scores stay on the volume, under the collection's tree_picker/.

Prices come from lab/price.py on the laptop and are passed in.  A card that has looked at the locked half is refused a second
look unless --again is given; the look is then validation tier (lab/PROTOCOL.md section 3).  What its runs cost: spend.json.
--reuse <folder> takes the guesses and the 1B's scores an earlier look saved on the volume (tree_picker/<folder>), so that a
second look differs from the first only in the scoring; it needs no GPU.
"""
from pathlib import Path
import json, sys
import modal

HERE = Path(__file__).resolve().parent
JOB = '/repo/research/tree_picker_20261209'
STAGE = '/results/eagle3_search_20260907/fresh_sphinx_topk_20261209'
CPU_RATE = 4*.0000131 + 32*.00000222                               # dollars a second: 4 CPU, 32 GiB (the formula in scripts/run_eagle3_search_on_modal.py)
GPU_RATE = .000306 + 2*.0000131 + 16*.00000222                     # A10 as recalled (not checked), 2 CPU, 16 GiB
app = modal.App('specdec-tree-picker-fresh')
cache = modal.Volume.from_name('specdecoding-hf-cache')
results = modal.Volume.from_name('specdecoding-results')
if modal.is_local():
    sys.path.insert(0, str(HERE.parents[1]))
    from scripts.run_eagle3_search_on_modal import future_image as image
    for name in ('harness.py', 'pickers.py', 'fresh.py', 'helper_modal.py', 'inputs/rounds.pt', 'inputs/text.npz', 'inputs/pool.pt', 'inputs/suggest_1b.npz'):
        image = image.add_local_file(HERE/name, f'{JOB}/{name}')
else:
    image = modal.Image.debian_slim(python_version='3.11')


@app.function(image=image, gpu='A10', cpu=2, memory=16384, timeout=1800, max_containers=1, volumes={'/cache': cache.with_mount_options(read_only=True)})
def ask_1b(blob):
    import time
    sys.path.insert(0, JOB)
    import helper_modal
    started = time.monotonic()
    return helper_modal.ask(blob, 4, 128, 0), time.monotonic() - started


@app.function(image=image, cpu=4, memory=32768, timeout=5400, max_containers=1, volumes={'/cache': cache, '/results': results})
def look(card, halves, limit, price, again, reuse):
    import datetime, io, os, time, types
    os.environ.update(HF_HOME='/cache/huggingface', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', OMP_NUM_THREADS='1')
    stub = types.ModuleType('price')                               # harness.py imports `price`; its numbers were computed on the laptop by lab/price.py
    stub.REFERENCE, stub.dflash_draft_ms, stub.verify_ms = price['basis'], (lambda basis, block: (price['draft_ms'],)), (lambda basis, n: (price['verify'][n],))
    stub.helper_ms = lambda basis, rows=64, cache_slots=256, log_softmax=True: (price['helper'][rows, cache_slots], 'compiled; passed in from the laptop')
    sys.modules['price'] = stub
    sys.path.insert(0, JOB)
    import numpy as np, torch
    import harness as h, pickers, fresh
    from transformers import AutoTokenizer
    started, stage = time.monotonic(), Path(STAGE)
    where = {r['question_id']: r for r in json.loads((stage/'resolved.json').read_text())}
    text = {q['question_id']: q['turns'][0] for q in map(json.loads, filter(str.strip, (stage/'prompts.jsonl').read_text().splitlines()))}
    log = stage/'looks.json'
    looks = json.loads(log.read_text()) if log.exists() else []
    before = [l for l in looks if l['card'] == card and 'locked' in l['halves']]
    if limit:
        halves = ['open']                                          # a smoke test never touches the locked half
    elif 'locked' in halves and before and not again:
        raise RuntimeError(f'card {card} has already looked at the locked half ({before[-1]["date"]}); pass --again to look a second time')
    want = [q for q in sorted(where) if where[q]['half'] in halves]
    if limit:
        by = {}
        for q in want:
            by.setdefault(where[q]['source'], []).append(q)
        want = sorted([by[s][j] for j in range(limit) for s in by if j < len(by[s])][:limit])
    records = torch.load(stage/'topk.pt', weights_only=True, map_location='cpu')['records']
    snapshot = sorted(Path('/cache/huggingface/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots').glob('*'))[-1]
    tok = AutoTokenizer.from_pretrained(str(snapshot), local_files_only=True)      # by folder, as pack_inputs.py does: by name it asks the hub
    new = fresh.prompts_from({q: records[q] for q in want}, {q: tok.encode(text[q], add_special_tokens=False) for q in want})
    if reuse:                                                      # the guesses and the 1B's scores an earlier look saved: only the scoring differs
        kept = stage/'tree_picker'/reuse
        pool, blob, gpu_seconds = torch.load(kept/'pool.pt', weights_only=True), (kept/'suggest_1b.npz').read_bytes(), 0.0
        assert all(p.q in pool for p in new), 'the saved guesses do not cover these prompts'
        pool = {p.q: pool[p.q] for p in new}
    else:
        pool = fresh.pools(new, h.PROMPTS)
        for p in new:
            pool[p.q]['prompt'] = list(map(int, tok.apply_chat_template([{'role': 'user', 'content': text[p.q]}], add_generation_prompt=True, tokenize=True, return_dict=False)))
        buf = io.BytesIO()
        torch.save(pool, buf)
        blob, gpu_seconds = ask_1b.remote(buf.getvalue())
    pool_seconds = 0.0 if reuse else time.monotonic() - started - gpu_seconds
    fresh.learn(pool, np.load(io.BytesIO(blob)))
    res = fresh.replays(new, h.PROMPTS)
    groups = {'both halves': list(range(len(new)))} if len(halves) > 1 else {}
    for i, p in enumerate(new):
        groups.setdefault(where[p.q]['half'], []).append(i)
        groups.setdefault(f"{where[p.q]['half']}, {where[p.q]['source']}", []).append(i)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%MZ')
    report = {'card': card, 'date': stamp, 'smoke': bool(limit), 'halves': halves, 'prompts': len(new), 'fitted_on': f'the {len(h.PROMPTS)} MT-Bench first turns',
              'basis': 'Llama-3.1-8B-Instruct, NF4 target, DFlash drafter, 32 GB/s; tokens by oracle replay, time a projection (target and drafter from lab/price.py; the 1B from pickers.helper_ms, not compiled); today is DDTree with 24 rows on the same prompts',
              'scoring': 'of 2026-12-11: the empty last round is charged as an ordinary round of each decoder; the 1B helper priced from its compiles (64 rows, 256-slot cache, log-softmax borrowed)',
              'helper_ms': {k: round(pickers.PICKERS[k].ms, 3) for k in fresh.SCORED}, 'reused_guesses_and_1b_scores_of': reuse or None,
              'scored': {k: {'rows_asked': v[0], 'stop': v[1], 'seeds': v[2]} for k, v in fresh.SCORED.items()}, 'looks_at_the_locked_half_before': len(before),
              'groups': fresh.report(res, groups), 'seconds': {'guesses': round(pool_seconds, 1), 'ask_1b': round(gpu_seconds, 1)}}
    keep = stage/'tree_picker'/(f'smoke_{stamp}' if limit else f'{card}_{stamp}')
    keep.mkdir(parents=True, exist_ok=True)
    if not reuse:
        torch.save(pool, keep/'pool.pt')
        (keep/'suggest_1b.npz').write_bytes(blob)
    (keep/'per_prompt.json').write_text(json.dumps({name: {p.q: d[i] for i, p in enumerate(new)} for name, d in res.items()}))
    report['seconds']['look'] = round(time.monotonic() - started, 1)
    (keep/'report.json').write_text(json.dumps(report, indent=1) + '\n')
    if not limit:
        log.write_text(json.dumps(looks + [{k: report[k] for k in ('card', 'date', 'halves', 'prompts', 'scored')}], indent=1) + '\n')
    results.commit()
    return report


@app.local_entrypoint()
def main(card: str = '', halves: str = 'locked,open', limit: int = 0, again: bool = False, reuse: str = ''):
    import time
    if not card and not limit:
        raise SystemExit('Name the card taking its one look (--card H39), or pass --limit 4 for a smoke test on open prompts.')
    sys.path.insert(0, str(HERE))
    import harness as h                                            # the prices: lab/price.py, on the laptop
    price = {'basis': str(h.BASIS), 'draft_ms': h.DRAFT_MS, 'verify': dict(h.VERIFY),
             'helper': {(64, slots): h.price.helper_ms(h.BASIS, 64, slots)[0] for slots in (256, 2048)}}
    started = time.monotonic()
    report = look.remote(card or 'smoke', halves.split(','), limit, price, again, reuse)
    wall = time.monotonic() - started
    print(json.dumps(report, indent=1))
    path = HERE/'spend.json'
    spend = json.loads(path.read_text())
    usd = round(wall*CPU_RATE + report['seconds']['ask_1b']*GPU_RATE, 2)
    spend['jobs'].append({'stage': f"locked_modal.py, {'smoke' if limit else 'card ' + card}", 'wall_seconds_from_the_laptop': round(wall, 1),
                          'ask_1b_seconds': report['seconds']['ask_1b'], 'estimated_usd': usd,
                          'rate_basis': 'CPU function 4 CPU and 32 GiB for the wall time; A10 function for the 1B, its start-up not counted'})
    spend['estimated_usd'] = round(spend['estimated_usd'] + usd, 2)
    path.write_text(json.dumps(spend, indent=1) + '\n')
    if not limit:
        nth = report['looks_at_the_locked_half_before'] + 1         # a later look never overwrites an earlier one's file
        (HERE/(f'fresh_look_{card}.json' if nth == 1 else f'fresh_look_{card}_look{nth}.json')).write_text(json.dumps(report, indent=1) + '\n')
