"""Card H34: small language models score the 63-guess trees of small_lm_pool.py.  One Modal A10; raw forward passes only.

    MODAL_PROFILE=ryan10035869 modal run --env main research/branch_judge_20261209/small_lm_modal.py --limit 2    # smoke
    MODAL_PROFILE=ryan10035869 modal run --env main research/branch_judge_20261209/small_lm_modal.py

For each model and prompt: one pass over question + answer, then one pass per round over its tree (several rounds in a
batch), where each guess sees the text up to the round's first word and its own branch only.  Saved, as log probabilities:
the drafter's 16 words of every slot after the true words so far (to train the judge), and after every guess of the tree.
Results go to run_logs/branch_judge_20261209/<model>.npz.
"""
from pathlib import Path
import io, sys
import modal

HERE = Path(__file__).resolve().parent
MODELS = {'llama32_1b': 'meta-llama/Llama-3.2-1B-Instruct', 'axcel_500m': 'Axcel7766/Llama3.1-8b-drafter-500m', 'axcel_340m': 'Axcel7766/Llama3.1-8b-drafter-340m'}
app = modal.App('specdec-branch-judge-small-lm')
cache = modal.Volume.from_name('specdecoding-hf-cache')
if modal.is_local():
    ROOT = HERE.parents[1]
    sys.path.insert(0, str(ROOT))
    from scripts.run_eagle3_search_on_modal import future_image as image
else:
    image = modal.Image.debian_slim(python_version='3.11')


@app.function(image=image, gpu='A10', cpu=2, memory=16384, timeout=1200, max_containers=1, volumes={'/cache': cache.with_mount_options(read_only=True)})
def score(blob, models, limit):
    import copy, os, time
    os.environ.update(HF_HOME='/cache/huggingface', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import numpy as np, torch
    from transformers import AutoModelForCausalLM
    t0 = time.time()
    pool = torch.load(io.BytesIO(blob), weights_only=True)
    qs = sorted(pool)[:limit or None]
    S, N, B = 12, 63, 16
    for name, repo in models.items():
        try:
            model = AutoModelForCausalLM.from_pretrained(repo, torch_dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa').eval()
        except Exception as exc:
            yield name, None, {'error': repr(exc)[:400]}
            continue
        cfg = model.config
        info = {'repo': repo, 'numbers': sum(p.numel() for p in model.parameters()), 'layers': cfg.num_hidden_layers, 'width': cfg.hidden_size, 'vocab': cfg.vocab_size, 'checked': 0, 'largest_gap': 0.0, 'same_top': 0}
        if cfg.vocab_size != 128256:
            yield name, None, {**info, 'error': 'other vocabulary'}
            continue
        save = {}
        with torch.no_grad():
            for q in qs:
                z = pool[q]
                p, T = len(z['prompt']), z['tokens']
                n = len(T) - 1
                cand = z['cand'].long().cuda()                                             # [n, S, 16]
                out = model(torch.tensor([z['prompt'] + T], device='cuda'), use_cache=True)
                past, L = out.past_key_values, p + len(T)
                lg = out.logits[0, p:].float().log_softmax(-1)                             # row i: the words after T[0..i]
                true = torch.full((n, S, 16), -50.0, device='cuda')
                for k in range(S):
                    m = len(T) - k - 1                                                     # offsets whose slot k lies inside the answer
                    if m > 0:
                        true[:m, k] = lg[k:k + m].gather(1, cand[:m, k])
                par, dep, wrd = z['parent'].long().cuda(), z['depth'].long().cuda(), z['word'].long().cuda()
                # which guesses each guess may see: itself and its ancestors
                anc = torch.eye(N, dtype=torch.bool, device='cuda').repeat(n, 1, 1)
                for i in range(N):
                    has = par[:, i] >= 0
                    rows = torch.nonzero(has)[:, 0]
                    anc[rows, i] |= anc[rows, par[rows, i]]
                after = torch.full((n, N, 16), -50.0, device='cuda')
                for s in range(0, n, B):
                    o = torch.arange(s, min(n, s + B), device='cuda')
                    see = (torch.arange(L, device='cuda')[None] <= (p + o)[:, None])[:, None].expand(-1, N, -1)
                    ok = torch.cat([see, anc[o]], 2)
                    mask = torch.zeros(ok.shape, dtype=torch.bfloat16, device='cuda').masked_fill(~ok, torch.finfo(torch.bfloat16).min)[:, None]
                    c = copy.deepcopy(past)
                    c.batch_repeat_interleave(len(o))
                    pos = (p + o)[:, None] + dep[o]
                    h = model(wrd[o], past_key_values=c, attention_mask=mask, position_ids=pos, cache_position=torch.arange(L, L + N, device='cuda'), use_cache=True).logits
                    lp = h.float().log_softmax(-1)
                    d = dep[o].clamp(max=S - 1)                                            # a guess at depth d is followed by slot d
                    cc = cand[o].gather(1, d[..., None].expand(-1, -1, 16))
                    after[o] = lp.gather(2, cc)
                    # guesses on the true branch must agree with the plain pass
                    for j, off in enumerate(o.tolist()):
                        if off % 10:
                            continue
                        for i in range(N):
                            path, x = [], i
                            while x >= 0:
                                path.append(int(wrd[off, x]))
                                x = int(par[off, x])
                            path = path[::-1]
                            if path == T[off + 1:off + 1 + len(path)] and off + len(path) < len(T):
                                a, b_ = lp[j, i], lg[off + len(path)]
                                info['checked'] += 1
                                info['largest_gap'] = max(info['largest_gap'], float((a.exp() - b_.exp()).abs().max()))
                                info['same_top'] += int(a.argmax() == b_.argmax())
                save[f'true_{q}'], save[f'after_{q}'] = true.half().cpu().numpy(), after.half().cpu().numpy()
        info['seconds'] = round(time.time() - t0, 1)
        buf = io.BytesIO()
        np.savez_compressed(buf, **save)
        yield name, buf.getvalue(), info
        del model
        torch.cuda.empty_cache()


@app.local_entrypoint()
def main(limit: int = 0, only: str = ''):
    import json
    folder = ROOT/'run_logs/branch_judge_20261209'
    models = {k: v for k, v in MODELS.items() if not only or k in only.split(',')}
    done = {}
    for name, blob, info in score.remote_gen((folder/'pool.pt').read_bytes(), models, limit):
        print(name, info, len(blob) if blob else 0, flush=True)
        done[name] = info
        if blob and not limit:
            (folder/f'{name}.npz').write_bytes(blob)
    if not limit:
        (HERE/'small_lm_run.json').write_text(json.dumps(done, indent=1) + '\n')
