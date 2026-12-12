"""Card H37: Llama 3.2 1B, squeezed several ways, scores the saved 63-guess trees.  One Modal A10; raw forward passes only.

    MODAL_PROFILE=ryan10035869 modal run --env main research/branch_judge_20261209/chooser_modal.py --limit 2    # smoke
    MODAL_PROFILE=ryan10035869 modal run --env main research/branch_judge_20261209/chooser_modal.py

A version is (bits, layers, memory).  Bits: every linear layer's numbers rounded in groups of 32 to the nearest of
2 x (2^(bits-1) - 1) + 1 evenly spaced values, the spacing chosen for least squared error; the shared word table and output
head keep 4 bits.  Layers: 16, or fewer by dropping from the middle.  Memory: each word sees only the last `memory` words
and the first one (0 = all), in the plain pass and in the tree pass alike.  Saved in the form of small_lm_modal.py, one file a
version, in run_logs/branch_judge_20261209/chooser_<version>.npz.
"""
from pathlib import Path
import io, sys
import modal

HERE = Path(__file__).resolve().parent
REPO = 'meta-llama/Llama-3.2-1B-Instruct'
VERSIONS = {'b16': (16, 16, 0), 'b4': (4, 16, 0), 'b3': (3, 16, 0), 'b2': (2, 16, 0), 'b4_m128': (4, 16, 128), 'b4_m64': (4, 16, 64), 'b4_m32': (4, 16, 32),
            'b4_l14': (4, 14, 0), 'b4_l12': (4, 12, 0), 'b4_l8': (4, 8, 0), 'b3_m64': (3, 16, 64), 'b3_m32': (3, 16, 32), 'b3_l14_m64': (3, 14, 64)}
app = modal.App('specdec-branch-judge-chooser')
cache = modal.Volume.from_name('specdecoding-hf-cache')
if modal.is_local():
    ROOT = HERE.parents[1]
    sys.path.insert(0, str(ROOT))
    from scripts.run_eagle3_search_on_modal import future_image as image
else:
    image = modal.Image.debian_slim(python_version='3.11')


@app.function(image=image, gpu='A10', cpu=2, memory=16384, timeout=1800, max_containers=1, volumes={'/cache': cache.with_mount_options(read_only=True)})
def score(blob, versions, limit):
    import copy, os, time
    os.environ.update(HF_HOME='/cache/huggingface', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import numpy as np, torch
    from transformers import AutoModelForCausalLM
    t0 = time.time()
    pool = torch.load(io.BytesIO(blob), weights_only=True)
    qs = sorted(pool)[:limit or None]
    S, N, B = 12, 63, 16
    low = torch.finfo(torch.bfloat16).min

    @torch.no_grad()
    def rounded(w, bits):
        top = 2**(bits - 1) - 1
        g = w.float().reshape(-1, 32)
        peak = g.abs().amax(1, keepdim=True).clamp(min=1e-9)
        best, err = torch.zeros_like(g), torch.full((len(g), 1), float('inf'), device=g.device)
        for f in torch.linspace(.35, 1.05, 15).tolist():
            step = peak*f/top
            q = (g/step).round().clamp(-top, top)*step
            e = ((q - g)**2).sum(1, keepdim=True)
            best, err = torch.where(e < err, q, best), torch.minimum(e, err)
        return best.reshape(w.shape).to(w.dtype)

    for name, (bits, layers, memory) in versions.items():
        t1 = time.time()
        model = AutoModelForCausalLM.from_pretrained(REPO, dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa').eval()
        if bits < 16:
            for k, m in model.named_modules():
                if isinstance(m, torch.nn.Linear) and not k.endswith('lm_head'):
                    m.weight.data = rounded(m.weight.data, bits)
            model.model.embed_tokens.weight.data = rounded(model.model.embed_tokens.weight.data, 4)
            model.lm_head.weight = model.model.embed_tokens.weight
        if layers < 16:
            out = 16 - layers
            first = 8 - out//2
            keep = [i for i in range(16) if not first <= i < first + out]
            model.model.layers = torch.nn.ModuleList([model.model.layers[i] for i in keep])
            for i, layer in enumerate(model.model.layers):
                layer.self_attn.layer_idx = i
            model.config.num_hidden_layers = len(keep)
        info = {'bits': bits, 'layers': layers, 'memory': memory, 'checked': 0, 'same_top': 0, 'largest_gap': 0.0}
        save = {}
        with torch.no_grad():
            for q in qs:
                z = pool[q]
                p, T = len(z['prompt']), z['tokens']
                n = len(T) - 1
                cand = z['cand'].long().cuda()
                L = p + len(T)
                at = torch.arange(L, device='cuda')
                plain = at[None] <= at[:, None]
                if memory:
                    plain &= (at[None] > at[:, None] - memory) | (at[None] == 0)
                mask = torch.zeros(plain.shape, dtype=torch.bfloat16, device='cuda').masked_fill(~plain, low)[None, None]
                res = model(torch.tensor([z['prompt'] + T], device='cuda'), attention_mask=mask, use_cache=True)
                past = res.past_key_values
                lg = res.logits[0, p:].float().log_softmax(-1)
                true = torch.full((n, S, 16), -50.0, device='cuda')
                for k in range(S):
                    m = len(T) - k - 1
                    if m > 0:
                        true[:m, k] = lg[k:k + m].gather(1, cand[:m, k])
                par, dep, wrd = z['parent'].long().cuda(), z['depth'].long().cuda(), z['word'].long().cuda()
                anc = torch.eye(N, dtype=torch.bool, device='cuda').repeat(n, 1, 1)
                for i in range(N):
                    rows = torch.nonzero(par[:, i] >= 0)[:, 0]
                    anc[rows, i] |= anc[rows, par[rows, i]]
                after = torch.full((n, N, 16), -50.0, device='cuda')
                for s in range(0, n, B):
                    o = torch.arange(s, min(n, s + B), device='cuda')
                    pos = (p + o)[:, None] + dep[o]                                        # [b, N]
                    see = (at[None] <= (p + o)[:, None])[:, None].expand(-1, N, -1)
                    if memory:
                        see = see & ((at[None, None] > pos[..., None] - memory) | (at[None, None] == 0))
                    ok = torch.cat([see, anc[o]], 2)
                    mask = torch.zeros(ok.shape, dtype=torch.bfloat16, device='cuda').masked_fill(~ok, low)[:, None]
                    c = copy.deepcopy(past)
                    c.batch_repeat_interleave(len(o))
                    h = model(wrd[o], past_key_values=c, attention_mask=mask, position_ids=pos, cache_position=torch.arange(L, L + N, device='cuda'), use_cache=True).logits
                    lp = h.float().log_softmax(-1)
                    d = dep[o].clamp(max=S - 1)
                    after[o] = lp.gather(2, cand[o].gather(1, d[..., None].expand(-1, -1, 16)))
                    for j, off in enumerate(o.tolist()):                                   # guesses on the true branch must match the plain pass
                        if off % 20:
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
                                info['same_top'] += int(a.argmax() == b_.argmax())
                                info['largest_gap'] = max(info['largest_gap'], float((a.exp() - b_.exp()).abs().max()))
                save[f'true_{q}'], save[f'after_{q}'] = true.half().cpu().numpy(), after.half().cpu().numpy()
        info['seconds'] = round(time.time() - t1, 1)
        buf = io.BytesIO()
        np.savez_compressed(buf, **save)
        yield name, buf.getvalue(), info
        del model
        torch.cuda.empty_cache()


@app.local_entrypoint()
def main(limit: int = 0, only: str = ''):
    import json
    folder = ROOT/'run_logs/branch_judge_20261209'
    versions = {k: v for k, v in VERSIONS.items() if not only or k in only.split(',')}
    out = HERE/'chooser_run.json'
    done = json.loads(out.read_text()) if out.exists() else {}
    for name, blob, info in score.remote_gen((folder/'pool.pt').read_bytes(), versions, limit):
        print(name, info, len(blob), flush=True)
        if not limit:
            done[name] = info
            (folder/f'chooser_{name}.npz').write_bytes(blob)
            out.write_text(json.dumps(done, indent=1) + '\n')
