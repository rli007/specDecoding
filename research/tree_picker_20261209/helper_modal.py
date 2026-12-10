"""Card H39, run 2026-12-09 (81 seconds of one Modal A10).  Llama 3.2 1B (4 bits, looks back 128 words) scores the saved guesses AND suggests its own next tokens.

Why: under perfect picking the drafter's list is the limit (its top 16 misses 12% of the tokens tried).  The 1B already
computes its own favourites after every guess, at no extra time, and they are thrown away.  Saved here: its top 16.

    MODAL_PROFILE=ryan10035869 modal run --env main research/tree_picker_20261209/helper_modal.py --limit 2     # smoke
    MODAL_PROFILE=ryan10035869 modal run --env main research/tree_picker_20261209/helper_modal.py               # about $0.10

Writes inputs/suggest_1b.npz: after_<q> [position, guess, 16] and true_<q> [position, slot, 16], the scores of the drafter's
top 16 as in squeezed_1b.npz; and own_ids_<q>, own_lp_<q> [position, guess, 16] with ownt_ids_<q>, ownt_lp_<q> [position, 16],
the 1B's own best after each guess and after each true word.  Needs the owner's yes: it spends money.
A copy is kept at run_logs/branch_judge_20261209/suggest_b4_m128.npz, which pack_inputs.py copies back.
"""
from pathlib import Path
import io, sys
import modal

HERE = Path(__file__).resolve().parent
app = modal.App('specdec-tree-picker-suggest')
cache = modal.Volume.from_name('specdecoding-hf-cache')
if modal.is_local():
    ROOT = HERE.parents[1]
    sys.path.insert(0, str(ROOT))
    from scripts.run_eagle3_search_on_modal import future_image as image
else:
    image = modal.Image.debian_slim(python_version='3.11')


def ask(blob, bits, memory, limit):
    """The work, as a plain function, so that locked_modal.py can run it on prompts of its own."""
    import copy, os
    os.environ.update(HF_HOME='/cache/huggingface', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import numpy as np, torch
    from transformers import AutoModelForCausalLM
    pool = torch.load(io.BytesIO(blob), weights_only=True)
    S, N, B = 12, 63, 16
    low = torch.finfo(torch.bfloat16).min
    model = AutoModelForCausalLM.from_pretrained('meta-llama/Llama-3.2-1B-Instruct', dtype=torch.bfloat16, device_map='cuda', attn_implementation='sdpa').eval()

    def rounded(w):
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

    save = {}
    with torch.no_grad():
        for k, m in model.named_modules():
            if isinstance(m, torch.nn.Linear) and not k.endswith('lm_head'):
                m.weight.data = rounded(m.weight.data)
        model.model.embed_tokens.weight.data = rounded(model.model.embed_tokens.weight.data)
        model.lm_head.weight = model.model.embed_tokens.weight
        for q in sorted(pool)[:limit or None]:
            z = pool[q]
            p, T = len(z['prompt']), z['tokens']
            n, L = len(T) - 1, p + len(T)
            cand, at = z['cand'].long().cuda(), torch.arange(L, device='cuda')
            plain = (at[None] <= at[:, None]) & ((at[None] > at[:, None] - memory) | (at[None] == 0))
            mask = torch.zeros(plain.shape, dtype=torch.bfloat16, device='cuda').masked_fill(~plain, low)[None, None]
            res = model(torch.tensor([z['prompt'] + T], device='cuda'), attention_mask=mask, use_cache=True)
            past, lg = res.past_key_values, res.logits[0, p:].float().log_softmax(-1)
            true = torch.full((n, S, 16), -50.0, device='cuda')
            for k in range(S):
                m = len(T) - k - 1
                if m > 0:
                    true[:m, k] = lg[k:k + m].gather(1, cand[:m, k])
            own = lg.topk(16)
            par, dep, wrd = z['parent'].long().cuda(), z['depth'].long().cuda(), z['word'].long().cuda()
            anc = torch.eye(N, dtype=torch.bool, device='cuda').repeat(n, 1, 1)
            for i in range(N):
                rows = torch.nonzero(par[:, i] >= 0)[:, 0]
                anc[rows, i] |= anc[rows, par[rows, i]]
            after, oid, olp = torch.full((n, N, 16), -50.0, device='cuda'), torch.zeros((n, N, 16), dtype=torch.int32), torch.zeros((n, N, 16))
            for s in range(0, n, B):
                o = torch.arange(s, min(n, s + B), device='cuda')
                pos = (p + o)[:, None] + dep[o]
                see = (at[None] <= (p + o)[:, None])[:, None].expand(-1, N, -1) & ((at[None, None] > pos[..., None] - memory) | (at[None, None] == 0))
                ok = torch.cat([see, anc[o]], 2)
                mask = torch.zeros(ok.shape, dtype=torch.bfloat16, device='cuda').masked_fill(~ok, low)[:, None]
                c = copy.deepcopy(past)
                c.batch_repeat_interleave(len(o))
                lp = model(wrd[o], past_key_values=c, attention_mask=mask, position_ids=pos, cache_position=torch.arange(L, L + N, device='cuda'), use_cache=True).logits.float().log_softmax(-1)
                d = dep[o].clamp(max=S - 1)
                after[o] = lp.gather(2, cand[o].gather(1, d[..., None].expand(-1, -1, 16)))
                best = lp.topk(16)
                oid[o.cpu()], olp[o.cpu()] = best.indices.int().cpu(), best.values.cpu()
            save.update({f'true_{q}': true.half().cpu().numpy(), f'after_{q}': after.half().cpu().numpy(), f'own_ids_{q}': oid.numpy(), f'own_lp_{q}': olp.half().numpy(),
                         f'ownt_ids_{q}': own.indices.int().cpu().numpy(), f'ownt_lp_{q}': own.values.half().cpu().numpy()})
    buf = io.BytesIO()
    np.savez_compressed(buf, **save)
    return buf.getvalue()


@app.function(image=image, gpu='A10', cpu=2, memory=16384, timeout=900, max_containers=1, volumes={'/cache': cache.with_mount_options(read_only=True)})
def score(blob, bits, memory, limit):
    return ask(blob, bits, memory, limit)


@app.local_entrypoint()
def main(limit: int = 0, bits: int = 4, memory: int = 128):
    blob = score.remote((HERE/'inputs/pool.pt').read_bytes(), bits, memory, limit)
    print(len(blob)/1e6, 'MB')
    if not limit:
        (HERE/'inputs/suggest_1b.npz').write_bytes(blob)
