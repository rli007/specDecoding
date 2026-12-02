"""Decision trajectories and position-local interventions on pristine quantized KV."""

import torch
from depth import TEST, setup, records, ids_tensor, best_tree, accepted
from common import archive, prefix_view


def labels(rec, lists):
    tokens = rec["tokens"]
    # Classify each predicted edge from real round starts; the last edge out of
    # each committed path starts the next round as its correction token.
    label = {}
    off = 0
    while off < len(tokens):
        t = best_tree(
            lists["ids"][off].tolist(), lists["logprobs"][off].float().tolist(), 23
        )
        jump = accepted(t, tokens[off + 1 :])
        for j in range(off + 1, min(off + jump, len(tokens))):
            label[j] = "accepted"
        if off + jump < len(tokens):
            label[off + jump] = "boundary"
        off += jump
    label[0] = "prefill"
    assert len(label) == len(tokens)
    return [label[i] for i in range(len(tokens))]


def treatments():
    names = ["control"]
    scales = [torch.ones(32, 2)]
    for i in range(32):
        for part, word in enumerate(("attn", "ffn")):
            scale = torch.ones(32, 2)
            scale[i, part] = 0.5
            scales.append(scale)
            names.append(f"{word}_{i}")
    for i in range(0, 32, 4):
        scale = torch.ones(32, 2)
        scale[i : i + 4] = 0.5
        scales.append(scale)
        names.append(f"band_{i}")
    return names, torch.stack(scales).cuda().bfloat16()


def intervene(model, cache, token, p, scales):
    b = len(scales)
    handles = []

    def hook(scale):
        def scale_output(_module, _args, out):
            return out * scale[:, None, None]

        return scale_output

    for i, layer in enumerate(model.model.layers):
        handles.append(
            layer.self_attn.o_proj.register_forward_hook(hook(scales[:, i, 0]))
        )
        handles.append(layer.mlp.register_forward_hook(hook(scales[:, i, 1])))
    try:
        logits = (
            model(
                torch.full((b, 1), token, device="cuda"),
                past_key_values=prefix_view(cache, p, b),
                use_cache=True,
                logits_to_keep=1,
            )
            .logits[:, 0]
            .float()
        )
    finally:
        for h in handles:
            h.remove()
    lp = logits.log_softmax(-1)
    ref = lp[0]
    winner, other = logits[0].topk(2).indices.tolist()
    margin = logits[:, winner] - logits[:, other]
    return {
        "control": int(logits[0].argmax()),
        "margin": float(margin[0]),
        "kl": ((ref.exp() * (ref - lp)).sum(-1)).tolist(),
        "margin_loss": (margin[0] - margin).tolist(),
        "flips": (logits.argmax(-1) != logits[0].argmax()).int().tolist(),
    }


@torch.no_grad()
def run(save, have):
    if have("treatments") and all(have(f"trace_{q}") for q in TEST):
        return
    target, _, _, _, _ = setup()
    topk = archive()
    names, scales = treatments()
    save("treatments", names)
    for rec in records(TEST):
        q = rec["question_id"]
        if have(f"trace_{q}"):
            continue
        tokens = rec["tokens"]
        edge = labels(rec, topk[q]["h12"])
        # Balance the two classes within prompt. A short prompt may supply fewer.
        chosen = set()
        for label in ("accepted", "boundary"):
            idx = [i for i, e in enumerate(edge) if e == label]
            chosen.update(
                idx[j]
                for j in torch.linspace(0, len(idx) - 1, min(12, len(idx)))
                .round()
                .long()
                .tolist()
            )
        hidden = []
        direct = []
        cases = []
        out = target(
            ids_tensor(rec["prompt_ids"]),
            use_cache=True,
            output_hidden_states=True,
            logits_to_keep=1,
        )
        cache = out.past_key_values
        for j, tok in enumerate(tokens):
            if j:
                p = len(rec["prompt_ids"]) + j - 1
                if j in chosen:
                    case = intervene(target, cache, tokens[j - 1], p, scales)
                    case.update(index=j, kind=edge[j])
                    cases.append(case)
                out = target(
                    ids_tensor([tokens[j - 1]]),
                    past_key_values=cache,
                    use_cache=True,
                    output_hidden_states=True,
                    logits_to_keep=1,
                )
            direct.append(int(out.logits[0, -1].argmax()))
            # HF returns the normalized last hidden state; apply the norm only
            # to intermediate residuals when reading them through the same head.
            hidden.append(torch.stack([h[0, -1] for h in out.hidden_states[1:]]))
        hidden = torch.stack(hidden)
        lens = []
        fixed_margins = []
        for i in range(32):
            predictions = []
            margins = []
            for s in range(0, len(tokens), 32):
                chunk = hidden[s : s + 32]
                h = chunk[:, i]
                if i < 31:
                    h = target.model.norm(h)
                pred = target.lm_head(h).float()
                final = target.lm_head(chunk[:, -1]).float()
                # Keep the final pair fixed across all depths.
                top2 = final.topk(2, -1).indices
                margin = pred.gather(1, top2)
                margins.extend((margin[:, 0] - margin[:, 1]).tolist())
                predictions.extend(pred.argmax(-1).tolist())
            lens.append(predictions)
            fixed_margins.append(margins)
        save(
            f"trace_{q}",
            {
                "edge": edge,
                "sequential": direct,
                "archived": tokens,
                "lens": lens,
                "fixed_margin": fixed_margins,
                "counterfactuals": cases,
            },
        )
        print(
            "trace",
            q,
            len(tokens),
            len(cases),
            "archive matches",
            sum(a == b for a, b in zip(tokens, direct)),
            flush=True,
        )
