"""Condition draft transitions on the first 2/4/8 target layers and price the split."""

import heapq
import json
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from common import archive, prefix_view
from depth import setup, records, TEST, VALID, FIT, ids_tensor, best_tree, accepted

CUTS = (0, 2, 4, 8, 16, 24)
WIDTHS = (32, 48, 64)
# One draft plus one full verification round at each width, in milliseconds.
COST = json.loads(Path(__file__).with_name("cost.json").read_text())
LAYER = {int(k): v for k, v in COST["layer"].items()}
ROUND = {int(k): v for k, v in COST["round"].items()}


def layer(n):
    if n in LAYER:
        return LAYER[n]
    a = max(k for k in LAYER if k < n)
    b = min(k for k in LAYER if k > n)
    return LAYER[a] + (n - a) / (b - a) * (LAYER[b] - LAYER[a])


def round_ms(k, n):
    return ROUND[n] + k * (layer(24) + layer(n - 24) - layer(n))


def probe(target, cache, p, root, ids, lp):
    base = best_tree(ids, lp, 23)
    paths = [()] + sorted(base, key=lambda t: (len(t), t))
    ix = {t: i for i, t in enumerate(paths)}
    mask = torch.zeros((24, p + 24), dtype=torch.bfloat16, device="cuda")
    mask[:, p:] = torch.finfo(mask.dtype).min
    for row, path in enumerate(paths):
        ancestors = [p + ix[path[:i]] for i in range(len(path) + 1)]
        mask[row, ancestors] = 0
    pos = ids_tensor([p + len(t) for t in paths])
    inp = ids_tensor([root] + [t[-1] for t in paths[1:]])
    out = target(
        inp,
        attention_mask=mask[None, None],
        position_ids=pos,
        cache_position=torch.arange(p, p + 24, device="cuda"),
        past_key_values=prefix_view(cache, p),
        use_cache=True,
        output_hidden_states=True,
    )
    d = [min(11, len(path)) for path in paths]
    candidates = torch.as_tensor(ids, device="cuda")[d]
    logits = out.logits[0].float()
    teacher = logits.log_softmax(-1).gather(1, candidates)
    hs = [out.hidden_states[k][0] for k in CUTS]
    return (
        paths,
        hs,
        out.hidden_states[-1][0],
        candidates,
        torch.as_tensor(lp, device="cuda")[d],
        teacher,
    )


def history(target, rec, exact):
    seq = rec["prompt_ids"] + rec["tokens"][:-1]
    if not exact:
        return target.model(ids_tensor(seq), use_cache=True).past_key_values
    cache = target.model(ids_tensor(rec["prompt_ids"]), use_cache=True).past_key_values
    for tok in rec["tokens"][:-1]:
        target.model(ids_tensor([tok]), past_key_values=cache, use_cache=True)
    return cache


def gather(target, top):
    source = defaultdict(list)
    for rec in records(FIT):
        q = rec["question_id"]
        cache = history(target, rec, False)
        dt = top[q]["h12"]
        for j in torch.linspace(0, len(rec["tokens"]) - 2, 12).long().unique().tolist():
            vals = probe(
                target,
                cache,
                len(rec["prompt_ids"]) + j,
                rec["tokens"][j],
                dt["ids"][j].tolist(),
                dt["logprobs"][j].float().tolist(),
            )
            paths, hs, y, ids, lp, t = vals
            keep = [i for i, path in enumerate(paths) if len(path) < 12]
            for name, x in list(zip(CUTS, hs)) + [
                ("y", y),
                ("ids", ids),
                ("lp", lp),
                ("teacher", t),
            ]:
                source[name].append(x[keep].cpu())
    return {k: torch.cat(v) for k, v in source.items()}


def rms(h):
    return F.rms_norm(h.float(), (h.shape[-1],))


def fit_heads(target, bank):
    # Store a compact projection of each output embedding. Each parent scores
    # only its 32 DFlash candidates. No extra full-vocabulary head at inference.
    y = bank["y"].cuda().float()
    mean = y.mean(0)
    _, _, basis = torch.pca_lowrank(y - mean, q=128, center=False, niter=3)
    vocab = target.lm_head.weight.float()
    table = vocab @ basis
    bias = vocab @ mean
    latent = (y - mean) @ basis
    ids, lp, teacher = [bank[key].cuda() for key in ("ids", "lp", "teacher")]
    tprob = teacher.softmax(-1)
    weight = teacher.logsumexp(-1).exp()
    heads = {}
    for k in CUTS:
        x = rms(bank[k].cuda())
        center = x.mean(0)
        x = x - center
        gram = x.T @ x
        gram.diagonal().add_(0.6 * gram.diagonal().mean())
        w = torch.linalg.solve(gram, x.T @ latent).requires_grad_()
        intercept = torch.zeros(128, device="cuda", requires_grad=True)
        alpha = torch.tensor(0.35, device="cuda", requires_grad=True)
        opt = torch.optim.AdamW([w, intercept, alpha], lr=0.00012)
        with torch.enable_grad():
            for _ in range(100):
                ix = torch.randint(len(y), (192,), device="cuda")
                logits = (
                    torch.einsum("br,bkr->bk", x[ix] @ w + intercept, table[ids[ix]])
                    + bias[ids[ix]]
                    + alpha * lp[ix]
                )
                ce = -(tprob[ix] * logits.log_softmax(-1)).sum(-1)
                loss = (ce * weight[ix]).sum() / weight[ix].sum().clamp_min(1e-8)
                opt.zero_grad()
                loss.backward()
                opt.step()
        heads[k] = (center, w.detach(), intercept.detach(), alpha.detach())
    return table, bias, heads


def growth(tree_paths, ixs, lps, conditional, truth):
    # The 24 already-processed nodes are retained. Select extra nodes in prefix
    # probability order, and evaluate against the reference only after selection.
    by_path = {
        path: conditional[j]
        for j, path in enumerate(tree_paths)
        if len(path) < len(ixs)
    }
    sort = {p: np.argsort(-scores, kind="stable") for p, scores in by_path.items()}
    base = set(tree_paths)
    nodes = set(base)
    heap = []

    def offer(parent, j, cost):
        depth = len(parent)
        if depth >= len(ixs) or j >= len(ixs[depth]):
            return
        rank = int(sort[parent][j]) if parent in sort else j
        scores = by_path.get(parent, lps[depth])
        child = parent + (ixs[depth][rank],)
        heapq.heappush(heap, (cost - float(scores[rank]), child, j, cost))

    offer((), 0, 0.0)
    out = {}
    while heap and len(nodes) < max(WIDTHS):
        c, path, j, pc = heapq.heappop(heap)
        if path not in nodes:
            nodes.add(path)
            if len(nodes) in WIDTHS:
                out[len(nodes)] = accepted(nodes, truth)
        offer(path, 0, c)
        offer(path[:-1], j + 1, pc)
    assert len(out) == len(WIDTHS)
    return out


@torch.no_grad()
def evaluate(target, top, models, rec):
    q = rec["question_id"]
    tokens = rec["tokens"]
    cache = history(target, rec, True)
    ids = top[q]["h12"]["ids"].tolist()
    lp = top[q]["h12"]["logprobs"].float().tolist()
    table, bias, heads = models
    # Simulate distinct free-running policies in chronological order. A shared
    # forward at a visited offset supplies all cuts and the full-depth diagnostic.
    policies = [(k, m, n) for k in (*CUTS, 32) for m in (0.5, 1.0) for n in WIDTHS]
    offsets = {key: 0 for key in policies}
    rounds = dict.fromkeys(policies, 0)
    plain = {n: 0 for n in (24, *WIDTHS)}
    plain_rounds = dict.fromkeys(plain, 0)
    calib = {str(k): [0, 0, 0] for k in ("draft", *CUTS, 32)}
    base_trace = []
    for j in range(len(tokens)):
        truth = tokens[j + 1 :]
        for n in plain:
            if plain[n] == j:
                t = best_tree(ids[j], lp[j], n - 1)
                jump = accepted(t, truth)
                if n == 24:
                    base_trace.append([j, jump])
                plain[n] += jump
                plain_rounds[n] += 1
        active = [key for key in policies if offsets[key] == j]
        # Use the same sampled baseline parent rows for diagnostic top-1 scores.
        diag = bool(base_trace and base_trace[-1][0] == j)
        if not active and not diag:
            continue
        p = len(rec["prompt_ids"]) + j
        paths, hs, _, candidates, old, teacher = probe(
            target, cache, p, tokens[j], ids[j], lp[j]
        )
        dmass = old.logsumexp(-1, keepdim=True).clamp(max=0.0)
        effective = {32: teacher.log_softmax(-1) + dmass}
        for k, h in zip(CUTS, hs):
            mu, w, b, a = heads[k]
            z = (rms(h) - mu) @ w + b
            logits = (
                torch.einsum("br,bkr->bk", z, table[candidates])
                + bias[candidates]
                + a * old
            )
            effective[k] = logits.log_softmax(-1) + dmass
        if diag:
            for k, score in [("draft", old), *effective.items()]:
                pred = candidates.gather(1, score.argmax(-1, keepdim=True))[
                    :, 0
                ].tolist()
                for z, path in enumerate(paths):
                    depth = len(path)
                    if (
                        depth < len(truth)
                        and path == tuple(truth[:depth])
                        and depth < 12
                    ):
                        correct = int(pred[z] == truth[depth])
                        stats = calib[str(k)]
                        stats[0] += correct
                        stats[1] += 1
                        stats[2] += int(truth[depth] in ids[j][depth])
        for k, m in {(k, m) for k, m, n in active}:
            prob = (
                (m * effective[k].exp() + (1 - m) * old.exp())
                .clamp_min(1e-30)
                .log()
                .cpu()
                .numpy()
            )
            jumps = growth(paths, ids[j], lp[j], prob, truth)
            for n in WIDTHS:
                key = (k, m, n)
                if offsets[key] == j:
                    offsets[key] += jumps[n]
                    rounds[key] += 1
    assert all(v == len(tokens) for v in [*offsets.values(), *plain.values()])
    return {
        "tokens": len(tokens),
        "rounds": {f"{k}_{m}_{n}": v for (k, m, n), v in rounds.items()},
        "plain": plain_rounds,
        "on_path_next": calib,
        "base_trace": base_trace,
    }


def run(save, have):
    if have("design") and all(have(f"policy_{q}") for q in VALID + TEST):
        return
    target, _, _, _, _ = setup()
    top = archive()
    with torch.no_grad():
        bank = gather(target, top)
    print("distillation rows", len(bank["y"]), flush=True)
    models = fit_heads(target, bank)
    save(
        "design",
        {
            "cuts": CUTS,
            "widths": WIDTHS,
            "fit": FIT,
            "validation": VALID,
            "test": TEST,
            "fit_rows": len(bank["y"]),
            "physical_round_ms": {
                f"{k}_{n}": round_ms(k, n)
                for k in (0, 2, 4, 8, 16, 24, 32)
                for n in WIDTHS
            },
        },
    )
    del bank
    for rec in records(VALID + TEST):
        q = rec["question_id"]
        if have(f"policy_{q}"):
            continue
        r = evaluate(target, top, models, rec)
        save(f"policy_{q}", r)
        print("policy", q, r["plain"], flush=True)
