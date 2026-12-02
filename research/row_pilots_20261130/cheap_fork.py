"""Estimate ten branch descendants from an early target state and a small key/value table."""
import math
from pathlib import Path

import torch
from torch.nn.functional import normalize
from gpu_pilot import BASE, FIT, LLAMA, TEST, accepted, best_tree


def score():
    import json
    from huggingface_hub import snapshot_download

    torch.manual_seed(417)
    torch.set_num_threads(1)
    snapshot = Path(snapshot_download(LLAMA.dflash, revision=LLAMA.dflash_revision, local_files_only=True))
    config = json.loads((snapshot / "config.json").read_text())
    topk = torch.load(BASE / "future_sphinx_topk_20261113/topk.pt", weights_only=True)["records"]
    projection = torch.randn(4096, 128) / math.sqrt(4096)

    def keys(q):
        rec = torch.load(BASE / "future_data_sphinx_20261113" / f"{q}.pt", weights_only=True)
        start = len(rec["prompt_ids"])
        # State after consuming this anchor token. The final generated token was never fed back.
        x = rec["features"][0, start:, :4096].float()
        assert len(x) == len(topk[q]["tokens"])-1
        return normalize(x @ projection)

    train_keys = torch.cat([keys(q) for q in FIT])
    # Distill archived DFlash top-8 marginals refreshed at each training anchor.
    train_ids = torch.cat([topk[q]["h12"]["ids"][:-1,:10,:8] for q in FIT])
    train_probs = torch.cat([topk[q]["h12"]["logprobs"][:-1,:10,:8].float().exp() for q in FIT])
    results = {}
    for q in TEST:
        record = topk[q]
        tokens = record["tokens"]
        block = record["h12"]
        ids = block["ids"].tolist()
        probs = block["logprobs"].float().tolist()
        similarity, neighbors = (keys(q) @ train_keys.T).topk(8)
        weights = (similarity / .08).softmax(-1)
        predictions = []
        for off in range(len(weights)):
            head = []
            for t in range(10):
                scores = {}
                for w, sample in zip(weights[off].tolist(), neighbors[off].tolist()):
                    for tok, pr in zip(train_ids[sample,t].tolist(), train_probs[sample,t].tolist()):
                        scores[tok] = scores.get(tok, 0.) + w*pr
                head.append(scores)
            predictions.append(head)

        def children(off, depth, mix):
            ids_t, lp_t = [], []
            for t in range(10):
                s = {tok: mix*v for tok,v in predictions[off+depth][t].items()} if mix else {}
                if depth+t < len(ids[off]):
                    for tok, lp in zip(ids[off][depth+t], probs[off][depth+t]):
                        s[tok] = s.get(tok,0.) + (1-mix)*math.exp(lp)
                if not s:
                    break
                ranked = sorted(s, key=s.get, reverse=True)[:10]
                ids_t.append(ranked)
                lp_t.append([math.log(s[k]) for k in ranked])
            return best_tree(ids_t, lp_t, 10) if ids_t else {}

        row = {}
        for mix, label in [(0., "prior_only"), (.5, "retrieval_plus_prior")]:
            for oracle in [False, True]:
                off = 0
                rounds = 0
                while off < len(tokens):
                    tree = best_tree(ids[off], probs[off], 23)
                    anchors = sorted(tree, key=lambda p: tree[p]+.45*len(p), reverse=True)
                    if not oracle:
                        anchors = anchors[:4]
                    future = tokens[off+1:]
                    best = accepted(tree, future)
                    for path in anchors:
                        d = len(path)
                        # Off-path anchors cannot improve the committed prefix. The proposal
                        # for each selected anchor has its own budget, independent of siblings.
                        if d < len(future) and path == tuple(future[:d]):
                            best = max(best, d+accepted(children(off,d,mix), future[d:]))
                    off += best
                    rounds += 1
                row[label+("_oracle_anchor" if oracle else "_prior_anchors")] = rounds
        results[q] = row
    return {"fit_ids": FIT, "questions": results, "first_tap_config":
            {k:v for k,v in config.items() if k in ("target_layer_ids","dflash_config")},
            "key_shape":list(train_keys.shape), "value_shape":list(train_ids.shape)}
