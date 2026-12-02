"""Intervene on frozen DFlash's already-computed target-layer inputs."""

import torch
from common import archive
from depth import (
    TEST,
    VALID,
    accepted,
    best_tree,
    native_logits,
    records,
    setup,
    topk_with_argmax_first,
)

WIDTHS = (24, 64)


@torch.no_grad()
def score(rec, reference, target, draft, layer_ids):
    tokens = rec["tokens"]
    source = rec["features"].cuda()
    count = len(layer_ids)
    block = target.config.hidden_size
    assert source.shape[-1] == block * count
    variants = {"original": None}
    for slot, layer_id in enumerate(layer_ids):
        for scale in (0.5, 1.5):
            variants[f"depth{layer_id + 1}_x{scale}"] = (slot, scale)
    results = {}
    for key, change in variants.items():
        rounds, offsets = dict.fromkeys(WIDTHS, 0), dict.fromkeys(WIDTHS, 0)
        features = source
        if change is not None:
            slot, factor = change
            features = source.clone()
            features[:, :, slot * block : (slot + 1) * block].mul_(factor)
        for offset, root in enumerate(tokens):
            active = [width for width in WIDTHS if offsets[width] == offset]
            if not active:
                continue
            if change is None:
                ids = reference["ids"][offset].tolist()
                lp = reference["logprobs"][offset].float().tolist()
                if offset == 0:
                    length = len(rec["prompt_ids"])
                    check = native_logits(draft, target, source[:, :length], root, 12)
                    cid, clp, _ = topk_with_argmax_first(check, 32)
                    assert ids == cid.tolist() and lp == clp.half().float().tolist()
            else:
                length = len(rec["prompt_ids"]) + offset
                logits = native_logits(draft, target, features[:, :length], root, 12)
                cand, logp, _ = topk_with_argmax_first(logits, 32)
                ids, lp = cand.tolist(), logp.half().float().tolist()
            for width in active:
                tree = best_tree(ids, lp, width - 1)
                offsets[width] += accepted(tree, tokens[offset + 1 :])
                rounds[width] += 1
        assert all(end == len(tokens) for end in offsets.values())
        results[key] = rounds
    return {"tokens": len(tokens), "rounds": results}


def run(save, have):
    if have("design") and all(have(f"tap_{q}") for q in VALID + TEST):
        return
    target, draft, _, _, _ = setup()
    stored = archive()
    layer_ids = list(draft.target_layer_ids)
    save(
        "design",
        {
            "depths": [idx + 1 for idx in layer_ids],
            "widths": WIDTHS,
            "validation": VALID,
            "test": TEST,
            "scales": [0.5, 1.5],
        },
    )
    for q in VALID + TEST:
        key = f"tap_{q}"
        if not have(key):
            result = score(records([q])[0], stored[q]["h12"], target, draft, layer_ids)
            save(key, result)
            print("tap", q, result["rounds"]["original"], flush=True)
