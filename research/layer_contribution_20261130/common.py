"""Pristine prefix-cache views for diagnostic forwards. Views never mutate source layers."""

import copy
import torch
from gpu_pilot import BASE


def archive():
    return torch.load(
        BASE / "future_sphinx_topk_20261113/topk.pt",
        weights_only=True,
        map_location="cpu",
    )["records"]


def prefix_view(cache, p, batch=1):
    view = copy.copy(cache)
    view.layers = []
    for layer in cache.layers:
        assert layer.keys.shape[-2] >= p
        new = copy.copy(layer)
        new.keys = layer.keys[:, :, :p].expand(batch, -1, -1, -1)
        new.values = layer.values[:, :, :p].expand(batch, -1, -1, -1)
        view.layers.append(new)
    assert view.get_seq_length() == p
    return view
