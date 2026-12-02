"""Compile the two-view MLP in situ inside the existing calibrated N=24 target harness."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"fig2_sphinx_calibrated_20261103"))
import profile_target
import torch
from transformers.models.llama import modeling_llama

OriginalMLP = modeling_llama.LlamaMLP

class Paired(OriginalMLP):
    def __init__(self, config):
        from copy import copy
        reduced = copy(config)
        reduced.intermediate_size //= 2
        super().__init__(reduced)
        for name in ("left", "right", "gain"):
            self.register_buffer(name, torch.randn(config.hidden_size))

    def forward(self, x):
        n = x.shape[-2]
        views = torch.cat((x, x * self.left), dim=-2)
        projected = super().forward(views)
        return projected[..., :n, :] * self.gain + projected[..., n:, :] * self.right

if __name__ == "__main__":
    modeling_llama.LlamaMLP = Paired
    profile_target.main()
