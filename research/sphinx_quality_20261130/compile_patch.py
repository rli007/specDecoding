"""Price a rank-64 linear residual repair after an otherwise unmodified MLP."""
from pathlib import Path
import sys
import torch
from torch import nn
from transformers.models.llama import modeling_llama
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"fig2_sphinx_calibrated_20261103"))
import profile_target

Original = modeling_llama.LlamaMLP

class WithRepair(Original):
    def __init__(self,config):
        super().__init__(config)
        self.first = nn.Linear(config.hidden_size,64,bias=False)
        self.second = nn.Linear(64,config.hidden_size,bias=False)
        self.register_buffer("scale",torch.randn(config.hidden_size))
        self.register_buffer("offset",torch.randn(config.hidden_size))

    def forward(self,x):
        y = super().forward(x)
        return y*self.scale + self.second(self.first(y)) + self.offset

if __name__ == "__main__":
    modeling_llama.LlamaMLP = WithRepair
    profile_target.main()
