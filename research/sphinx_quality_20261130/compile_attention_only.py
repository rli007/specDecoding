"""Compile a decoder layer whose entire FFN has been removed."""
from pathlib import Path
import sys
import torch
from transformers.models.llama import modeling_llama
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"fig2_sphinx_calibrated_20261103"))
import profile_target

if __name__=="__main__":
    modeling_llama.LlamaMLP.forward=lambda self,x:torch.zeros_like(x)
    profile_target.main()
