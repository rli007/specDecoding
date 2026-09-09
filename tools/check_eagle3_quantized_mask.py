"""A masked speculative value must not alter a committed value's scale.

This diagnostic demonstrates why uniform token-axis INT6 re-encoding across
the full floating cache is not sufficient for lossless tree verification.
"""
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from tools.eagle3_quantization import Quantizer


def main():
    root=Path(__file__).resolve().parents[1]/'voyager_out/eagle3_search_20260907'
    quant=Quantizer(root/'quantization_maps.json','cpu')
    committed=torch.ones((1,1,1,64),dtype=torch.bfloat16)
    speculative=torch.full_like(committed,1000)
    original=quant(committed,axis=-2)
    together=quant(torch.cat((committed,speculative),dim=-2),axis=-2)
    masked_output=torch.matmul(torch.tensor([[[[1.,0.]]]],dtype=torch.bfloat16),together)
    assert not torch.equal(original,masked_output)
    data={'committed_only_attention_output':float(original[0,0,0,0]),
          'output_with_a_fully_masked_speculative_value':float(masked_output[0,0,0,0]),
          'masked_value':1000,'mask_weights':[1,0],
          'format':'INT6, block64 on token axis, E5M3 scales, BF16 intermediates',
          'mask_isolation':False,
          'implication':'Keep speculative/residual values out of committed-cache scale groups; masking alone is insufficient.'}
    (root/'mask_isolation_diagnostic.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(data,indent=2))


if __name__=='__main__':main()
