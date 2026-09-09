"""Compile explicit runtime tree masks and independent depth position IDs.

Wraps the matched standard-SD profiler, changing only export inputs. Cache
slots remain contiguous physical slots; RoPE positions reflect tree depth.
"""
import argparse
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import profile_standard_sd_cost as cost
import torch
from torch._export.utils import _disable_aten_to_metadata_assertions
from transformers.integrations.executorch import TorchExportableModuleWithStaticCache
from voyager_compiler import split_kv_cache

class TreeWrapper(TorchExportableModuleWithStaticCache):
    def forward(self,input_ids,cache_position,position_ids,attention_mask):
        for layer in self.static_cache.layers:
            layer.cumulative_length.copy_(cache_position[0])
        return self.model(input_ids=input_ids,position_ids=position_ids,attention_mask=attention_mask,
                          past_key_values=self.static_cache,use_cache=True).logits

def main():
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--tree-layout',choices=('binary','star','chain','frontier'),default='binary')
    own,remaining=parser.parse_known_args()
    sys.argv=[sys.argv[0]]+remaining
    loader=cost._load_test_modules
    def load(root):
        test,llama=loader(root)
        original=llama.build_decode
        def build(model,tokenizer,args,config,tokens):
            baseline,_,example=original(model,tokenizer,args,config,tokens)
            prefix=args.context_length
            width=llama.max_cache_len(args,config)
            wrapper=TreeWrapper(model)
            # Copy the prefilled full cache before splitting the exported tree.
            # Baseline residual/main split is combined back into the wrapper.
            length=llama.residual_length(args)
            done=prefix//length*length
            for i,layer in enumerate(wrapper.static_cache.layers):
                for name,buffer in (('key',layer.keys),('value',layer.values)):
                    buffer[:,:,:done].copy_(baseline.get_buffer(f'{name}_cache_{i}')[:,:,:done])
                    if prefix-done:
                        buffer[:,:,done:prefix].copy_(baseline.get_buffer(f'{name}_cache_{i}_residual')[:,:,:prefix-done])
            parents=[]
            for i in range(tokens):
                parents.append(-1 if i==0 or own.tree_layout=='frontier' else
                               i-1 if own.tree_layout=='chain' else 0 if own.tree_layout=='star' else (i-1)//2)
            depth=[]
            mask=torch.full((1,1,tokens,width),torch.finfo(model.dtype).min,dtype=model.dtype)
            mask[...,:prefix]=0
            for i,parent in enumerate(parents):
                depth.append(0 if parent<0 else depth[parent]+1)
                j=i
                while j>=0:
                    mask[:,:,i,prefix+j]=0
                    j=parents[j]
            kwargs={**example,'position_ids':torch.tensor([[prefix+d for d in depth]]),'attention_mask':mask}
            with _disable_aten_to_metadata_assertions():
                graph=torch.export.export(wrapper,args=(),kwargs=kwargs,strict=True).module()
            split_kv_cache(graph,length,prefix)
            return graph,(),kwargs
        llama.build_decode=build
        return test,llama
    cost._load_test_modules=load
    cost.main()
    output=Path(remaining[remaining.index('--output')+1])/'summary.json'
    result=json.loads(output.read_text())
    result.update(mask='explicit runtime tree mask',position_ids='runtime logical depth independent of physical cache slots',
                  tree_layout=own.tree_layout)
    output.write_text(json.dumps(result,indent=2)+'\n')

if __name__=='__main__':main()
