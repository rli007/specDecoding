"""Compile EAGLE-3 carry/frontier shapes with current Sphinx settings.

Uses a floating 2048-slot draft cache and runtime masks/positions. Carry is a
causal accepted-token block; a frontier contains independent siblings. Weights
are seeded random, architecture matched. Neither path is layer-extrapolated.
"""
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools import profile_standard_sd_cost as base
import torch
from torch import nn
from torch.utils._pytree import tree_flatten
from transformers import LlamaConfig, StaticCache
from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding
from voyager_compiler import (DEFAULT_RUNTIME_TOLERANCE, ShapeProp, bufferize_graph,
    build_interstellar_tiler, convert_pt2e, export_model, fake_like, plan_memory,
    prepare_pt2e, transform)
from voyager_compiler.codegen import remove_softmax_dtype_cast, replace_rmsnorm_with_layer_norm
from voyager_compiler.codegen.reporting import report
from tools.voyager_eagle3_drafter_sweep import Eagle3Layer


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=('carry','frontier'),required=True)
    p.add_argument('--width',type=int,required=True)
    p.add_argument('--qconfig',default='mxnf4_int6')
    p.add_argument('--include-logsoftmax',action='store_true')
    p.add_argument('--output',type=Path,required=True)
    own=p.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    own.output.mkdir(parents=True,exist_ok=True)
    started=time.monotonic()
    test,llama=base._load_test_modules(base.COMPILER)
    args=base._test_codegen_parser(test).parse_args([
        'llama_decode','--qconfig',own.qconfig,'--bf16','--compile_single_layer',
        '--layout_policy','systolic','--pe_array_size','64,64','--scratchpad_size','1835008',
        '--num_banks','16','--bank_width','32','--double_buffered_l2',
        '--frequency','1.0','--dram_bandwidth','32','--dram_access_latency','100',
        '--context_length','1024','--model_output_dir',str(own.output)])
    ta=llama.get_transform_args(args,test.VECTOR_PIPELINE)
    ca=llama.get_compile_args(args)
    cfg=LlamaConfig(vocab_size=128256,hidden_size=4096,intermediate_size=14336,
        num_hidden_layers=1,num_attention_heads=32,num_key_value_heads=8,
        rms_norm_eps=1e-5,rope_theta=500000.)
    cfg._attn_implementation='eager'
    layer=Eagle3Layer(cfg).to(torch.bfloat16).eval()
    rotary=LlamaRotaryEmbedding(config=cfg).to(torch.bfloat16).eval()
    cache=StaticCache(config=cfg,max_cache_len=2048)
    n=own.width
    prefix=1024
    initial=torch.randn(1,prefix,4096,dtype=torch.bfloat16)
    initial_mask=torch.full((1,1,prefix,2048),torch.finfo(torch.bfloat16).min,dtype=torch.bfloat16)
    initial_mask[...,:prefix]=torch.triu(torch.full((prefix,prefix),torch.finfo(torch.bfloat16).min,dtype=torch.bfloat16),1)
    pos=torch.arange(prefix)
    layer(initial,initial,initial_mask,rotary(initial,pos[None]),cache,pos)

    class Step(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer=layer
            self.fc=nn.Linear(12288,4096,bias=False).to(torch.bfloat16)
            self.norm=LlamaRMSNorm(4096,eps=1e-5).to(torch.bfloat16)
            self.head=nn.Linear(4096,32000,bias=False).to(torch.bfloat16)
            self.rotary=rotary
            self.cache=cache
            for i,c in enumerate(cache.layers):
                self.register_buffer(f'key_cache_{i}',c.keys,persistent=False)
                self.register_buffer(f'value_cache_{i}',c.values,persistent=False)

        def forward(self,embeddings,features,attention_mask,position_ids,cache_position):
            for c in self.cache.layers:
                c.cumulative_length.copy_(cache_position[0])
            hidden=self.fc(features) if own.mode=='carry' else features
            hidden=self.layer(embeddings,hidden,attention_mask,self.rotary(embeddings,position_ids),self.cache,cache_position)
            logits=self.head(self.norm(hidden[:,-1:] if own.mode=='carry' else hidden))
            return torch.log_softmax(logits,dim=-1) if own.include_logsoftmax else logits

    step=Step().eval()
    embeddings=torch.randn(1,n,4096,dtype=torch.bfloat16)
    features=torch.randn(1,n,12288 if own.mode=='carry' else 4096,dtype=torch.bfloat16)
    mask=torch.full((1,1,n,2048),torch.finfo(torch.bfloat16).min,dtype=torch.bfloat16)
    mask[...,:prefix]=0
    for i in range(n):
        mask[:,:,i,prefix:(prefix+i+1) if own.mode=='carry' else prefix]=0
        mask[:,:,i,prefix+i]=0
    positions=(torch.arange(prefix,prefix+n) if own.mode=='carry' else torch.full((n,),prefix))[None]
    example=(embeddings,features,mask,positions,torch.arange(prefix,prefix+n))
    graph=export_model(step,example)
    remove_softmax_dtype_cast(graph)
    replace_rmsnorm_with_layer_norm(graph,layer.input_norm,(embeddings,))
    quantizer=base.common.build_quantizer(own.qconfig,False,False)
    graph=prepare_pt2e(graph,quantizer,example)
    for _ in range(2):
        graph(*example)
    convert_pt2e(graph)
    transform(graph,example,{},**ta)
    accelerator=ca['config']
    flat,_=tree_flatten((example,{}))
    ShapeProp(graph).propagate(*map(fake_like,flat))
    tol=ca['runtime_tolerance']
    tiler=build_interstellar_tiler(accelerator,runtime_tolerance=DEFAULT_RUNTIME_TOLERANCE if tol is None else tol)
    bufferize_graph(graph,pipelined=accelerator.double_buffered_l2,tiler=tiler)
    memory=plan_memory(graph,accelerator)
    result=report(graph,accelerator,output_dir=str(own.output),basename=f'{own.mode}{n}')
    payload={'status':'complete','mode':own.mode,'width':n,'qconfig':own.qconfig,
             'latency_ms':result.total_latency/(accelerator.frequency*1e6),
             'hardware':vars(accelerator),'cache':'BF16 2048 slots, context 1024',
             'mask':'runtime causal carry / sibling frontier','position_ids':'runtime logical positions',
             'weights':'seeded random, official EAGLE-3 8B adapter shapes',
             'norm_softmax':'bf16','scratchpad_bytes':memory.scratchpad_bytes,
             'head_logsoftmax':own.include_logsoftmax,
             'dram_read_bytes':result.dram_read_bytes,'dram_write_bytes':result.dram_write_bytes,
             'voyager_commit':'67a0e907f02c8af29ec4061187e786fb89b97d23',
             'elapsed_seconds':time.monotonic()-started}
    (own.output/'summary.json').write_text(json.dumps(payload,indent=2,default=str)+'\n')
    print('RESULT',json.dumps(payload,default=str),flush=True)


if __name__=='__main__':main()
