"""Merge existing matched chain costs with new frontier/large-target anchors."""
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.standard_sd_search import write_json

def anchors(*folders):
    values={};sources=[]
    for folder in folders:
        for p in sorted(folder.glob('N*/summary.json')):
            d=json.loads(p.read_text());values[str(d['tokens'])]=d['extrapolated_full_model_ms'];sources.append(str(p))
    return values,sources

def main():
    old=ROOT/'voyager_out/standard_sd_search_20260907'
    new=ROOT/'voyager_out/standard_sd_tree_search_20260907'
    for key in ('jack160','jack68','llama1b'):
        target='llama31' if key=='llama1b' else 'llama2'
        ta,ts=anchors(old/'costs'/target,new/'costs_target'/target)
        da,ds=anchors(old/'costs_mxnf4_int6'/key,new/'costs_draft'/key)
        if not {'1','65'}<=ta.keys() or not {'1','2','32'}<=da.keys():
            print('INCOMPLETE',key);continue
        # Cache bytes count K+V, all layers, KV heads, head dimension, BF16 residual.
        draft_kv={'jack160':2*12*12*64*2,'jack68':2*2*12*64*2,'llama1b':2*16*8*64*2}[key]
        payload={'target_ms':ta,'draft_ms':da,'target_sources':ts,'draft_sources':ds,
            'target_kv_bytes_per_token':2*32*(8 if target=='llama31' else 32)*128*2,
            'draft_kv_bytes_per_token':draft_kv,'draft_vocab_size':128256 if key=='llama1b' else 32000,
            'hardware':'32 GB/s, 1.75 MiB, 64x64, 1GHz, vector width64',
            'scope':'Native causal width schedules used as initial tree cost proxies; cache gather and extra selection charged separately.'}
        write_json(new/key/'costs.json',payload);print('READY',key)

if __name__=='__main__':main()
