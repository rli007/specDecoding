"""Run real packed tree verification and a protected opening with full-model KV."""
from types import SimpleNamespace
import torch
from decoders.medusa_speculative_decoder import _copy_selected_tree_cache
from depth import (TEST,FIT,LLAMA,protocol,features,fit_patch,setup,records,install_mask,ids_tensor,
                   native_logits,topk_with_argmax_first,best_tree)


def tree_inputs(root,tree,p):
    paths=[()]+sorted(tree,key=lambda path:(len(path),path))
    ix={path:j for j,path in enumerate(paths)}
    n=len(paths)
    assert n==24 and all(path[:-1] in ix for path in paths[1:])
    visible=torch.zeros((n,p+n),device="cuda",dtype=torch.bool)
    visible[:,:p]=True
    for j,path in enumerate(paths):
        for d in range(len(path)+1):
            visible[j,p+ix[path[:d]]]=True
    mask=torch.zeros((n,p+n),device="cuda",dtype=torch.bfloat16)
    mask.masked_fill_(~visible,torch.finfo(mask.dtype).min)
    return (ids_tensor([root]+[path[-1] for path in paths[1:]]),mask[None,None],
            ids_tensor([p+len(path) for path in paths]),ix)


def taps(out,draft):
    return torch.cat([out.hidden_states[i+1] for i in draft.target_layer_ids],-1)


def generate(target,draft,tokenizer,rec,original,mask,protect):
    install_mask(target,original,{} if protect else mask)
    out=target(ids_tensor(rec["prompt_ids"]),use_cache=True,output_hidden_states=True,logits_to_keep=1)
    history=taps(out,draft)
    cache=out.past_key_values
    root=int(out.logits[0,-1].argmax())
    emitted,trace=[],[]
    limit=protocol["generation_cap"]
    while len(emitted)<limit:
        full=not mask or len(trace)<protect
        install_mask(target,original,{} if full else mask)
        p=history.shape[1]
        assert cache.get_seq_length()==p
        logits=native_logits(draft,target,history,root,12)
        top,lp,_=topk_with_argmax_first(logits,32)
        tree=best_tree(top.tolist(),lp.tolist(),23)
        ids,attention,pos,ix=tree_inputs(root,tree,p)
        out=target(ids,attention_mask=attention,position_ids=pos,past_key_values=cache,
                   cache_position=torch.arange(p,p+ids.shape[1],device="cuda"),
                   use_cache=True,output_hidden_states=True)
        predictions=out.logits[0].argmax(-1).tolist()
        indices=[0]
        kept=[root]
        path=()
        while kept[-1] not in LLAMA.stop_ids and len(emitted)+len(kept)<limit:
            next_token=predictions[indices[-1]]
            child=path+(next_token,)
            if child not in ix:
                break
            indices.append(ix[child])
            kept.append(next_token)
            path=child
        trace.append([len(emitted),len(kept),full])
        emitted.extend(kept)
        root=predictions[indices[-1]]
        if emitted[-1] in LLAMA.stop_ids or len(emitted)==limit:
            break
        idx=torch.tensor(indices,device="cuda")
        selected=SimpleNamespace(layers=[layer for i,layer in enumerate(cache.layers) if full or i not in mask])
        if not _copy_selected_tree_cache(selected,p,idx):
            raise RuntimeError("KV compaction failed for an active layer")
        history=torch.cat([history,taps(out,draft).index_select(1,idx)],1)
    return {"tokens":emitted,"text":tokenizer.decode(emitted,skip_special_tokens=True),"trace":trace,
            "ended":emitted[-1] in LLAMA.stop_ids}


@torch.no_grad()
def run(save,have,selection):
    target,draft,tokenizer,quant,original=setup()
    test=records(TEST)
    fit=records(FIT)
    teacher=features(target,fit,range(5,31))
    start=selection["start"]
    # Recreate the same randomized calibrations in their original seeded order.
    patches={i:fit_patch(teacher[i],teacher[i+8],quant) for i in [10,14,18,20,22]}
    block=dict.fromkeys(range(start,start+8))
    block[start+7]=patches[start]
    spaced={}
    for i in selection["dispersed"]:
        install_mask(target,original,spaced)
        x=features(target,fit,[i])[i] if spaced else teacher[i]
        spaced[i]=fit_patch(x,teacher[i+1],quant)
    for name,mask,opening in [("original",{},0),("block",block,0),("spaced",spaced,0),
                              ("block_opening",block,3),("spaced_opening",spaced,3)]:
        for r in test:
            key=f'live_{name}_{r["question_id"]}'
            if have(key):
                continue
            res=generate(target,draft,tokenizer,r,original,mask,opening)
            save(key,res)
            print(key,len(res["tokens"]),len(res["trace"]),flush=True)
