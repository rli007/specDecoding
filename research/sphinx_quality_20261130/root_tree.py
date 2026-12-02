"""Condition a pre-verification tree on joint rank patterns from similar committed prefixes."""
from collections import defaultdict
from heapq import heappop, heappush
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from gpu_pilot import BASE, best_tree, accepted

PRICES={24:194.798,40:208.277,64:229.43}
PROTOCOL=json.loads(Path("/repo/protocol.json").read_text())


def build_prior(patterns,weights):
    joint=defaultdict(float)
    for ranks,w in zip(patterns,weights):
        path=()
        for rank in ranks:
            if rank<0:
                break
            path=path+(int(rank),)
            joint[path]+=w
    return joint


def build_tree(probs,joint,mix,width):
    heap=[]
    def extend(prefix, prior):
        d=len(prefix)
        if d>=len(probs):
            return
        for rank,p in enumerate(probs[d]):
            path=prefix+(rank,)
            marginal=prior*p
            score=(1-mix)*marginal+mix*joint.get(path,0.)
            heappush(heap,(-score,path,marginal))
    nodes=set()
    extend((),1.)
    for _ in range(width-1):
        _,path,prior=heappop(heap)
        nodes.add(path)
        extend(path,prior)
    return nodes


def run():
    torch.manual_seed(1341)
    torch.set_num_threads(1)
    topk=torch.load(BASE/"future_sphinx_topk_20261113/topk.pt",weights_only=True)["records"]
    projection=torch.randn(4096,64)/64
    fit=[q for q in range(81,161) if q%10 in PROTOCOL["fit_last_digits"]]
    valid=[q for q in range(81,161) if q%10==PROTOCOL["validation_last_digit"]]
    test=PROTOCOL["test"]
    blocks={}
    for q in fit+valid+test:
        rec=torch.load(BASE/"future_data_sphinx_20261113"/f"{q}.pt",weights_only=True)
        block=topk[q]["h12"]
        ids=block["ids"].long()
        lp=block["logprobs"].float()
        tokens=torch.tensor(rec["tokens"])
        n=len(tokens)
        assert rec["tokens"]==topk[q]["tokens"]
        start=len(rec["prompt_ids"])-1
        # The last committed position precedes the known root. This key cannot
        # observe any token submitted in the current verification pass.
        hidden=rec["features"][0,start:start+n,-4096:].float()
        ctx=F.normalize(hidden@projection)
        confidence=F.normalize(lp[:,:,:4].clip(-12,0).reshape(n,-1))
        key=torch.cat([ctx,.8*confidence],1)
        labels=torch.full((n,12),-1,dtype=torch.long)
        for k in range(12):
            length=n-k-1
            if length<=0:
                continue
            hits=ids[:length,k]==tokens[k+1:,None]
            labels[:length,k]=torch.where(hits.any(1),hits.long().argmax(1),-1)
        blocks[q]=(key,labels.numpy(),ids.tolist(),lp.tolist(),rec["tokens"])
    keys=torch.cat([blocks[q][0] for q in fit])
    patterns=np.concatenate([blocks[q][1] for q in fit])

    def prep(q):
        key=blocks[q][0]
        similarity, inds=(key@keys.T).topk(64)
        ws=((similarity-similarity[:,:1])/.10).softmax(-1)
        return [build_prior(patterns[ix],w.tolist()) for ix,w in zip(inds.numpy(),ws)]
    def visit(q,mix,width,joints):
        _,_,ids,lp,tokens=blocks[q]
        n=len(tokens)
        offset=0
        rounds=0
        while offset<n:
            if mix==0:
                nodes=best_tree(ids[offset],lp[offset],width-1)
                jump=accepted(nodes,tokens[offset+1:])
            else:
                ranks=build_tree(np.exp(lp[offset]).tolist(),joints[offset],mix,width)
                # Only now look at the reference for acceptance.
                path=()
                for j,tok in enumerate(tokens[offset+1:offset+13]):
                    if tok not in ids[offset][j]:
                        break
                    updated=path+(ids[offset][j].index(tok),)
                    if updated not in ranks:
                        break
                    path=updated
                jump=1+len(path)
            offset+=jump
            rounds+=1
        return rounds
    js={q:prep(q) for q in valid+test}
    def evaluate(group,mix,width):
        per={q:visit(q,mix,width,js[q]) for q in group}
        n=sum(len(blocks[q][-1]) for q in group)
        return {"rounds":sum(per.values()),"tokens":n,"per_question_rounds":per,
                "optimistic_tokens_s":1000*n/sum(per.values())/PRICES[width]}
    val={}
    for width in PRICES:
        for mix in (.12,.35,.65):
            val[(width,mix)]=evaluate(valid,mix,width)
    winner=max(val,key=lambda v:val[v]["optimistic_tokens_s"])
    fixed64=max((v for v in val if v[0]==64),key=lambda v:val[v]["optimistic_tokens_s"])
    output={"validation":{str(k):v for k,v in val.items()},"selected":winner,"selected64":fixed64,
            "test":{"baseline24":evaluate(test,0,24),"baseline64":evaluate(test,0,64),
                    "selected":evaluate(test,winner[1],winner[0]),
                    "selected64":evaluate(test,fixed64[1],64)}}
    print(output["test"],flush=True)
    return output
