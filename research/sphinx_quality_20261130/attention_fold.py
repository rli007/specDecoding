"""Remove selected FFNs and fold a rank-64 fit of their outputs into the existing O weights."""
import torch
from depth import setup, records, FIT, VALID, TEST, score, logits, full_ids
from live import generate


def no_ffn(x):
    return torch.zeros_like(x)


def collect(target,fit,removed):
    x={i:[] for i in removed}
    y={i:[] for i in removed}
    pos=None
    handles=[]
    for i in removed:
        block=target.model.layers[i]
        # The installed activation quantizer is an earlier pre-hook. Its output
        # is the exact input to the physical O projection in the fake-quant model.
        def activation(_module,args,index=i):
            x[index].append(args[0][0,pos].cpu())
        def missing(_module,_args,out,index=i):
            y[index].append(out[0,pos].cpu())
        handles.extend([block.self_attn.o_proj.register_forward_pre_hook(activation),
                        block.mlp.register_forward_hook(missing)])
    try:
        for rec in fit:
            seq=full_ids(rec)
            pos=torch.linspace(1,seq.shape[1]-1,min(48,seq.shape[1]-1),device="cuda").long()
            target.model(seq,use_cache=False)
    finally:
        for h in handles:
            h.remove()
    return {i:(torch.cat(x[i]),torch.cat(y[i])) for i in removed}


def solve(x,y):
    x,y=x.cuda().float(),y.cuda().float()
    w=y.square().mean(1,keepdim=True).clamp_min(1e-8).rsqrt()
    w=w.clamp(max=3*w.median())
    x,y=x*w,y*w
    gram=x@x.T
    gram.diagonal().add_(.35*gram.diagonal().mean())
    dense=torch.linalg.solve(gram,y).T@x
    u,s,v=torch.svd_lowrank(dense,q=72,niter=2)
    return ((u[:,:64]*s[:64]).cpu(),v[:,:64].T.cpu())


@torch.no_grad()
def run(save,have,layer_count):
    target,draft,tokenizer,quant,original=setup()
    valid,fit,test=[records(ids) for ids in (VALID,FIT,TEST)]
    val_ref=[logits(target,r,True).cpu() for r in valid]
    test_ref=[logits(target,r).cpu() for r in test]
    layers=target.model.layers
    losses={}
    for i in range(2,31):
        forward=layers[i].mlp.forward
        layers[i].mlp.forward=no_ffn
        losses[i]=score(target,valid,val_ref)["kl"]
        layers[i].mlp.forward=forward
    removed=sorted(sorted(losses,key=losses.get)[:layer_count])
    training=collect(target,fit,removed)
    updates={i:solve(*training[i]) for i in removed}
    weights={i:layers[i].self_attn.o_proj.weight.clone() for i in removed}
    for i in removed:
        layers[i].mlp.forward=no_ffn

    def apply(alpha):
        for i in removed:
            weight=layers[i].self_attn.o_proj.weight
            if alpha:
                a,b=updates[i]
                amended=weights[i].float()+alpha*(a.cuda()@b.cuda())
                weight.copy_(quant(amended.bfloat16(),"nf4_6"))
            else:
                weight.copy_(weights[i])

    shrinks={}
    for alpha in (0.,.25,.5,1.):
        apply(alpha)
        shrinks[alpha]=score(target,valid,val_ref)
    # Report the best nonzero repair separately even if validation prefers zero.
    opt=min([.25,.5,1.],key=lambda a:shrinks[a]["kl"])
    save("attention_selection",{"removed":removed,"validation_single":losses,"shrink_validation":shrinks,
                                "best_nonzero":opt})
    for name,alpha in [("attention_skip",0.),("attention_fold",opt)]:
        apply(alpha)
        for rec,ref in zip(test,test_ref):
            key=f'{name}_{rec["question_id"]}'
            if have(key):
                continue
            lp=logits(target,rec)
            ref=ref.cuda()
            r=generate(target,draft,tokenizer,rec,original,{},0)
            r.update(teacher_tokens=len(ref),kl=float((ref.exp()*(ref-lp)).sum(-1).mean()),
                     agreement=float((ref.argmax(-1)==lp.argmax(-1)).float().mean()))
            save(key,r)
            print(key,len(r["tokens"]),len(r["trace"]),r["agreement"],flush=True)
