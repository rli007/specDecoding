"""Five-question pilot: NF4 reference replay, layer-8 fork proposals and shared FFN."""
import heapq
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

from tools.future_feature_probe import LLAMA, native_logits, quantize_sphinx, topk_with_argmax_first
from tools.eagle3_quantization import Quantizer

TEST = [86, 96, 106, 116, 126]
FIT = [81, 91, 101, 111, 121, 131, 141, 151]
CUT = 8
BASE = Path("/results/eagle3_search_20260907")
MAPS = "/repo/quantization_maps.json"

def best_tree(ids, lp, budget):
    # Each pop has just two possible successors: first child, next sibling.
    heap = [(-lp[0][0], (0,))]
    nodes = {}
    while len(nodes)<budget and heap:
        cost, path = heapq.heappop(heap)
        depth = len(path)
        nodes[tuple(ids[i][j] for i,j in enumerate(path))] = -cost
        if depth < len(ids):
            heapq.heappush(heap,(cost-lp[depth][0],path+(0,)))
        j = path[-1]
        if j+1<len(ids[depth-1]):
            heapq.heappush(heap,(cost+lp[depth-1][j]-lp[depth-1][j+1],path[:-1]+(j+1,)))
    return nodes

def accepted(tree, tokens):
    k = 0
    while k<len(tokens) and tuple(tokens[:k+1]) in tree:
        k += 1
    return 1+k

def ids_tensor(ids):
    return torch.tensor([ids], device="cuda", dtype=torch.long)

def capture(target, records, want_ffn):
    """Teacher activations on the eight fit questions only; keep each layer's MLP input."""
    xs = [[] for _ in target.model.layers]
    handles = []
    if want_ffn:
        for i, layer in enumerate(target.model.layers):
            def keep(_mod, args, index=i):
                xs[index].append(args[0][0, -96:].detach().cpu())
            handles.append(layer.mlp.register_forward_pre_hook(keep))
    shallow, labels = [], []
    for rec in records:
        seq = rec["prompt_ids"] + rec["tokens"][:-1]
        with torch.no_grad():
            out = target.model(ids_tensor(seq), use_cache=False, output_hidden_states=True)
            n = min(96, len(seq))
            shallow.append(out.hidden_states[CUT][0, -n:].clone())
            # Cached taps are from ordinary sequential quantized decoding.
            labels.append(torch.cat([rec["features"][0,-n:].cuda(),out.last_hidden_state[0,-n:]],-1))
    for hook in handles:
        hook.remove()
    return torch.cat(shallow), torch.cat(labels), xs

class Bridge:
    """Per-tap scaled identity + ridge fit on a fixed random projection of layer 8."""
    def __init__(self,x,y):
        x,y=x.float(),y.float()
        dim=x.shape[1]
        self.scale = (y.reshape(len(y),-1,dim)*x[:,None,:]).sum((0,2))/x.square().sum()
        self.proj = torch.randn(dim,256,device=x.device)/math.sqrt(dim)
        z = self.design(x)
        self.mean = z.mean(0)
        centered=z-self.mean
        residual = y-(x[:,None,:]*self.scale[None,:,None]).flatten(1)
        self.bias=residual.mean(0)
        gram=centered.T@centered
        ridge=0.08*gram.diagonal().mean()
        self.coef=torch.linalg.solve(gram+ridge*torch.eye(len(gram),device=x.device),
                                     centered.T@(residual-self.bias))
    def design(self,x):
        return F.rms_norm(x,(x.shape[-1],))@self.proj
    def __call__(self,x):
        x=x.float()
        y=(x[:,None,:]*self.scale[None,:,None]).flatten(1)
        return (y+(self.design(x)-self.mean)@self.coef+self.bias).to(torch.bfloat16)

def pack_tree(prefix, root, tree):
    paths=[()]+sorted(tree,key=lambda p:(len(p),p))
    p=len(prefix)
    ids=prefix+[root]+[x[-1] for x in paths[1:]]
    n=len(ids)
    visible=torch.zeros((n,n),device="cuda",dtype=torch.bool)
    visible[:p,:p]=torch.ones(p,p,device="cuda",dtype=torch.bool).tril()
    visible[p:,:p]=True
    index={v:i for i,v in enumerate(paths)}
    for i,path in enumerate(paths):
        for d in range(len(path)+1):
            visible[p+i,p+index[path[:d]]]=True
    mask=torch.zeros((n,n),device="cuda",dtype=torch.bfloat16).masked_fill_(~visible,torch.finfo(torch.bfloat16).min)
    positions=list(range(p))+[p+len(path) for path in paths]
    return paths,index,ids_tensor(ids),mask[None,None],ids_tensor(positions)

@torch.no_grad()
def fork(target,draft,records,topk,bridge):
    old_layers,old_norm=target.model.layers,target.model.norm
    target.model.layers=old_layers[:CUT]
    target.model.norm=nn.Identity()
    result={}
    try:
        for rec in records:
            qid=rec["question_id"]
            tokens=rec["tokens"]
            block=topk[qid]["h12"]
            lists,probs=block["ids"].tolist(),block["logprobs"].float().tolist()
            features=rec["features"].cuda()
            table=[]
            offset=0
            while offset<len(tokens):
                tree=best_tree(lists[offset],probs[offset],23)
                prefix=rec["prompt_ids"]+tokens[:offset]
                root=tokens[offset]
                paths,ix,ids,mask,pos=pack_tree(prefix,root,tree)
                out=target.model(ids, attention_mask=mask, position_ids=pos, use_cache=False,output_hidden_states=True)
                p=len(prefix)
                estimated=bridge(out.last_hidden_state[0,p:])
                chunks=list(estimated.split(old_norm.weight.numel(),dim=1))
                final=chunks.pop()
                for j,layer_id in enumerate(draft.target_layer_ids):
                    if layer_id+1<=CUT:
                        chunks[j]=out.hidden_states[layer_id+1][0,p:]
                new_features=torch.cat(chunks,-1)
                # Path survival and estimated probability of exiting through an unrepresented child.
                # Labels and full target hidden states are unavailable to this selector.
                projected=target.lm_head(final).float().log_softmax(-1)
                reach={():0.0}
                for path in paths[1:]:
                    parent=path[:-1]
                    reach[path]=reach[parent]+float(projected[ix[parent],path[-1]])
                ranking={}
                for path in paths[1:]:
                    kids=[other[-1] for other in paths if other and other[:-1]==path]
                    used=float(projected[ix[path],kids].exp().sum()) if kids else 0.
                    ranking[path]=reach[path]+math.log(max(1e-6,1.-used))
                anchors=sorted(ranking,key=ranking.get,reverse=True)[:4]
                extended=set(tree)
                for path in anchors:
                    ancestors=[ix[path[:d]] for d in range(len(path))]
                    new=torch.cat((features[:,:p],new_features[ancestors][None]),1)
                    logits=native_logits(draft,target,new,path[-1],12)
                    i,v,_=topk_with_argmax_first(logits,12)
                    descendants=best_tree(i.tolist(),v.tolist(),10)
                    extended.update(path+suffix for suffix in descendants)
                assert len(extended)<=63
                truth=tokens[offset+1:]
                before=accepted(tree,truth)
                after=accepted(extended,truth)
                table.append([offset,before,after,len(extended)+1])
                offset+=after
            result[qid]={"tokens":len(tokens),"rounds":len(table),"round_trace":table}
            print("fork",qid,len(table),len(tokens),flush=True)
    finally:
        target.model.layers,target.model.norm=old_layers,old_norm
    return result

class PairedMLP(nn.Module):
    """Two transformed input views reuse one physically stored half-width set of matrices."""
    def __init__(self, original, keep, quant):
        super().__init__()
        self.register_buffer("g",original.gate_proj.weight[keep].detach().contiguous())
        self.register_buffer("u",original.up_proj.weight[keep].detach().contiguous())
        self.register_buffer("d",original.down_proj.weight[:,keep].detach().contiguous())
        width=self.g.shape[1]
        # Distinct sign patterns break the symmetry between the two views.
        sign=(torch.randint(0,2,(width,),device="cuda")*2-1).float()
        self.left=nn.Parameter(sign)
        self.right=nn.Parameter(torch.full_like(sign,0.08))
        self.gain=nn.Parameter(torch.ones_like(sign))
        self.quant=quant
        self.mode="paired"
    def act(self,x,enabled):
        if not enabled:
            return x
        with torch.no_grad():
            y=self.quant(x,"nf4_6")
        return x+(y-x).detach() if x.requires_grad else y
    def compute(self,x,quantized=True):
        x=x.reshape(-1,x.shape[-1])
        rows=len(x)
        if self.mode=="paired":
            x=torch.cat([x,x*self.left.to(x.dtype)])
        x=self.act(x,quantized)
        h=F.silu(F.linear(x,self.g))*F.linear(x,self.u)
        y=F.linear(self.act(h,quantized),self.d)
        if self.mode=="paired":
            return y[:rows]*self.gain.to(y.dtype)+y[rows:]*self.right.to(y.dtype)
        return y
    def forward(self,x):
        return self.compute(x).view_as(x)

def mse_ratio(a,b):
    return float((a.float()-b.float()).square().sum()/b.float().square().sum().clamp_min(1e-9))

def fit_mlps(target,xs,quant):
    fitted=[]
    for i,layer in enumerate(target.model.layers):
        original=layer.mlp
        x=torch.cat(xs[i]).cuda()
        # Choose complete 64-channel groups to retain NF4 scale boundaries in the down matrix.
        with torch.no_grad():
            y=original(x)
            h=F.silu(original.gate_proj(x))*original.up_proj(x)
            importance=h.float().square().mean(0)*original.down_proj.weight.float().square().mean(0)
            groups=importance.view(-1,64).sum(1)
            keep=(groups.topk(len(groups)//2).indices.sort().values[:,None]*64+
                  torch.arange(64,device="cuda")).flatten()
            compressed=PairedMLP(original,keep,quant)
        opt=torch.optim.Adam(compressed.parameters(),lr=.025)
        # Fit the cheap diagonal transforms on disjoint calibration data, keeping the basis frozen.
        for _ in range(80):
            sel=torch.randint(len(x),(32,),device="cuda")
            pred=compressed(x[sel]).float()
            truth=y[sel].float()
            loss=(pred-truth).square().mean()/truth.square().mean().clamp_min(1e-9)
            opt.zero_grad()
            loss.backward()
            opt.step()
        compressed.requires_grad_(False)
        fitted.append(compressed)
        if i%8==7:
            print("fit layer",i,flush=True)
    return fitted

@torch.no_grad()
def timing(layer,compressed,x):
    """CUDA event times for physically dense BF16 linears; all variants use the same dtype."""
    def original():
        return F.linear(F.silu(F.linear(x,layer.gate_proj.weight))*F.linear(x,layer.up_proj.weight),
                        layer.down_proj.weight)
    out={}
    for mode in ["original","half","paired"]:
        compressed.mode=mode
        op=original if mode=="original" else lambda:compressed.compute(x,quantized=False)
        for _ in range(8):
            op()
        batches=[]
        for _ in range(5):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(25):
                op()
            end.record()
            end.synchronize()
            batches.append(start.elapsed_time(end)/25)
        out[mode]=sorted(batches)[2]
    return out

@torch.no_grad()
def ffn_test(target,tokenizer,records,fitted):
    originals=[layer.mlp for layer in target.model.layers]
    result={"per_question":{},"gpu_mlp_ms":{}}
    for i in (0,15,31):
        x=torch.randn(24,4096,device="cuda",dtype=torch.bfloat16)
        result["gpu_mlp_ms"][i]=timing(originals[i],fitted[i],x)
    try:
        for rec in records:
            q=rec["question_id"]
            n=len(rec["tokens"])
            ids=ids_tensor(rec["prompt_ids"]+rec["tokens"][:-1])
            truth=ids_tensor(rec["tokens"])[0]
            row={}
            ref=None
            for mode in ("original","half","paired"):
                for i,layer in enumerate(target.model.layers):
                    fitted[i].mode=mode
                    layer.mlp=originals[i] if mode=="original" else fitted[i]
                logits=target(ids,use_cache=False).logits[0,-n:].float()
                logp=logits.log_softmax(-1)
                if ref is None:
                    ref=logp
                row[mode]={"agreement_with_full":float((logp.argmax(-1)==ref.argmax(-1)).float().mean()),
                           "agreement_with_sequential":float((logp.argmax(-1)==truth).float().mean()),
                           "teacher_kl":float((ref.exp()*(ref-logp)).sum(-1).mean()),
                           "reference_nll":float(F.nll_loss(logp,truth))}
                if mode=="original":
                    seq=rec["tokens"][:160]
                else:
                    seq=[]
                    past=None
                    inp=ids_tensor(rec["prompt_ids"])
                    for _ in range(160):
                        out=target(inp,past_key_values=past,use_cache=True,logits_to_keep=1)
                        past=out.past_key_values
                        inp=out.logits[:,-1].argmax(-1,keepdim=True)
                        tok=int(inp.item())
                        seq.append(tok)
                        if tok in LLAMA.stop_ids:
                            break
                    del past
                row[mode]["text"]=tokenizer.decode(seq,skip_special_tokens=True)
                row[mode]["output_tokens"]=len(seq)
                row[mode]["ended"]=seq[-1] in LLAMA.stop_ids
            result["per_question"][q]={"teacher_tokens":n,"metrics":row}
            print("quality",q,{k:round(v["agreement_with_full"],3) for k,v in row.items()},flush=True)
    finally:
        for layer,orig in zip(target.model.layers,originals):
            layer.mlp=orig
    return result

def main(phase,saved,save):
    torch.manual_seed(417)
    torch.set_num_threads(1)
    want_fork=phase in ("both","fork") and not (saved/"fork_gpu.json").exists()
    want_ffn=phase in ("both","ffn") and not (saved/"ffn_gpu.json").exists()
    want_repair=phase=="repair" and not (saved/"folded_gpu.json").exists()
    if not (want_fork or want_ffn or want_repair):
        return
    stage=BASE/"future_data_sphinx_20261113"
    def load(q):
        return torch.load(stage/f"{q}.pt",weights_only=True,map_location="cpu")
    fit=[load(q) for q in FIT]
    test=[load(q) for q in TEST]
    topk=torch.load(BASE/"future_sphinx_topk_20261113/topk.pt",weights_only=True,map_location="cpu")["records"]
    assert all(r["tokens"]==topk[r["question_id"]]["tokens"] for r in test)
    target=AutoModelForCausalLM.from_pretrained(LLAMA.target,revision=LLAMA.target_revision,
        torch_dtype=torch.bfloat16,device_map="cuda",attn_implementation="eager").eval().requires_grad_(False)
    draft=AutoModel.from_pretrained(LLAMA.dflash,revision=LLAMA.dflash_revision,trust_remote_code=True,
        torch_dtype=torch.bfloat16,device_map="cuda",attn_implementation="eager").eval().requires_grad_(False)
    tokenizer_dir=snapshot_download(LLAMA.target,revision=LLAMA.target_revision,local_files_only=True)
    tokenizer=AutoTokenizer.from_pretrained(tokenizer_dir,local_files_only=True)
    print("loaded cached models and data",flush=True)
    quantize_sphinx(target,draft,MAPS)
    quant=Quantizer(MAPS,"cuda",compile_kernel=False)
    # Reuse the checked compiled quantizer already installed on gate_proj for compressed activations.
    hook=next(iter(target.model.layers[0].mlp.gate_proj._forward_pre_hooks.values()))
    for cell in (hook.__closure__ or ()):
        if isinstance(cell.cell_contents,Quantizer):
            quant=cell.cell_contents
    print("quantized",flush=True)
    x,y,xs=capture(target,fit,want_ffn or want_repair)
    if want_repair:
        import folded_repair
        folded_repair.run(target,draft,tokenizer,test,xs,quant,save)
    if want_fork:
        bridge=Bridge(x,y)
        out=fork(target,draft,test,topk,bridge)
        save("fork_gpu",out)
    if want_ffn:
        fitted=fit_mlps(target,xs,quant)
        save("ffn_gpu",ffn_test(target,tokenizer,test,fitted))
