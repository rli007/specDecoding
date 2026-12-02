"""Select eight layers on disjoint validation data and reconstruct the omitted residuals."""
import json
from pathlib import Path
from functools import lru_cache
import torch
from torch.nn import functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer
from gpu_pilot import BASE, MAPS, LLAMA, ids_tensor, best_tree, accepted
from tools.future_feature_probe import native_logits, topk_with_argmax_first, quantize_sphinx
from tools.eagle3_quantization import Quantizer

protocol = json.loads(Path("/repo/protocol.json").read_text())
TEST = protocol["test"]
FIT = [q for q in range(81,161) if q%10 in protocol["fit_last_digits"]]
VALID = [q for q in range(81,161) if q%10 == protocol["validation_last_digit"]]
assert not (set(TEST) & (set(FIT) | set(VALID)))


def install_mask(target, original, mask):
    # Keep layer objects and indices for feature hooks and KV indexing. An omitted
    # layer has no cache and is omitted for the entire prompt and generation.
    for i,layer in enumerate(target.model.layers):
        if i not in mask:
            layer.forward = original[i]
        else:
            def skip(hidden_states, *args, transform=mask[i], **kwargs):
                return hidden_states if transform is None else transform(hidden_states)
            layer.forward = skip


def fit_patch(x,y,quant):
    x,y = x.float().cuda(),y.float().cuda()
    # Give typical tokens a comparable weight to large residual-stream outliers.
    w = x.square().mean(1,keepdim=True).clamp_min(1e-8).rsqrt()
    w = w.clamp(max=3*w.median())
    by_channel = (x*y*w.square()).sum(0)/(x.square()*w.square()).sum(0).clamp_min(1e-8)
    r = y-x*by_channel
    mean_x = (x*w.square()).sum(0)/w.square().sum()
    mean_r = (r*w.square()).sum(0)/w.square().sum()
    xw = (x-mean_x)*w
    _, _, v = torch.pca_lowrank(xw,q=96,center=False,niter=2)
    z = xw @ v
    gram = z.T @ z
    gram.diagonal().add_(.15*gram.diagonal().mean())
    coef = torch.linalg.solve(gram,z.T @ ((r-mean_r)*w))
    u,s,vh = torch.linalg.svd(coef,full_matrices=False)
    first = quant((v@u[:,:64]).T.contiguous().bfloat16(),"nf4_6")
    second = quant((s[:64,None]*vh[:64]).T.contiguous().bfloat16(),"nf4_6")
    scale = by_channel.bfloat16()
    def low(h):
        return F.linear(quant(F.linear(quant(h,"nf4_6"),first),"nf4_6"),second)
    bias = ((y-x*scale.float()-low(x.bfloat16()).float())*w.square()).sum(0)/w.square().sum()
    bias = bias.bfloat16()
    def repair(h):
        return h*scale + low(h) + bias
    return repair


def full_ids(rec):
    return ids_tensor(rec["prompt_ids"]+rec["tokens"][:-1])


def features(target,records,indices):
    result = {i:[] for i in indices}
    for rec in records:
        seq = full_ids(rec)
        sel = torch.linspace(1,seq.shape[1]-1,min(48,seq.shape[1]-1),device="cuda").long()
        out = target.model(seq,use_cache=False,output_hidden_states=True)
        assert len(out.hidden_states)==33
        for i in indices:
            result[i].append(out.hidden_states[i][0,sel].cpu())
    return {i:torch.cat(parts) for i,parts in result.items()}


def logits(target,rec,valid=False):
    # On validation only the last 48 positions contribute, identically across policies.
    n = min(48,len(rec["tokens"])) if valid else len(rec["tokens"])
    return target(full_ids(rec),use_cache=False,logits_to_keep=n).logits[0].float().log_softmax(-1)


def score(target,records,refs):
    kl,agree,n = 0.,0,0
    for rec,ref in zip(records,refs):
        lp = logits(target,rec,valid=True)
        ref = ref.cuda()
        kl += float((ref.exp()*(ref-lp)).sum())
        agree += int((ref.argmax(-1)==lp.argmax(-1)).sum())
        n += len(ref)
    return {"kl":kl/n,"agreement":agree/n}


def dispersed(scores, count):
    allowed = sorted(scores)
    @lru_cache(None)
    def solve(j,k):
        if k==0:
            return (0.,())
        if j==len(allowed):
            return (float("inf"),())
        i = allowed[j]
        following = j+1
        if following < len(allowed) and allowed[following]==i+1:
            following += 1
        loss,tail = solve(following,k-1)
        return min(solve(j+1,k),(scores[i]+loss,(i,)+tail))
    selected = solve(0,count)[1]
    assert len(selected)==count
    return list(selected)


def generate(target,draft,tokenizer,rec,ref,base):
    lp = logits(target,rec)
    teacher = ref.cuda()
    answer = {"teacher_tokens":len(lp),"kl":float((teacher.exp()*(teacher-lp)).sum(-1).mean()),
              "agreement":float((teacher.argmax(-1)==lp.argmax(-1)).float().mean())}
    cap = protocol["generation_cap"]
    outids,taps = [],[]
    p = len(rec["prompt_ids"])
    inp = ids_tensor(rec["prompt_ids"])
    past = None
    for _ in range(cap):
        out = target(inp,past_key_values=past,use_cache=True,output_hidden_states=True,logits_to_keep=1)
        assert len(out.hidden_states)==33
        past = out.past_key_values
        taps.append(torch.cat([out.hidden_states[i+1] for i in draft.target_layer_ids],-1))
        inp = out.logits[:,-1].argmax(-1,keepdim=True)
        tok = int(inp.item())
        outids.append(tok)
        if tok in LLAMA.stop_ids:
            break
    taps = torch.cat(taps,1)
    n = len(outids)
    match = sum(a==b for a,b in zip(outids,rec["tokens"]))
    offset = 0
    jumps = []
    while offset<n:
        dist = native_logits(draft,target,taps[:,:p+offset],outids[offset],12)
        ids,lp,_ = topk_with_argmax_first(dist,32)
        tree = best_tree(ids.tolist(),lp.tolist(),23)
        jump = accepted(tree,outids[offset+1:])
        jumps.append([offset,jump])
        offset += jump
    assert offset==n
    answer.update(text=tokenizer.decode(outids,skip_special_tokens=True),tokens=outids,
                  ended=outids[-1] in LLAMA.stop_ids,rounds=len(jumps),
                  prefix_tokens=min(160,n),prefix_rounds=sum(r[0]<min(160,n) for r in jumps),
                  trace=jumps)
    if base:
        answer["archived_prefix_matches"] = match
        answer["archive_length"] = len(rec["tokens"])
    return answer


def setup():
    torch.manual_seed(1341)
    torch.set_num_threads(1)
    target = AutoModelForCausalLM.from_pretrained(LLAMA.target,revision=LLAMA.target_revision,
        torch_dtype=torch.bfloat16,device_map="cuda",attn_implementation="eager").eval().requires_grad_(False)
    draft = AutoModel.from_pretrained(LLAMA.dflash,revision=LLAMA.dflash_revision,trust_remote_code=True,
        torch_dtype=torch.bfloat16,device_map="cuda",attn_implementation="eager").eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(snapshot_download(LLAMA.target,revision=LLAMA.target_revision,
        local_files_only=True),local_files_only=True)
    quantize_sphinx(target,draft,MAPS)
    hook = next(iter(target.model.layers[0].mlp.gate_proj._forward_pre_hooks.values()))
    quant = next(cell.cell_contents for cell in hook.__closure__ if isinstance(cell.cell_contents,Quantizer))
    original = [layer.forward for layer in target.model.layers]
    return target, draft, tokenizer, quant, original


def records(ids):
    return [torch.load(BASE/"future_data_sphinx_20261113"/f"{q}.pt",weights_only=True,map_location="cpu") for q in ids]


@torch.no_grad()
def run(save,have):
    target,draft,tokenizer,quant,original = setup()
    fit,valid,test = [records(ids) for ids in (FIT,VALID,TEST)]
    vref = [logits(target,r,True).cpu() for r in valid]
    tref = [logits(target,r).cpu() for r in test]
    def eval_mode(name,mask):
        install_mask(target,original,mask)
        for rec,ref in zip(test,tref):
            key = f'{name}_{rec["question_id"]}'
            if have(key):
                continue
            ans = generate(target,draft,tokenizer,rec,ref,name=="original")
            save(key,ans)
            print(key,len(ans["tokens"]),ans["rounds"],round(ans["agreement"],3),flush=True)
    eval_mode("original",{})
    teacher = features(target,fit,range(5,31))
    windows = {}
    patches = {}
    for start in [10,14,18,20,22]:
        end = start+8
        repair = fit_patch(teacher[start],teacher[end],quant)
        patches[start] = repair
        mask = dict.fromkeys(range(start,end))
        mask[end-1] = repair
        install_mask(target,original,mask)
        windows[start] = score(target,valid,vref)
    start = min(windows,key=lambda i:windows[i]["kl"])
    span = dict.fromkeys(range(start,start+8))
    print("contiguous choice",start,windows,flush=True)
    # Single-layer ablation measured on separate calibration questions. Preserve
    # DFlash tap layers in the dispersed schedule; non-adjacent drops limit drift.
    single = {}
    for i in range(5,30):
        if i in draft.target_layer_ids:
            continue
        install_mask(target,original,{i:None})
        single[i] = score(target,valid,vref)["kl"]
    skipped = dispersed(single,8)
    print("dispersed choice",skipped,flush=True)
    save("selection",{"window_validation":windows,"start":start,"layer_validation_kl":single,"dispersed":skipped})
    eval_mode("block_skip",span)
    eval_mode("block_repair",{**span,start+7:patches[start]})
    eval_mode("spaced_skip",dict.fromkeys(skipped))
    # Fit in forward order on the residual stream actually entering each
    # omitted layer so later patches also see errors from earlier patches.
    trained = {}
    for i in skipped:
        install_mask(target,original,trained)
        x = features(target,fit,[i])[i] if trained else teacher[i]
        trained[i] = fit_patch(x,teacher[i+1],quant)
    eval_mode("spaced_repair",trained)
    install_mask(target,original,{})
