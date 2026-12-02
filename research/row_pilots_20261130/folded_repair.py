"""Recover the half-width FFN with a ridge update folded into its stored NF4 weights."""
import torch
from torch.nn import functional as F

from gpu_pilot import LLAMA, PairedMLP, accepted, best_tree, ids_tensor, native_logits, topk_with_argmax_first


@torch.no_grad()
def compress(layer, samples, quant):
    train = torch.cat(samples[:-2]).cuda()
    tune = torch.cat(samples[-2:]).cuda()
    x = torch.cat([train, tune])
    y = layer(x).float()
    n = len(train)
    imp = (F.silu(layer.gate_proj(train))*layer.up_proj(train)).float().square().mean(0)
    imp *= layer.down_proj.weight.float().square().mean(0)
    keep = imp.topk(len(imp)//2).indices.sort().values
    mlp = PairedMLP(layer, keep, quant).requires_grad_(False)

    def gated(view):
        a = mlp.act(view, True)
        return mlp.act(F.silu(F.linear(a, mlp.g))*F.linear(a, mlp.u), True).float()

    a = gated(x)
    b = gated(x*mlp.left.to(x.dtype))
    base = mlp.d.float()
    w = y[:n].square().mean(-1, keepdim=True).clamp_min(1e-8).rsqrt()
    w = w.clamp(max=4*w.median())
    best, err, solo, solo_error = None, None, None, None
    gains = torch.zeros_like(mlp.right)
    for gain in (0., -.25, .25):
        z = a + gain*b
        weighted = z[:n]*w
        gram = weighted @ weighted.T
        gram.diagonal().add_(.25*gram.diagonal().mean())
        residual = (y[:n] - z[:n]@base.T)*w
        correction = torch.linalg.solve(gram, residual).T @ weighted
        # The update replaces the stored down matrix. Re-form the 64-channel NF4
        # groups after individual neuron selection and after the floating-point fit.
        down = quant((base+correction).bfloat16(), "nf4_6")
        prediction = z[n:] @ down.float().T
        error = (prediction-y[n:]).square().mean(0)
        if gain == 0.:
            solo = down
            solo_error = float(error.mean()/y[n:].square().mean())
            best, err = down.clone(), error
        else:
            improved = error < err
            best[improved] = down[improved]
            err = torch.minimum(err,error)
            gains[improved] = gain
    mlp.d.copy_(best)
    mlp.right.copy_(gains)
    return mlp, solo, {"single_validation_nmse":solo_error,
                       "paired_validation_nmse":float(err.mean()/y[n:].square().mean()),
                       "outputs_using_second_view":int(gains.count_nonzero())}


@torch.no_grad()
def reference(target, rec):
    seq = rec["tokens"]
    ids = ids_tensor(rec["prompt_ids"]+seq[:-1])
    return target(ids,use_cache=False).logits[0,-len(seq):].float().log_softmax(-1).cpu()


@torch.no_grad()
def evaluate(target, draft, tokenizer, rec, reference_logp):
    baseline = reference_logp.cuda()
    seq = rec["tokens"]
    ids = ids_tensor(rec["prompt_ids"]+seq[:-1])
    logp = target(ids,use_cache=False).logits[0,-len(seq):].float().log_softmax(-1)
    result = {"teacher_tokens":len(seq),
              "agreement":float((baseline.argmax(-1)==logp.argmax(-1)).float().mean()),
              "teacher_kl":float((baseline.exp()*(baseline-logp)).sum(-1).mean()),
              "reference_nll":float(F.nll_loss(logp,ids_tensor(seq)[0]))}
    # Build a new sequential reference and feature history for this changed target.
    inp = ids_tensor(rec["prompt_ids"])
    past, tokens, features = None, [], []
    for _ in range(160):
        out = target(inp, past_key_values=past, use_cache=True, output_hidden_states=True, logits_to_keep=1)
        features.append(torch.cat([out.hidden_states[i+1] for i in draft.target_layer_ids],-1))
        past = out.past_key_values
        inp = out.logits[:,-1].argmax(-1,keepdim=True)
        tok = int(inp.item())
        tokens.append(tok)
        if tok in LLAMA.stop_ids:
            break
    features = torch.cat(features,1)
    offset = 0
    rounds = 0
    while offset < len(tokens):
        prefix = len(rec["prompt_ids"])+offset
        logits = native_logits(draft,target,features[:,:prefix],tokens[offset],12)
        ids, lp, _ = topk_with_argmax_first(logits,32)
        nodes = best_tree(ids.tolist(),lp.tolist(),23)
        offset += accepted(nodes,tokens[offset+1:])
        rounds += 1
    result.update(text=tokenizer.decode(tokens,skip_special_tokens=True), output_tokens=len(tokens),
                  ended=tokens[-1] in LLAMA.stop_ids, replay_rounds=rounds)
    return result


@torch.no_grad()
def run(target, draft, tokenizer, test, xs, quant, save):
    originals = [layer.mlp for layer in target.model.layers]
    fitted, solo, data = [], [], []
    for i, orig in enumerate(originals):
        m, d, stats = compress(orig, xs[i], quant)
        fitted.append(m)
        solo.append(d)
        data.append(stats)
        if i%8==7:
            print("folded layer",i,flush=True)
    # Retain the six most sensitive FFNs to leave 26 layers of hardware savings.
    protect = sorted(range(len(data)),key=lambda i:data[i]["single_validation_nmse"],reverse=True)[:6]
    result = {"full_width_layers":protect,"calibration":data,"questions":{}}
    refs = [reference(target,rec) for rec in test]
    try:
        for mode in ("paired","half"):
            for i, layer in enumerate(target.model.layers):
                if i not in protect:
                    fitted[i].mode = mode
                    if mode=="half":
                        fitted[i].d.copy_(solo[i])
                    layer.mlp = fitted[i]
            for rec, ref in zip(test,refs):
                metric = evaluate(target,draft,tokenizer,rec,ref)
                q = rec["question_id"]
                result["questions"].setdefault(q,{})[mode]=metric
                print("folded quality",q,mode,round(metric["agreement"],3),metric["replay_rounds"],flush=True)
    finally:
        for layer, orig in zip(target.model.layers, originals):
            layer.mlp = orig
    save("folded_gpu",result)
