"""Cost-aware EAGLE-3 experiments using the pinned official neural model.

Actual dynamic trees are generated and verified for every configuration; unlike
standard SD, EAGLE features depend on the accepted block, so rank replay alone
cannot establish equivalence. Only first-turn public MT-Bench questions are used.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.sd_targets import DEFAULT, TARGETS, get
# The Llama pair, kept under these names for importers; main() takes --target.
TARGET = TARGETS[DEFAULT].target
DRAFT = TARGETS[DEFAULT].eagle
EAGLE_COMMIT = "cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b"
TRAIN = (81, 91, 101, 111, 121, 131)
HELDOUT = (82, 92, 102, 112, 122, 132)
# --precision name -> eagle3_quantization kind applied uniformly (compiler
# names: mxint8_pot, mxfp4_pot, nvfp4 exist upstream; mxfp8_pot is the FP8
# E4M3 analog of mxint8_pot).
UNIFORM_PRECISIONS = {'mxint8_pot': 'int8_pot', 'mxfp8_pot': 'fp8_pot',
                      'mxfp4_pot': 'fp4_pot', 'nvfp4': 'nvfp4'}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def check_drafter_config(config):
    """The pinned EAGLE drafter builds head_dim = hidden_size / num_attention_heads.

    A checkpoint trained with another head_dim (AngelSlim's Qwen3-4B head uses
    128 where the quotient is 80) cannot be loaded by that code.
    """
    quotient = config["hidden_size"] // config["num_attention_heads"]
    if config.get("head_dim", quotient) != quotient:
        raise ValueError(f"Drafter head_dim {config['head_dim']} differs from hidden/heads = {quotient}; "
                         "the pinned EAGLE code cannot build this drafter")


def drafter_load_problems(own, saved):
    """State names that EaModel's unchecked ``load_state_dict(strict=False)`` dropped.

    ``own`` are the drafter module's state names, ``saved`` the checkpoint's. A
    checkpoint in another layout would leave the drafter at random weights without
    any error. Only the token embedding may be absent: it comes from the target.
    Returns ``(missing, unexpected)``; both must be empty.
    """
    own, saved = set(own), set(saved)
    return sorted(own - saved - {"embed_tokens.weight"}), sorted(saved - own)


def configurations():
    points = [(60,5,10), (32,5,10), (16,5,10), (32,3,8),
              (16,3,8), (24,5,4), (16,5,4), (32,7,4),
              (24,7,4), (16,7,2), (12,5,2), (24,9,2),
              (12,10,1), (8,6,1), (16,3,4), (32,5,8),
              (48,7,6), (24,5,6), (48,9,4)]
    return [{"name": f"N{n}_D{d}_K{k}", "nodes": n, "depth": d, "width": k}
            for n,d,k in points]


def choose_config(config, recent):
    if "adaptive" not in config:
        return config
    branch = "high" if recent >= config["adaptive"]["threshold"] else "low"
    return config["adaptive"][branch]


def validate_config(config):
    if "adaptive" in config:
        for branch in ("low", "high"):
            validate_config(config["adaptive"][branch])
        return
    n,d,k = (config[key] for key in ("nodes", "depth", "width"))
    if min(n,k) < 1 or d < 0 or n - 1 > k + d*k*k:
        raise ValueError(f"Invalid candidate-pool capacity: {config}")
    if config.get('spine') and config.get('early_stop'):
        raise ValueError('A reserved deep spine requires full expansion')
    if config.get('lookup') and config.get('row_budget', n) < n:
        raise ValueError('Lookup row budget must preserve the base tree')


def set_config(model, config):
    validate_config(config)
    layer = model.ea_layer
    layer.total_tokens = config["nodes"] - 1
    layer.depth = config["depth"]
    layer.top_k = config["width"]
    layer._search_early_stop = config.get('early_stop',False)
    layer._search_spine = config.get('spine',False)
    layer.init_tree()


def allocate_cache(model, length=4096):
    from eagle.model.kv_cache import initialize_past_key_values
    if not hasattr(model, "past_key_values"):
        (model.past_key_values, model.past_key_values_data,
         model.current_length_data) = initialize_past_key_values(model.base_model, max_length=length)
    model.current_length_data.zero_()
    model.base_model.model.tree_mask = None
    model.base_model.model.tree_mode = None
    model.ea_layer.reset_kv()


def evaluate_typical(logits, candidates, temperature, threshold, alpha, retrieve=None):
    """Medusa's typical acceptance on EAGLE candidate rows (lossy).

    A drafted token is accepted when the target, at ``temperature``, gives it
    more than ``min(threshold, alpha * exp(-entropy))``; a round keeps the
    longest accepted prefix and, among ties, the most likely row (Medusa
    ``evaluate_posterior``, typical branch).  The token after the accepted
    path stays the target's argmax.  ``temperature=None`` evaluates greedy
    matching and only fills the diagnostics.

    Returns ``best, accept, next_logits, info``.  ``info`` records, on the
    same tree logits: what greedy matching would have accepted and whether
    that stop was contested (the tree held a child of the last
    greedy-accepted node); whether the chosen row shares greedy's accepted
    prefix (a longer round that does not is a branch switch, not a waived
    miss); whether the chosen stop was contested; per accepted drafted token
    whether it was not the target's argmax, how many of those tie the row
    maximum exactly (BF16 logit ties), the rank and temperature-1 probability
    of each non-argmax token, and the summed temperature-1 log-probability of
    the accepted drafted tokens.

    ``retrieve`` (the row -> tree-node index table) lets probabilities and
    entropy be computed once per tree node instead of once per row slot; the
    result is identical.
    """
    import torch
    cand = candidates[:, 1:].to(logits.device)
    valid = cand >= 0                     # padded path slots are -1
    body = logits[:, :-1]
    top = body.argmax(-1)
    greedy_lengths = torch.cumprod((cand == top).int(), 1).sum(1)
    greedy = int(greedy_lengths.max())
    greedy_best = int(greedy_lengths.argmax())

    def contested_after(row, length):
        if length + 1 >= candidates.shape[1]:
            return False
        same = (candidates[:, :length + 1] == candidates[row, :length + 1]).all(1)
        return bool((candidates[same, length + 1] >= 0).any())

    info = {"greedy": greedy, "greedy_contested": contested_after(greedy_best, greedy)}
    if temperature is None:
        best = torch.tensor(greedy_best if greedy else 0, dtype=torch.long, device=candidates.device)
        accept = greedy_lengths.max()
    else:
        rows_n, slots = cand.shape
        if retrieve is None:
            keys = torch.arange(rows_n * slots, device=logits.device).reshape(rows_n, slots)
        else:
            keys = retrieve[:, :-1].to(logits.device)
        nodes, inverse = torch.unique(keys, return_inverse=True)
        flat = inverse.reshape(-1)
        first = torch.full((nodes.numel(),), flat.numel(), dtype=torch.long, device=logits.device)
        first.scatter_reduce_(0, flat, torch.arange(flat.numel(), device=logits.device), reduce="amin")
        prob = torch.softmax(body.reshape(rows_n * slots, -1)[first].float() / temperature, -1)   # [nodes, vocab]
        entropy = -(prob * torch.log(prob + 1e-5)).sum(-1)
        limit = torch.minimum(torch.full_like(entropy, threshold), torch.exp(-entropy) * alpha)
        cand_prob = prob[inverse, cand.clamp_min(0)]
        lengths = torch.cumprod(((cand_prob > limit[inverse]) & valid).int(), 1).sum(1)
        accept = lengths.max()
        if accept == 0:
            best = torch.tensor(0, dtype=torch.long, device=candidates.device)
        else:
            rows = torch.where(lengths == accept)[0]
            best = rows[torch.log(cand_prob[rows, :accept]).sum(-1).argmax()].to(torch.long)
    row, n = int(best), int(accept)
    picked = body[row, :n].float()
    tokens = cand[row, :n]
    token_logit = picked.gather(-1, tokens.unsqueeze(-1)).squeeze(-1) if n else picked.new_zeros(0)
    relaxed_mask = tokens != top[row, :n]
    logp = token_logit - torch.logsumexp(picked, -1) if n else token_logit
    ranks = (picked > token_logit.unsqueeze(-1)).sum(-1) if n else token_logit.long()
    info.update(
        on_greedy_path=bool((candidates[row, :greedy + 1] == candidates[greedy_best, :greedy + 1]).all()),
        contested=contested_after(row, n),
        relaxed_mask=relaxed_mask.tolist(),
        tie_tokens=int((relaxed_mask & (token_logit == picked.max(-1).values)).sum()) if n else 0,
        relaxed_detail=[[int(r), round(float(q), 4)] for r, q, m in
                        zip(ranks.tolist(), logp.exp().tolist(), relaxed_mask.tolist()) if m],
        logprob_sum=float(logp.sum()) if n else 0.0)
    return best, accept, logits[best, accept], info


def generate(model, prompt_ids, config, maximum, stops, typical=None):
    """Official greedy acceptance and KV gather, without unused final drafting.

    ``typical`` = (temperature, threshold, alpha) switches the acceptance rule
    to Medusa's typical acceptance (lossy; see ``evaluate_typical``).

    Carry processes accepted target features with shifted token embeddings.
    Every expansion round and every speculative physical cache position is
    recorded, even if the selected target tree discards that candidate.
    """
    import torch
    from eagle.model.utils import evaluate_posterior, tree_decoding
    allocate_cache(model)
    ids = prompt_ids.clone()
    prompt_length = ids.shape[1]
    started = time.perf_counter()
    outputs, logits, _ = model(ids, past_key_values=model.past_key_values, output_orig=True)
    features = torch.cat(outputs["hidden_states"], dim=-1)
    pending = logits[:, -1:].argmax(-1)
    torch.cuda.synchronize()
    prefill_seconds = time.perf_counter() - started
    started = time.perf_counter()
    rows, recent = [], 4.0
    while ids.shape[1] - prompt_length < maximum:
        chosen = choose_config(config, recent)
        set_config(model, chosen)
        carry_width = features.shape[1]
        root_prefix = ids.shape[1]
        draft, retrieve, mask, positions = model.ea_layer.topK_genrate(
            features, torch.cat((ids, pending), dim=1), model.base_model.lm_head, None)
        model.base_model.model.tree_mask = mask
        tree_logits, tree_features, _ = tree_decoding(
            model, draft, model.past_key_values, positions, ids, retrieve)
        padded = torch.cat((draft, torch.full((1,1), -1, dtype=torch.long, device=ids.device)), dim=1)
        candidates = padded[0, retrieve]
        if typical is None:
            best, accepted, next_logits = evaluate_posterior(tree_logits, candidates, None)
            _, _, _, info = evaluate_typical(tree_logits, candidates, None, 0, 0)
        else:
            best, accepted, next_logits, info = evaluate_typical(tree_logits, candidates, *typical, retrieve=retrieve)
        raw_count = int(accepted) + 1
        count = min(raw_count, maximum - (ids.shape[1] - prompt_length))
        block = candidates[best, :count]
        for j, token in enumerate(block.tolist()):
            if token in stops:
                count = j + 1
                break
        block = candidates[best, :count]
        selected = retrieve[best, :count] + root_prefix
        for data in model.past_key_values_data:
            gathered = data[..., selected.to(data.device), :]
            data[..., root_prefix:root_prefix + count, :].copy_(gathered)
        model.current_length_data.fill_(root_prefix + count)
        features = tree_features[:, retrieve[best, :count]]
        pending = next_logits.argmax().reshape(1,1)
        ids = torch.cat((ids, block[None].to(ids.device)), dim=1)
        actual_depth = model.ea_layer._search_expansions
        rows.append({"prefix": root_prefix, "nodes": draft.shape[1], "depth": actual_depth,
                     "configured_depth":chosen['depth'],"bound_checks":model.ea_layer._search_bound_checks,
                     "width": chosen["width"], "carry_width": carry_width,
                     "initial_carry": len(rows) == 0, "appended": count,
                     "raw_appended": raw_count, "tree_max_depth": int(positions.max()),
                     "candidate_pool": chosen["width"] + actual_depth*chosen["width"]**2,
                     "draft_speculative_slots": actual_depth*chosen["width"],
                     "recent_before": recent, "greedy_appended": info["greedy"] + 1,
                     "greedy_contested": info["greedy_contested"],
                     # diagnostics over the tokens actually emitted (block[0] is the argmax root)
                     "relaxed_tokens": sum(info["relaxed_mask"][:count - 1]),
                     "on_greedy_path": info["on_greedy_path"], "contested": info["contested"],
                     "tie_tokens": info["tie_tokens"], "relaxed_detail": info["relaxed_detail"],
                     "logprob_sum": info["logprob_sum"], "drafted_accepted": int(accepted),
                     "stop_relaxed": bool(count >= 2 and int(block[-1]) in stops and info["relaxed_mask"][count - 2])})
        recent = .75*recent + .25*raw_count
        if int(block[-1]) in stops:
            break
    torch.cuda.synchronize()
    return {"tokens": ids[0,prompt_length:].tolist(), "steps": rows,
            "prefill_seconds": prefill_seconds, "decode_seconds": time.perf_counter()-started}


def baseline(model, prompt, maximum, stops):
    import torch
    allocate_cache(model)
    result = []
    incoming = prompt
    for _ in range(maximum):
        _, logits, _ = model(incoming, past_key_values=model.past_key_values, output_orig=True)
        incoming = logits[:, -1:].argmax(-1)
        token = int(incoming.item())
        result.append(token)
        if token in stops:
            break
    return result


def reference_features(model, prompt, maximum, stops):
    """Sequential target features, aligned with each input token position."""
    import torch
    allocate_cache(model)
    result, features = [], []
    incoming = prompt
    for i in range(maximum + 1):
        outputs, logits, _ = model(incoming, past_key_values=model.past_key_values, output_orig=True)
        features.append(torch.cat(outputs['hidden_states'],dim=-1).cpu())
        if i == maximum or (result and result[-1] in stops):
            break
        incoming = logits[:, -1:].argmax(-1)
        result.append(int(incoming.item()))
    return result, torch.cat(features,dim=1)


def longest_match(paths, draft_ids, tokens, offset):
    best_path, best_count = None, 0
    for path in paths:
        count = 0
        for node in path:
            if node < 0 or offset+count >= len(tokens) or draft_ids[node] != tokens[offset+count]:
                break
            count += 1
        if count > best_count:
            best_path,best_count = path,count
    return best_path,best_count


def generate_from_reference(model, prompt, tokens, all_features, config, verify_bound=0):
    """Run every actual EAGLE draft branch against a fixed target oracle.

    Both target tokens and the multi-layer features are from sequential target
    execution. This isolates proposal efficiency; it does not validate batched
    quantized target verification or give GPU end-to-end throughput.
    """
    import torch
    model.ea_layer.reset_kv()
    device = prompt.device
    prefix = prompt.shape[1]
    all_ids = torch.cat((prompt,torch.tensor([tokens],device=device)),dim=1)
    features = all_features[:,:prefix].to(device)
    offset, recent, rows = 0, 4.0, []
    started = time.perf_counter()
    while offset < len(tokens):
        chosen = choose_config(config,recent)
        set_config(model,chosen)
        carry = features.shape[1]
        saved_kv = model.ea_layer.stable_kv
        draft,retrieve,mask,positions = model.ea_layer.topK_genrate(
            features,all_ids[:,:prefix+offset+1],model.base_model.lm_head,None)
        actual_depth = model.ea_layer._search_expansions
        bound_checks = model.ea_layer._search_bound_checks
        compared = False
        checked = sum(row.get('bound_tree_verified',False) for row in rows)
        if chosen.get('early_stop') and checked<verify_bound and (not rows or actual_depth<chosen['depth']):
            stable = model.ea_layer.stable_kv
            model.ea_layer.stable_kv = saved_kv
            model.ea_layer._search_early_stop = False
            original = model.ea_layer.topK_genrate(features,all_ids[:,:prefix+offset+1],model.base_model.lm_head,None)
            for a,b in zip((draft,retrieve,mask,positions),original):
                torch.testing.assert_close(a,b,rtol=0,atol=0)
            model.ea_layer.stable_kv = stable
            model.ea_layer._search_early_stop = True
            compared = True
        draft_ids = draft[0].tolist()
        best_path,best_count = longest_match(retrieve.tolist(),draft_ids,tokens,offset)
        assert best_count >= 1 and draft_ids[0] == tokens[offset]
        extra = {}
        nodes = draft.shape[1]
        if chosen.get('lookup'):
            from tools.spare_rows_search import lookup_paths, extend_paths, matched_prefix
            known = all_ids[0,:prefix+offset+1].tolist()
            proposals = [[draft_ids[0]] + path for path in lookup_paths(known, **chosen['lookup'])]
            base_paths = [[draft_ids[i] for i in path if i >= 0] for path in retrieve.tolist()]
            paths, nodes = extend_paths(base_paths, proposals, chosen['row_budget'])
            combined_count = matched_prefix(paths, tokens, offset)
            extra = {'base_appended': best_count, 'lookup_added_tokens': combined_count-best_count,
                     'lookup_proposals': len(proposals), 'base_nodes': draft.shape[1]}
            best_count = combined_count
        rows.append({'prefix':prefix+offset,'nodes':nodes,'depth':actual_depth,
                     'configured_depth':chosen['depth'],'bound_checks':bound_checks,'bound_tree_verified':compared,
                     'width':chosen['width'],'carry_width':carry,'initial_carry':offset==0,
                     'appended':best_count,'raw_appended':best_count,'tree_max_depth':int(positions.max()),
                     'candidate_pool':chosen['width']+actual_depth*chosen['width']**2,
                     'draft_speculative_slots':actual_depth*chosen['width'],'recent_before':recent, **extra})
        features = all_features[:,prefix+offset:prefix+offset+best_count].to(device)
        offset += best_count
        recent = .75*recent + .25*best_count
    torch.cuda.synchronize()
    return {'tokens':tokens,'steps':rows,'prefill_seconds':None,
            'decode_seconds':time.perf_counter()-started,'oracle_replay':True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs", type=Path)
    parser.add_argument("--question-ids", default=",".join(map(str,TRAIN)))
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--precision", choices=('bf16','draft_int6','target_mixed','sphinx_mixed','weights_nf4',
                                                *UNIFORM_PRECISIONS),default='bf16')
    parser.add_argument("--quantization-maps", type=Path)
    parser.add_argument("--reference-source", type=Path)
    parser.add_argument("--verify-bound", type=int,default=0)
    parser.add_argument("--no-baseline", action="store_true",
                        help="skip the sequential greedy reference (matching_prefix / greedy_equal become meaningless)")
    parser.add_argument("--typical", default=None,
                        help="temperature,threshold,alpha: Medusa typical acceptance on the live path (lossy), e.g. 0.7,0.09,0.3")
    parser.add_argument("--prompt-format", choices=("system", "user_only"), default="system",
                        help="user_only = the first user turn alone through the chat template, exactly as "
                             "tools/future_feature_probe.py (E43 / DFlash replay) builds its prompts")
    parser.add_argument("--target", choices=sorted(TARGETS), default=DEFAULT,
                        help="target + EAGLE-3 drafter pair from tools/sd_targets.py")
    parser.add_argument("--draft-rope-theta", type=float, default=None,
                        help="override the drafter's RoPE base. EAGLE's training code ignores the config and uses "
                             "10000; its runtime reads rope_theta from the drafter's config (Qwen3: 1000000)")
    args = parser.parse_args()
    spec = get(args.target)
    typical = tuple(map(float, args.typical.split(','))) if args.typical else None
    if typical and typical[0] <= 0:
        raise ValueError('--typical needs a temperature above 0 (use greedy acceptance instead)')
    if typical and args.oracle:
        raise ValueError('Typical acceptance changes the output; it needs live verification, not oracle replay')
    import urllib.request
    import torch
    from eagle.model.ea_model import EaModel
    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    args.output.mkdir(parents=True, exist_ok=True)
    question_file = Path("/tmp/eagle3_mtbench_questions.jsonl")
    if not question_file.exists():
        urllib.request.urlretrieve("https://raw.githubusercontent.com/lm-sys/FastChat/main/fastchat/llm_judge/data/mt_bench/question.jsonl", question_file)
    wanted = set(map(int, args.question_ids.split(",")))
    questions = [json.loads(line) for line in question_file.read_text().splitlines() if line.strip()]
    questions = [q for q in questions if q["question_id"] in wanted]
    assert len(questions) == len(wanted)
    configs = json.loads(args.configs.read_text()) if args.configs else configurations()
    if args.smoke:
        configs = configs[:1] + [configurations()[6]]
    for config in configs:
        validate_config(config)
        if config.get('lookup') and not args.oracle:
            raise ValueError('Lookup augmentation currently supports proposal oracle replay only')
    from huggingface_hub import hf_hub_download, snapshot_download, try_to_load_from_cache
    draft_file = lambda name: hf_hub_download(spec.eagle, name, revision=spec.eagle_revision)
    check_drafter_config(json.loads(Path(draft_file("config.json")).read_text()))
    # EaModel takes no revision. A pinned entry hands it local snapshot folders, so the target is
    # the commit the DFlash probe loads; the Llama entry keeps its historical default-branch load.
    target_path, draft_path, target_revision = spec.target, spec.eagle, None
    if spec.eagle_revision:
        target_revision = spec.target_revision
        target_path = snapshot_download(spec.target, revision=target_revision)
        draft_path = snapshot_download(spec.eagle, revision=spec.eagle_revision,
                                       allow_patterns=["config.json", "pytorch_model.bin"])
    model = EaModel.from_pretrained(base_model_path=target_path, ea_model_path=draft_path,
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="auto",
        use_eagle3=True, total_token=60, depth=5, top_k=10).eval()
    saved = torch.load(draft_file("pytorch_model.bin"), map_location="cpu", weights_only=True)
    missing, unexpected = drafter_load_problems(model.ea_layer.state_dict(), saved)
    if missing or unexpected:
        raise ValueError(f"{spec.eagle} did not load into the EAGLE-3 drafter: "
                         f"missing {missing[:6]}, unexpected {unexpected[:6]}")
    del saved
    if args.draft_rope_theta is None:
        args.draft_rope_theta = spec.eagle_rope_theta
    if args.draft_rope_theta:
        attention = model.ea_layer.midlayer.self_attn
        attention.config.rope_theta = args.draft_rope_theta
        attention._init_rope()
        attention.rotary_emb.to(device=model.ea_layer.lm_head.weight.device, dtype=model.base_model.dtype)
        assert attention.rotary_emb.base == args.draft_rope_theta
    print('DRAFT ROPE BASE', model.ea_layer.midlayer.self_attn.rotary_emb.base, flush=True)
    from tools.eagle3_early_stop import install as install_bound
    bound_provenance = install_bound(model.ea_layer)
    provenance = {'model_config_cache_paths':{
        spec.target:str(try_to_load_from_cache(spec.target,'config.json',revision=target_revision)),
        spec.eagle:str(try_to_load_from_cache(spec.eagle,'config.json',revision=spec.eagle_revision))},
        'source_sha256':{name:hashlib.sha256((ROOT/'tools'/name).read_bytes()).hexdigest()
                         for name in ('eagle3_search.py','eagle3_quantization.py','eagle3_early_stop.py',
                                      'spare_rows_search.py','sd_targets.py')},
                  'early_stop':bound_provenance}
    if args.precision != 'bf16':
        from tools.eagle3_quantization import Quantizer,install
        quantizer = Quantizer(args.quantization_maps,model.ea_layer.lm_head.weight.device,compile_kernel=True)
        if args.precision in UNIFORM_PRECISIONS:
            # One format for weights, activations, head input and attention
            # operands, on target and drafter alike (compiler uniform_config).
            kind = UNIFORM_PRECISIONS[args.precision]
            uniform = dict(activation=kind, weight=kind, attention=kind, head=kind)
            print('QUANTIZE TARGET',install(model.base_model,quantizer,**uniform),flush=True)
            print('QUANTIZE DRAFT',install(model.ea_layer,quantizer,**uniform),flush=True)
        elif args.precision == 'weights_nf4':
            # NF4 weights only; activations, attention and KV stay BF16, so
            # the weight-quantized target's own sequential output is the reference.
            print('QUANTIZE TARGET',install(model.base_model,quantizer,None),flush=True)
            print('QUANTIZE DRAFT',install(model.ea_layer,quantizer,None),flush=True)
        else:
            if args.precision in ('target_mixed','sphinx_mixed') and not (args.oracle and args.reference_source):
                print('QUANTIZE TARGET',install(model.base_model,quantizer,'nf4_6'),flush=True)
            if args.precision != 'target_mixed':
                print('QUANTIZE DRAFT',install(model.ea_layer,quantizer,'int6'),flush=True)
    tokenizer = model.get_tokenizer()
    stops = {tokenizer.eos_token_id, *(tokenizer.convert_tokens_to_ids(token) for token in spec.stop_tokens)}
    assert None not in stops and tokenizer.unk_token_id not in stops, f"Stop token unknown to the tokenizer: {stops}"
    prompts, saved_features = {}, {}
    baseline_file = args.output / "baselines.json"
    references = json.loads(baseline_file.read_text()) if baseline_file.exists() else {}
    if args.reference_source:
        assert args.oracle, 'Reference reuse is only supported for oracle replay'
        source_evidence = next(args.reference_source.glob('N*.json'))
        evidence = json.loads(source_evidence.read_text())
        assert evidence['max_tokens'] == args.max_tokens
        assert evidence.get('target', TARGET) == spec.target, 'Reference stage belongs to another target'
        target_kind = lambda p: ('mixed' if p in ('target_mixed','sphinx_mixed') else 'nf4_weights' if p == 'weights_nf4'
                                 else p if p in UNIFORM_PRECISIONS else 'bf16')
        assert target_kind(evidence['precision']) == target_kind(args.precision)
        references = json.loads((args.reference_source/'baselines.json').read_text())
        write_json(baseline_file,references)
    for question in questions:
        qid = str(question["question_id"])
        if args.prompt_format == "user_only":
            ids = tokenizer.apply_chat_template([{"role":"user", "content":question["turns"][0]}],
                                                add_generation_prompt=True, return_tensors="pt",
                                                **spec.template_kwargs).cuda()
        else:
            prompt = tokenizer.apply_chat_template([
                {"role":"system", "content":"You are a helpful assistant."},
                {"role":"user", "content":question["turns"][0]}], tokenize=False, add_generation_prompt=True,
                **spec.template_kwargs)
            ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.cuda()
        prompts[qid] = ids
        feature_file = (args.reference_source or args.output) / f'features_{qid}.pt'
        if qid in references:
            assert references[qid]['prompt_ids'] == ids[0].tolist()
        if qid not in references or (args.oracle and not feature_file.exists()):
            if args.oracle:
                tokens,features = reference_features(model,ids,args.max_tokens,stops)
                torch.save(features,feature_file)
            else:
                tokens = [] if args.no_baseline else baseline(model,ids,args.max_tokens,stops)
            references[qid] = {"tokens": tokens,
                               "prompt_ids": ids[0].tolist(), "category": question["category"]}
            write_json(baseline_file, references)
        if args.oracle:
            saved_features[qid] = torch.load(feature_file,weights_only=True)
        print("BASELINE", qid, len(references[qid]["tokens"]), flush=True)
    for config in configs:
        output = args.output / (config["name"] + ".json")
        if output.exists() and json.loads(output.read_text()).get("status") == "complete":
            done = json.loads(output.read_text())
            rule = dict(zip(("temperature","threshold","alpha"),typical)) if typical else None
            if (done.get("typical") != rule or done.get("precision") != args.precision
                    or done.get("max_tokens") != args.max_tokens or done.get("target", TARGET) != spec.target):
                raise ValueError(f"{output} holds a different rule, precision, token cap or target; use a fresh stage")
            print("REUSE", config["name"], flush=True)
            continue
        records = []
        for question in questions:
            qid = str(question["question_id"])
            ref = references[qid]["tokens"]
            result = (generate_from_reference(model,prompts[qid],ref,saved_features[qid],config,args.verify_bound)
                      if args.oracle else generate(model, prompts[qid], config, args.max_tokens, stops, typical))
            common = 0
            while common < min(len(ref), len(result["tokens"])) and ref[common] == result["tokens"][common]:
                common += 1
            result.update(question_id=int(qid), category=question["category"],
                          greedy_equal=result["tokens"] == ref, matching_prefix=common,
                          prompt_tokens=prompts[qid].shape[1])
            records.append(result)
            print("RESULT", config["name"], qid, len(result["tokens"]), len(result["steps"]),
                  "equal", result["greedy_equal"], flush=True)
        write_json(output, {"status":"complete", "config":config, "records":records,
                   "precision":args.precision, "cache":"floating BF16; no native KIVI",
                   "oracle_replay":args.oracle, "target":spec.target, "draft":spec.eagle,
                   "target_key":spec.key, "target_revision":target_revision,
                   "draft_revision":spec.eagle_revision,
                   "template_kwargs":spec.template_kwargs,
                   "typical":dict(zip(("temperature","threshold","alpha"),typical)) if typical else None,
                   "eagle_commit":EAGLE_COMMIT, "max_tokens":args.max_tokens,
                   "prompt_format":args.prompt_format, "draft_rope_theta":args.draft_rope_theta,
                   "provenance":provenance,
                   "reference_source":str(args.reference_source) if args.reference_source else None,
                   "question_file_sha256":hashlib.sha256(question_file.read_bytes()).hexdigest()})


if __name__ == "__main__":
    main()
