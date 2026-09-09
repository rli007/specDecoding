"""Rank-tree search with fixed topology, explicit frontier costs and cache guards.

For a fixed prefix-closed rank tree, the accepted target path is determined by
the draft rank of each true target token. Off-path logits cannot affect a fixed
rank topology or its forward widths. We screen using that fact, then execute
all branches for finalists. This is conditional on sequential target traces;
compiled tree numerical equivalence remains a separate validation obligation.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import heapq
import json
import math
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.standard_sd_search import write_json, generator_args, interpolate


def ranked_tokens(logits, width=8):
    """Descending score, then ascending token ID, including ties at cutoff."""
    import torch
    scores = logits.float().reshape(-1)
    threshold = scores.topk(width).values[-1]
    candidates = torch.nonzero(scores >= threshold).flatten()
    order = scores[candidates].argsort(descending=True, stable=True)
    ids = candidates[order[:width]]
    probabilities = (scores[ids] - scores.logsumexp(0)).exp()
    return ids.tolist(), probabilities.tolist()


def collect(args):
    import torch
    from tools.run_quantized_sd_two_phase import build_one, initialize_one
    previous = json.loads(args.agreement.read_text())
    if previous["draft_qconfig"] != args.qconfig or previous["draft_model"] != args.draft_model:
        raise ValueError("Source agreement settings do not match")
    torch.set_num_threads(args.threads)
    start = time.monotonic()
    common, draft, _, device = build_one(generator_args(args), args.draft_model)
    records = []
    mismatches = 0
    with torch.inference_mode():
        for original in previous["records"]:
            record = dict(original)
            logits = initialize_one(draft, torch.tensor([record["prompt_ids"]], device=device), common.SEQ_BLOCK)
            ids, probabilities, ranks = [], [], []
            for offset, target in enumerate(record["target_tokens"]):
                top, prob = ranked_tokens(logits, args.rank_width)
                ids.append(top)
                probabilities.append(prob)
                ranks.append(top.index(target) + 1 if target in top else args.rank_width + 1)
                mismatches += top[0] != record["draft_argmax"][offset]
                if offset + 1 < len(record["target_tokens"]):
                    logits = draft.step(target, len(record["prompt_ids"]) + offset)
            record.update(draft_top_ids=ids, draft_top_probabilities=probabilities, target_ranks=ranks)
            records.append(record)
            payload = {k: previous[k] for k in ("draft_model", "draft_qconfig", "draft_kivi", "draft_revision",
                       "target_trace_sha256", "voyager_commit", "prediction_rule")}
            payload.update(status="complete" if len(records) == len(previous["records"]) else "running",
                rank_width=args.rank_width, records=records, prior_argmax_mismatches=mismatches,
                source_agreement=str(args.agreement), collector_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                elapsed_seconds=time.monotonic() - start)
            write_json(args.output, payload)
            print(f"ranked {record['question_id']}/{record['turn_index']} "
                  f"top1={ranks.count(1)} top2={sum(r<=2 for r in ranks)} "
                  f"elapsed={time.monotonic()-start:.1f}s", flush=True)
    if mismatches:
        raise AssertionError(f"{mismatches} argmax values differ from the validated chain source")


def normalize(paths):
    """Parent-before-child priority is part of the boundary pruning policy."""
    result, seen = [], {()}
    for item in paths:
        path = tuple(item)
        if path in seen:
            continue
        if not path or path[:-1] not in seen or any(r < 1 or r > 8 for r in path):
            raise ValueError(f"Invalid rank path {path}")
        result.append(path)
        seen.add(path)
    return tuple(result)


def active_tree(paths, prefix, remaining, residual=128):
    # Physical speculative node slots, not logical depth, consume the residual.
    # The pending target root occupies one slot; no speculative write may fold.
    maximum = max(0, residual - ((prefix - 1) % residual) - 2) if residual else len(paths)
    maximum_depth = remaining - 1
    return tuple(p for p in paths if len(p) <= maximum_depth)[:maximum]


def shape_info(paths):
    available = set(paths)
    internal = {p[:-1] for p in paths if len(p) > 1}
    frontiers = Counter(len(p) for p in internal)
    branching = Counter(p[:-1] for p in paths)
    return {"nodes": len(paths), "depth": max(map(len, paths), default=0),
            "internal": internal, "frontier_widths": tuple(frontiers[d] for d in sorted(frontiers)),
            "branching_parents": sum(width > 1 for width in branching.values()), "available": available}


def simulate(record, paths, adaptive=None):
    rows, offset = [], 0
    info_cache = {}
    chain_budget = 8
    recent = 0.5
    while offset < len(record["target_tokens"]):
        selected = paths
        requested_chain = adaptive["chain_depth"] if adaptive else 0
        if adaptive and adaptive.get("chain_policy") == "heuristic":
            requested_chain = chain_budget
        if adaptive and adaptive.get("chain_policy") == "recent":
            requested_chain = adaptive["chain_depth"] if recent >= 0.8 else 4
        if adaptive and record["draft_top_probabilities"][offset][0] >= adaptive["threshold"]:
            selected = tuple((1,) * depth for depth in range(1, requested_chain + 1))
        prefix = len(record["prompt_ids"]) + offset
        active = active_tree(selected, prefix, len(record["target_tokens"]) - offset,
                             record.get("target_residual_length", 128))
        if active not in info_cache:
            info_cache[active] = shape_info(active)
        info = info_cache[active]
        path = ()
        accepted = 0
        while offset + accepted < len(record["target_tokens"]):
            candidate = path + (record["target_ranks"][offset + accepted],)
            if candidate not in info["available"]:
                break
            path = candidate
            accepted += 1
        final = offset + accepted + 1 == len(record["target_tokens"])
        # A selected leaf was proposed but not forwarded. Process it with the
        # correction/bonus; selected internal nodes already have draft cache.
        catchup = 0 if final else (2 if path and path not in info["internal"] else 1)
        sequential = catchup == 2 and (prefix + accepted - 1) % 128 == 127
        draft_committed = accepted - int(bool(path) and path not in info["internal"])
        rows.append({"offset": offset, "prefix_length": prefix, "accepted": accepted,
            "appended": accepted + 1, "nodes": len(active), "frontiers": info["frontier_widths"],
            "catchup": catchup, "sequential_catchup": sequential, "draft_committed": draft_committed,
            "branching_parents": info["branching_parents"], "active": active,"chain_budget":requested_chain})
        if info["depth"]:
            recent = .75 * recent + .25 * accepted/info["depth"]
            if adaptive:
                chain_budget = max(adaptive.get("chain_low",2),min(adaptive["chain_depth"],
                    chain_budget + (2 if accepted==info["depth"] else -1)))
        offset += accepted + 1
    return rows


def evaluate(records, paths, costs, adaptive=None, controller_us=10):
    tokens = steps = 0
    target_ms = draft_ms = gather_ms = selection_ms = 0.0
    widths, frontiers, catches = Counter(), Counter(), Counter()
    turns = []
    for record in records:
        t = d = g = c = 0.0
        rows = simulate(record, paths, adaptive)
        for row in rows:
            width = row["nodes"] + 1
            widths[width] += 1
            t += interpolate(width, costs["target_ms"])
            for frontier in row["frontiers"]:
                frontiers[frontier] += 1
                d += interpolate(frontier, costs["draft_ms"])
            catchup = row["catchup"]
            if catchup:
                count, n = (2, 1) if row["sequential_catchup"] else (1, catchup)
                catches[n] += count
                d += count * interpolate(n, costs["draft_ms"])
            if row["branching_parents"]:
                # Incremental tree overhead: read + write selected BF16 KV
                # positions in the uncompressed residual, no extra full KV read.
                kv_bytes = 2 * (row["accepted"] * costs["target_kv_bytes_per_token"]
                              + row["draft_committed"] * costs["draft_kv_bytes_per_token"])
                g += kv_bytes / 32e6
                # Additional top-k scan traffic and a tunable controller budget.
                c += row["branching_parents"] * costs["draft_vocab_size"] * 2 / 32e6
                c += row["nodes"] * controller_us / 1000
        count = len(record["target_tokens"])
        tokens += count
        steps += len(rows)
        target_ms += t; draft_ms += d; gather_ms += g; selection_ms += c
        turns.append({"question_id": record["question_id"], "turn_index": record["turn_index"],
                      "tokens": count, "steps": len(rows), "total_ms": t + d + g + c})
    total = target_ms + draft_ms + gather_ms + selection_ms
    return {"tokens": tokens, "steps": steps, "tokens_per_step": tokens / steps,
        "tokens_per_second": 1000 * tokens / total, "speedup": tokens * float(costs["target_ms"]["1"]) / total,
        "target_ms": target_ms, "draft_ms": draft_ms, "gather_ms": gather_ms,
        "selection_ms": selection_ms, "total_ms": total, "target_widths": dict(widths),
        "frontier_widths": dict(frontiers), "catchup_widths": dict(catches), "turns": turns,
        "controller_us_per_candidate": controller_us}


def weighted_tree(nodes, depth, rank_penalty, depth_penalty=1.0, width=8):
    queue = [(depth_penalty + rank_penalty * math.log(r), (r,)) for r in range(1, width + 1)]
    heapq.heapify(queue)
    paths = []
    while queue and len(paths) < nodes:
        weight, path = heapq.heappop(queue)
        paths.append(path)
        if len(path) < depth:
            for r in range(1, width + 1):
                heapq.heappush(queue, (weight + depth_penalty + rank_penalty * math.log(r), path + (r,)))
    return normalize(paths)


def rank_statistics(records, depth=32):
    counts = Counter()
    rank_counts = Counter(r for rec in records for r in rec["target_ranks"])
    denominator = sum(rank_counts.values())
    for rec in records:
        ranks = rec["target_ranks"]
        for start in range(len(ranks)):
            for end in range(start + 1, min(len(ranks), start + depth) + 1):
                path = tuple(ranks[start:end])
                if any(r > 8 for r in path):
                    break
                counts[path] += 1
    return counts, rank_counts, denominator


def empirical_tree(statistics, nodes, depth, backoff=0.25):
    """Learn rank-prefix frequency on training questions only, then freeze it."""
    counts, rank_counts, denominator = statistics
    def score(path):
        independent = denominator * math.prod(rank_counts[r] / denominator for r in path)
        return (1-backoff) * counts[path] + backoff * independent
    queue = [(-score((r,)), (r,)) for r in range(1, 9)]
    heapq.heapify(queue)
    paths = []
    while queue and len(paths) < nodes:
        _, path = heapq.heappop(queue)
        paths.append(path)
        if len(path) < depth:
            for r in range(1, 9):
                candidate = path + (r,)
                heapq.heappush(queue, (-score(candidate), candidate))
    return normalize(paths)


def candidates(train):
    seen = set()
    statistics = rank_statistics(train)
    def add(name, family, paths):
        paths = normalize(paths)
        if paths in seen:
            return None
        seen.add(paths)
        return {"name": name, "family": family, "paths": paths}
    for depth in (4, 6, 8, 12, 14, 16, 20, 24, 32):
        row = add(f"chain_d{depth}", "chain", [(1,)*i for i in range(1,depth+1)])
        if row: yield row
    for width,depth in ((2,2),(2,3),(2,4),(2,5),(3,2),(3,3),(4,2)):
        paths=[]
        frontier=[()]
        for _ in range(depth):
            frontier=[parent+(r,) for parent in frontier for r in range(1,width+1)]
            paths.extend(frontier)
        row=add(f"balanced_w{width}_d{depth}","balanced",paths)
        if row: yield row
    for depth in (4, 6, 8, 12, 16, 24, 32):
        for width in (2, 3, 4, 6, 8):
            paths = [(r,) + (1,)*(d-1) for d in range(1,depth+1) for r in range(1,width+1)]
            if len(paths) <= 64:
                row = add(f"root{width}_d{depth}", "root_fan", paths)
                if row: yield row
        for side in (1, 2, 3, 4):
            for branch_depth in (2, 4, 8, depth):
                paths = [(1,)*d for d in range(1,depth+1)]
                paths += [(1,)*i + (2,) + (1,)*j for i in range(min(branch_depth,depth))
                          for j in range(min(side,depth-i))]
                if len(paths) <= 64:
                    row = add(f"comb_d{depth}_side{side}_b{branch_depth}", "comb", paths)
                    if row: yield row
    for nodes in (8, 12, 16, 24, 32, 48, 64):
        for depth in (3, 4, 6, 8, 12, 16, 24, 32):
            if depth > nodes: continue
            for penalty in (0.5, 1, 2, 4, 8, 16):
                row = add(f"weighted_n{nodes}_d{depth}_r{penalty}", "weighted", weighted_tree(nodes,depth,penalty))
                if row: yield row
            for backoff in (0.0, 0.25, 1.0):
                row = add(f"learned_n{nodes}_d{depth}_b{backoff}", "learned", empirical_tree(statistics,nodes,depth,backoff))
                if row: yield row


def search(args):
    source = json.loads(args.agreement.read_text())
    if source.get("status") != "complete" or source.get("prior_argmax_mismatches") != 0:
        raise ValueError("Rank collection is incomplete or disagrees with validated chain argmax")
    costs = json.loads(args.costs.read_text())
    records = source["records"]
    train = [r for r in records if int(r["question_id"]) <= 83]
    heldout = [r for r in records if int(r["question_id"]) >= 84]
    rows = []
    for index, candidate in enumerate(candidates(train)):
        candidate["training"] = evaluate(train, candidate["paths"], costs)
        rows.append(candidate)
        if index % 100 == 0: print(f"screened {index}",flush=True)
    rows.sort(key=lambda r:r["training"]["tokens_per_second"],reverse=True)
    # Local topology refinement: exchange leaves for likely missing children,
    # keeping prefix closure. Select every mutation on training questions only.
    stats = rank_statistics(train)
    counts, rank_counts, total = stats
    existing = {r["paths"] for r in rows}
    seeds = rows[:4]
    for round_index in range(2):
        improved = []
        for seed in seeds:
            paths = seed["paths"]
            internal = {p[:-1] for p in paths}
            leaves = [p for p in paths if p not in internal]
            missing = [parent+(rank,) for parent in ((),)+paths if len(parent)<32
                       for rank in (1,2,3,4) if parent+(rank,) not in paths]
            missing.sort(key=lambda p:counts[p]+0.25*total*math.prod(rank_counts[r]/total for r in p),reverse=True)
            trials = []
            if len(paths)<64: trials += [paths+(p,) for p in missing[:8]]
            trials += [tuple(p for p in paths if p!=leaf) for leaf in leaves[-4:]]
            for leaf in leaves[-4:]:
                trials += [tuple(p for p in paths if p!=leaf)+(new,) for new in missing[:4] if new[:-1]!=leaf]
            for trial in trials:
                trial=normalize(trial)
                if trial in existing: continue
                existing.add(trial)
                candidate={"name":f"refined_{round_index}_{len(rows)}","family":"refined","paths":trial,
                           "training":evaluate(train,trial,costs)}
                rows.append(candidate);improved.append(candidate)
        seeds=sorted(seeds+improved,key=lambda r:r["training"]["tokens_per_second"],reverse=True)[:4]
    rows.sort(key=lambda r:r["training"]["tokens_per_second"],reverse=True)
    # Refine the best topologies using a small pre-step confidence switch.
    for original in rows[:8]:
        for threshold in (0.6,0.8,0.9,0.95):
            for depth in (8,14,24):
                candidate = {k:v for k,v in original.items() if k != "training"}
                candidate["adaptive"] = {"threshold":threshold,"chain_depth":depth}
                candidate["name"] += f"_conf{threshold}_chain{depth}"
                candidate["family"] = "adaptive_"+candidate["family"]
                candidate["training"] = evaluate(train,candidate["paths"],costs,candidate["adaptive"])
                rows.append(candidate)
    for original in rows[:8]:
        for threshold in (.4,.6,.8,.9):
            for kind,depth in (("heuristic",24),("heuristic",32),("recent",12),("recent",24)):
                candidate = {k:v for k,v in original.items() if k != "training"}
                candidate["adaptive"] = {"threshold":threshold,"chain_depth":depth,"chain_policy":kind,
                                         "chain_low":4 if depth==32 else 2}
                candidate["name"] += f"_conf{threshold}_{kind}{depth}"
                candidate["family"] = "adaptive_"+candidate["family"]
                candidate["training"] = evaluate(train,candidate["paths"],costs,candidate["adaptive"])
                rows.append(candidate)
    rows.sort(key=lambda r:r["training"]["tokens_per_second"],reverse=True)
    families = {}
    for row in rows:
        families.setdefault(row["family"],row)
    finalists = list({r["name"]:r for r in rows[:12]+list(families.values())}.values())
    for row in finalists:
        row["heldout"] = evaluate(heldout,row["paths"],costs,row.get("adaptive"))
        row["all"] = evaluate(records,row["paths"],costs,row.get("adaptive"))
        row["overhead_sensitivity"] = {str(us):evaluate(records,row["paths"],costs,row.get("adaptive"),us)["tokens_per_second"]
                                       for us in (0,10,50,100)}
    result = {"source":str(args.agreement),"costs":costs,"candidate_count":len(rows),
        "training_question_ids":[81,82,83],"heldout_question_ids":[84,85],
        "training_selected":rows[0],"finalists":finalists,
        "ranking":[{k:v for k,v in r.items() if k not in ("all","heldout","overhead_sensitivity")} for r in rows],
        "scope":"Fixed rank topologies; N<=64, depth<=32, ranks<=8. Nodes are pruned at physical residual boundaries. "
                "Target acceptance conditional on saved sequential quantized outputs; width-based compiler costs."}
    write_json(args.output,result)
    for r in finalists[:12]:
        print(r["name"],len(r["paths"]),round(r["training"]["tokens_per_second"],3),
              round(r["heldout"]["tokens_per_second"],3),round(r["all"]["tokens_per_second"],3),flush=True)


def validate(args):
    import torch
    from tools.run_quantized_sd_two_phase import build_one, initialize_one
    source = json.loads(args.agreement.read_text())
    selections = json.loads(args.selection.read_text())
    selected = next(r for r in selections["finalists"] if r["name"] == args.policy)
    paths = normalize(selected["paths"])
    torch.set_num_threads(args.threads)
    started = time.monotonic()
    common,draft,_,device = build_one(generator_args(args),args.draft_model)
    residuals = [(name,value) for name,value in draft.decode.named_buffers() if name.endswith("_residual") and "cache" in name]
    if not residuals: raise RuntimeError("No residual cache buffers found")
    checks = forwards = 0
    records = source["records"][:args.turn_limit or None]
    with torch.inference_mode():
        for record in records:
            logits = initialize_one(draft,torch.tensor([record["prompt_ids"]],device=device),common.SEQ_BLOCK)
            for row in simulate(record,paths,selected.get("adaptive")):
                active = row["active"]
                if selected.get("adaptive"):
                    _,prob=ranked_tokens(logits,8)
                    adaptive=selected["adaptive"]
                    real_paths=tuple((1,)*d for d in range(1,row["chain_budget"]+1)) if prob[0]>=adaptive["threshold"] else paths
                    real_active=active_tree(real_paths,row["prefix_length"],len(record["target_tokens"])-row["offset"])
                    if real_active!=active: raise AssertionError("Adaptive tree decision differs in actual rollout")
                children = {}
                for path in active: children.setdefault(path[:-1],[]).append(path)
                proposals = {}
                snapshot = [value.clone() for _,value in residuals]
                # DFS explores every off-target branch. Restore only the KV
                # slot this node overwrote when backing out of that branch.
                def visit(parent,parent_logits):
                    nonlocal forwards
                    if parent not in children: return
                    token_ids,_ = ranked_tokens(parent_logits,8)
                    for path in children[parent]:
                        token = token_ids[path[-1]-1]
                        proposals[path] = proposals.get(parent,[]) + [token]
                        if path in children:
                            position = row["prefix_length"] + len(path)-1
                            if position%128==127: raise AssertionError("Unverified branch would fold")
                            slot = position%128
                            saved = [value[:,:,slot:slot+1].clone() for _,value in residuals]
                            next_logits = draft.step(token,position).clone()
                            forwards += 1
                            visit(path,next_logits)
                            for (_,value),old in zip(residuals,saved): value[:,:,slot:slot+1].copy_(old)
                visit((),logits.clone())
                accepted = max((len(p) for p,tokens in proposals.items()
                    if tokens == record["target_tokens"][row["offset"]:row["offset"]+len(p)]),default=0)
                if accepted != row["accepted"]:
                    raise AssertionError(f"Tree replay mismatch q{record['question_id']} turn{record['turn_index']} "
                                         f"offset{row['offset']}: {accepted} != {row['accepted']}")
                for (_,value),old in zip(residuals,snapshot): value.copy_(old)
                for i in range(row["appended"]):
                    if row["offset"]+i+1<len(record["target_tokens"]):
                        logits=draft.step(record["target_tokens"][row["offset"]+i],row["prefix_length"]+i)
                checks += 1
            print(f"validated {args.policy} {record['question_id']}/{record['turn_index']}",flush=True)
    write_json(args.output,{"status":"passed","policy":args.policy,"turns":len(records),
        "checked_steps":checks,"off_path_and_on_path_forwards":forwards,
        "elapsed_seconds":time.monotonic()-started,"source":str(args.agreement),
        "scope":"Every static tree branch executed sequentially with residual rollback; no compiled target tree execution"})


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase",choices=("collect","search","validate"))
    p.add_argument("--agreement",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--costs",type=Path)
    p.add_argument("--selection",type=Path)
    p.add_argument("--policy")
    p.add_argument("--draft-model")
    p.add_argument("--qconfig",default="mxnf4_int6")
    p.add_argument("--rank-width",type=int,default=8)
    p.add_argument("--threads",type=int,default=2)
    p.add_argument("--turn-limit",type=int,default=0)
    p.add_argument("--device",default="cuda")
    p.add_argument("--build-device",default=None)
    p.add_argument("--kivi",action=argparse.BooleanOptionalAction,default=True)
    p.add_argument("--voyager-root",type=Path,default=ROOT/"scratch/standard_sd_search_20260907/voyager-compiler")
    args=p.parse_args()
    {"collect":collect,"search":search,"validate":validate}[args.phase](args)


if __name__=="__main__":main()
