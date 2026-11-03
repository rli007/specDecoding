"""Reconstruct full EAGLE-3 draft trees offline from saved oracle-replay runs.

`tools/eagle3_search.py --oracle` saved each question's sequential target
tokens and three-layer target features, but traces keep only accepted lengths.
This tool reruns the pinned official EAGLE-3 drafter on CPU over those saved
features and dumps every round's candidate pool: tokens, cumulative log-probs,
parents, the beam each frontier call expanded, the selected tree, and the
accepted path. No GPU or target model is needed.

Setup (once):
  python tools/eagle3_tree_replay.py fetch-embed
    Range-fetches only model.embed_tokens.weight (1.05 GB) from the gated
    meta-llama/Llama-3.1-8B-Instruct shard; needs `huggingface-cli login`.
    The drafter checkpoint has no embedding: the official runtime borrows the
    target's. Base Llama-3.1-8B is not a substitute. Its chat special tokens
    have all-zero embeddings, and the replay collapses (83 vs 53 rounds on
    question 111).
  The drafter (yuhuili/EAGLE3-LLaMA3.1-Instruct-8B, 850 MB) downloads on first
  use. Drafter code comes from scratch/eagle3_search_20260907/EAGLE (cb7e084).

Usage:
  python tools/eagle3_tree_replay.py replay \
    --trace run_logs/eagle3_search_20260907/eagle3_search_20260907/quant_final/N24_D5_K6.json \
    --output run_logs/eagle3_tree_replay/quant_final_N24_D5_K6

Tree overrides: --nodes/--depth/--width replace the trace's tree so a saved
feature stream can be replayed at a tree size that was never run on the GPU
(--free-run is then required: the recorded round boundaries belong to the
recorded tree). Added 2026-11-03 for the Figure 2 N-sweep.

Fidelity: rounds follow the recorded boundaries (--free-run lets the replay
choose its own), so every tree is built at the recorded prefix. Quantized
replays use tools/eagle3_quantization.py, identical to the run (9 linears,
424,673,280 weight elements). CPU BF16 numerics still differ from the A100:
amplified by INT6 codes and BF16 log-prob ties, some rounds' accepted length
moves by 1-2 tokens. Measured 2026-10-14 on the 12 quant_final questions:
24/5/6 369/424 rounds exact (1,819 vs 1,820 accepted tokens), 28/5/6 368/416
(1,839), 60/5/10 329/378 (1,810). Misses fall on both sides. Node-level
log-probs are approximate; aggregate branch statistics are the intended use.
"""
from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path
import struct
import sys
import textwrap
import types

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
EAGLE_MODEL_DIR = ROOT / "scratch/eagle3_search_20260907/EAGLE/eagle/model"
EMBED = ROOT / "scratch/eagle3_tree_replay/llama31_8b_instruct_embed_tokens.safetensors"
MAPS = ROOT / "voyager_out/eagle3_search_20260907/quantization_maps.json"
TARGET = "meta-llama/Llama-3.1-8B-Instruct"
DRAFT = "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B"
EMBED_KEY = "model.embed_tokens.weight"
VOCAB, HIDDEN = 128256, 4096


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value) + "\n")
    temporary.replace(path)


def raw_to_safetensors(raw, output):
    import numpy as np
    import torch
    from safetensors.torch import save_file
    data = np.fromfile(raw, dtype=np.int16)
    assert data.size == VOCAB * HIDDEN, data.size
    tensor = torch.from_numpy(data).view(torch.bfloat16).reshape(VOCAB, HIDDEN)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    save_file({EMBED_KEY: tensor}, str(output), metadata={"source": f"{TARGET}:{EMBED_KEY}"})


def fetch_embed(output):
    """Download one tensor's byte range instead of the 4.98 GB shard."""
    import requests
    from huggingface_hub import get_token, get_safetensors_metadata, hf_hub_url
    shard = get_safetensors_metadata(TARGET).weight_map[EMBED_KEY]
    url = hf_hub_url(TARGET, shard)
    auth = {"Authorization": f"Bearer {get_token()}"}

    def get_range(start, end, stream=False):
        response = requests.get(url, headers={**auth, "Range": f"bytes={start}-{end}"}, stream=stream, timeout=60)
        response.raise_for_status()
        assert response.status_code == 206, response.status_code
        return response

    length = struct.unpack("<Q", get_range(0, 7).content)[0]
    info = json.loads(get_range(8, 7 + length).content)[EMBED_KEY]
    assert info["dtype"] == "BF16" and info["shape"] == [VOCAB, HIDDEN], info
    low, high = info["data_offsets"]
    raw = Path(output).with_suffix(".raw.tmp")
    raw.parent.mkdir(parents=True, exist_ok=True)
    received = 0
    with open(raw, "wb") as handle:
        for chunk in get_range(8 + length + low, 7 + length + high, stream=True).iter_content(1 << 22):
            handle.write(chunk)
            received += len(chunk)
    assert received == high - low, (received, high - low)
    raw_to_safetensors(raw, output)
    raw.unlink()
    print("wrote", output, received, "bytes", flush=True)


def build_drafter(config, quantize, embed_path):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    sys.path.insert(0, str(EAGLE_MODEL_DIR))
    import cnets
    from configs import EConfig
    eagle_config = EConfig.from_pretrained(str(Path(hf_hub_download(DRAFT, "config.json")).parent))
    # transformers 5 back-fills a default rope dict; the Modal run (4.53.1)
    # left rope_scaling None with no rope_theta: plain RoPE, base 10000.
    if eagle_config.rope_scaling == {"rope_theta": 10000.0, "rope_type": "default"}:
        eagle_config.rope_scaling = None
    model = cnets.Model(eagle_config, total_tokens=config["nodes"], depth=config["depth"],
                        top_k=config["width"], load_emb=False)
    with safe_open(str(embed_path), "pt", device="cpu") as handle:
        model.embed_tokens.weight.data = handle.get_tensor(EMBED_KEY).float()
    state = torch.load(hf_hub_download(DRAFT, "pytorch_model.bin"), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert missing == ["embed_tokens.weight"] and not unexpected, (missing, unexpected)
    model.to(torch.bfloat16)
    model.init_tree()
    model.diff_device = False
    counts = None
    if quantize:
        from tools.eagle3_quantization import Quantizer, install
        counts = install(model, Quantizer(MAPS, "cpu"), "int6")
    # Keep the candidate pool that the official topK_genrate discards.
    original = cnets.Model.topK_genrate
    source = textwrap.dedent(inspect.getsource(original))
    needle = "    del parents_list, scores_list, ss_token, ss_token_list, draft_parents\n"
    if source.count(needle) != 1:
        raise RuntimeError("Pinned EAGLE tree selection changed; inspect before patching")
    source = source.replace(needle, "    self._pool = (scores_list.float(), ss_token_list, torch.cat(parents_list),"
                            " top_scores_index)\n" + needle)
    namespace = dict(inspect.unwrap(original).__globals__)
    exec(compile(source, "<eagle3-tree-replay>", "exec"), namespace)
    model.topK_genrate = types.MethodType(namespace["topK_genrate"], model)
    return model, counts


def longest_match(paths, draft_ids, tokens, offset):
    best_path, best_count = None, 0
    for path in paths:
        count = 0
        for node in path:
            if node < 0 or offset + count >= len(tokens) or draft_ids[node] != tokens[offset + count]:
                break
            count += 1
        if count > best_count:
            best_path, best_count = path, count
    return best_path, best_count


def replay_question(model, config, prompt_ids, tokens, all_features, recorded_steps, free_run):
    """One record per round; pool indices index the K + D*K*K candidate pool."""
    import torch
    width = config["width"]
    model.reset_kv()
    prefix = len(prompt_ids)
    all_ids = torch.tensor([prompt_ids + tokens])
    features = all_features[:, :prefix]
    offset, rounds = 0, []
    while offset < len(tokens):
        recorded = recorded_steps[len(rounds)] if len(rounds) < len(recorded_steps) else None
        if not free_run and recorded is None:
            raise ValueError("Recorded trace ended before its tokens did")
        draft, retrieve, _, positions = model.topK_genrate(features, all_ids[:, :prefix + offset + 1], None, None)
        scores, pool_tokens, parent_groups, selected = model._pool
        draft_ids = draft[0].tolist()
        best_path, best_count = longest_match(retrieve.tolist(), draft_ids, tokens, offset)
        selected = selected.tolist()
        parent_groups = parent_groups.tolist()
        rounds.append({
            "round": len(rounds) + 1, "prefix": prefix + offset, "root": tokens[offset],
            "appended": best_count, "tree_max_depth": int(positions.max()),
            "recorded_appended": recorded and recorded["appended"],
            "recorded_tree_max_depth": recorded and recorded["tree_max_depth"],
            "pool_tokens": pool_tokens.tolist(),
            "pool_logp": [round(x, 5) for x in scores.tolist()],
            "pool_parent": [parent_groups[j // width] - 1 for j in range(len(scores))],
            "frontiers": [[p - 1 for p in parent_groups[1 + i * width:1 + (i + 1) * width]]
                          for i in range(config["depth"])],
            "selected": selected,
            "accepted": [selected[node - 1] for node in best_path[1:best_count]],
            "reference_next": tokens[offset:offset + config["depth"] + 2],
        })
        step = best_count if free_run else recorded["appended"]
        features = all_features[:, prefix + offset:prefix + offset + step]
        offset += step
    return rounds


def replay(args):
    import torch
    torch.set_grad_enabled(False)
    trace = json.loads(args.trace.read_text())
    config = dict(trace["config"])
    overrides = {k: getattr(args, k) for k in ("nodes", "depth", "width") if getattr(args, k) is not None}
    if overrides:
        if not args.free_run:
            raise ValueError("--nodes/--depth/--width change the tree; recorded round boundaries "
                             "no longer apply, so pass --free-run")
        config.update(overrides)
        config["name"] = f"N{config['nodes']}_D{config['depth']}_K{config['width']}"
    unsupported = {"adaptive", "spine", "lookup"} & set(config)
    if unsupported or not trace.get("oracle_replay"):
        raise ValueError(f"Only fixed-tree oracle-replay traces are supported: {sorted(unsupported)}")
    features_dir = args.features_dir or args.trace.parent
    baselines = json.loads((features_dir / "baselines.json").read_text())
    quantize = trace["precision"] not in ("bf16", "target_mixed")
    model, counts = build_drafter(config, quantize, args.embed)
    print("QUANTIZE DRAFT", counts, flush=True)
    wanted = set(map(int, args.question_ids.split(","))) if args.question_ids else None
    summary = []
    for record in trace["records"]:
        qid = record["question_id"]
        if wanted and qid not in wanted:
            continue
        reference = baselines[str(qid)]
        assert reference["tokens"] == record["tokens"]
        all_features = torch.load(features_dir / f"features_{qid}.pt", weights_only=True)
        rounds = replay_question(model, config, reference["prompt_ids"], record["tokens"], all_features,
                                 [] if overrides else record["steps"], args.free_run)
        row = {"question_id": qid, "category": record["category"], "rounds": len(rounds),
               "recorded_rounds": len(record["steps"]),
               "appended_match": sum(r["appended"] == r["recorded_appended"] for r in rounds),
               "depth_match": sum(r["tree_max_depth"] == r["recorded_tree_max_depth"] for r in rounds),
               "appended": sum(r["appended"] for r in rounds),
               "recorded_appended": sum(s["appended"] for s in record["steps"])}
        summary.append(row)
        write_json(args.output / f"q{qid}.json", {**row, "config": config, "precision": trace["precision"],
                                                   "free_run": args.free_run, "rounds_detail": rounds})
        print("REPLAY", json.dumps(row), flush=True)
    totals = {key: sum(row[key] for row in summary) for key in
              ("rounds", "recorded_rounds", "appended_match", "depth_match", "appended", "recorded_appended")}
    write_json(args.output / "summary.json", {"trace": str(args.trace), "config": config,
               "recorded_config": trace["config"], "overrides": overrides,
               "precision": trace["precision"], "free_run": args.free_run, "quantize_counts": counts,
               "questions": summary, "totals": totals})
    print("TOTAL", json.dumps(totals), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-embed")
    fetch.add_argument("--output", type=Path, default=EMBED)
    fetch.add_argument("--from-raw", type=Path, help="convert an already-downloaded raw BF16 tensor")
    run = commands.add_parser("replay")
    run.add_argument("--trace", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--features-dir", type=Path)
    run.add_argument("--question-ids")
    run.add_argument("--embed", type=Path, default=EMBED)
    run.add_argument("--free-run", action="store_true")
    run.add_argument("--nodes", type=int, help="override tree size N (verification positions incl. root)")
    run.add_argument("--depth", type=int, help="override recurrent draft expansion rounds")
    run.add_argument("--width", type=int, help="override frontier top-K")
    args = parser.parse_args()
    if args.command == "fetch-embed":
        raw_to_safetensors(args.from_raw, args.output) if args.from_raw else fetch_embed(args.output)
    else:
        replay(args)


if __name__ == "__main__":
    main()
