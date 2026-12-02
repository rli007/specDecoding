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

Other targets (tools/sd_targets.py): `fetch-embed --target qwen3_8b` writes that
target's embedding beside the Llama one; `replay` reads the target and drafter
from the trace itself, so it needs no flag.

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
from tools.sd_targets import DEFAULT, TARGETS, by_repo, get
EAGLE_MODEL_DIR = ROOT / "scratch/eagle3_search_20260907/EAGLE/eagle/model"
EMBED_DIR = ROOT / "scratch/eagle3_tree_replay"
EMBED = EMBED_DIR / "llama31_8b_instruct_embed_tokens.safetensors"
MAPS = ROOT / "voyager_out/eagle3_search_20260907/quantization_maps.json"
LLAMA = TARGETS[DEFAULT]
EMBED_KEY = "model.embed_tokens.weight"


def embed_file(spec):
    """Each target's token embedding lives in its own file; Llama keeps its original name."""
    return EMBED if spec.key == DEFAULT else EMBED_DIR / f"{spec.key}_embed_tokens.safetensors"


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value) + "\n")
    temporary.replace(path)


def raw_to_safetensors(raw, output, spec=LLAMA):
    import numpy as np
    import torch
    from safetensors.torch import save_file
    data = np.fromfile(raw, dtype=np.int16)
    assert data.size == spec.vocab * spec.hidden, data.size
    tensor = torch.from_numpy(data).view(torch.bfloat16).reshape(spec.vocab, spec.hidden)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    save_file({EMBED_KEY: tensor}, str(output), metadata={"source": f"{spec.target}:{EMBED_KEY}"})


def fetch_embed(output, spec=LLAMA):
    """Download one tensor's byte range instead of the whole multi-GB shard."""
    import requests
    from huggingface_hub import get_token, get_safetensors_metadata, hf_hub_url
    # The same commit the EAGLE run loaded: pinned entries pin the target, Llama reads the default branch.
    revision = spec.target_revision if spec.eagle_revision else None
    shard = get_safetensors_metadata(spec.target, revision=revision).weight_map[EMBED_KEY]
    url = hf_hub_url(spec.target, shard, revision=revision)
    auth = {"Authorization": f"Bearer {get_token()}"} if get_token() else {}   # public targets need no login

    def get_range(start, end, stream=False):
        response = requests.get(url, headers={**auth, "Range": f"bytes={start}-{end}"}, stream=stream, timeout=60)
        response.raise_for_status()
        assert response.status_code == 206, response.status_code
        return response

    length = struct.unpack("<Q", get_range(0, 7).content)[0]
    info = json.loads(get_range(8, 7 + length).content)[EMBED_KEY]
    assert info["dtype"] == "BF16" and info["shape"] == [spec.vocab, spec.hidden], info
    low, high = info["data_offsets"]
    raw = Path(output).with_suffix(".raw.tmp")
    raw.parent.mkdir(parents=True, exist_ok=True)
    received = 0
    with open(raw, "wb") as handle:
        for chunk in get_range(8 + length + low, 7 + length + high, stream=True).iter_content(1 << 22):
            handle.write(chunk)
            received += len(chunk)
    assert received == high - low, (received, high - low)
    raw_to_safetensors(raw, output, spec)
    raw.unlink()
    print("wrote", output, received, "bytes", flush=True)


def restore_rope(eagle_config, raw):
    """Undo transformers 5's RoPE back-fill so the drafter matches the Modal run (4.53.1).

    transformers 5 folds rope_theta into a default rope_scaling dict and drops the
    attribute. The Modal run saw rope_scaling None and, where the checkpoint's
    config.json gives one, rope_theta (Qwen3: 1e6); the Llama drafter's config has
    neither, which the pinned drafter reads as plain RoPE with base 10000.
    """
    rope = eagle_config.rope_scaling
    if isinstance(rope, dict) and rope.get("rope_type") == "default" and raw.get("rope_scaling") is None:
        eagle_config.rope_scaling = None
        if "rope_theta" in raw:
            eagle_config.rope_theta = raw["rope_theta"]


def build_drafter(config, quantize, embed_path, spec=LLAMA):
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors import safe_open
    sys.path.insert(0, str(EAGLE_MODEL_DIR))
    import cnets
    from configs import EConfig
    draft_file = lambda name: hf_hub_download(spec.eagle, name, revision=spec.eagle_revision)
    config_file = Path(draft_file("config.json"))
    eagle_config = EConfig.from_pretrained(str(config_file.parent))
    restore_rope(eagle_config, json.loads(config_file.read_text()))
    model = cnets.Model(eagle_config, total_tokens=config["nodes"], depth=config["depth"],
                        top_k=config["width"], load_emb=False)
    with safe_open(str(embed_path), "pt", device="cpu") as handle:
        embedding = handle.get_tensor(EMBED_KEY)
        assert list(embedding.shape) == [spec.vocab, spec.hidden], (embed_path, embedding.shape)
        model.embed_tokens.weight.data = embedding.float()
    state = torch.load(draft_file("pytorch_model.bin"), map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(state, strict=False)
    assert set(missing) <= {"embed_tokens.weight"} and not unexpected, (missing, unexpected)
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
    # The trace names its target and drafter; replay with exactly that pair.
    spec = by_repo(trace.get("target", LLAMA.target))
    if trace.get("draft", spec.eagle) != spec.eagle or trace.get("draft_revision") != spec.eagle_revision:
        raise ValueError(f"Trace drafter {trace.get('draft')}@{trace.get('draft_revision')} is not the registered one")
    model, counts = build_drafter(config, quantize, args.embed or embed_file(spec), spec)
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
    write_json(args.output / "summary.json", {"trace": str(args.trace), "target": spec.target, "config": config,
               "recorded_config": trace["config"], "overrides": overrides,
               "precision": trace["precision"], "free_run": args.free_run, "quantize_counts": counts,
               "questions": summary, "totals": totals})
    print("TOTAL", json.dumps(totals), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    fetch = commands.add_parser("fetch-embed")
    fetch.add_argument("--target", choices=sorted(TARGETS), default=DEFAULT, help="entry in tools/sd_targets.py")
    fetch.add_argument("--output", type=Path, help="default: scratch/eagle3_tree_replay/<target>_embed_tokens.safetensors")
    fetch.add_argument("--from-raw", type=Path, help="convert an already-downloaded raw BF16 tensor")
    run = commands.add_parser("replay")
    run.add_argument("--trace", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--features-dir", type=Path)
    run.add_argument("--question-ids")
    run.add_argument("--embed", type=Path, help="default: the fetch-embed file of the trace's target")
    run.add_argument("--free-run", action="store_true")
    run.add_argument("--nodes", type=int, help="override tree size N (verification positions incl. root)")
    run.add_argument("--depth", type=int, help="override recurrent draft expansion rounds")
    run.add_argument("--width", type=int, help="override frontier top-K")
    args = parser.parse_args()
    if args.command == "fetch-embed":
        spec = get(args.target)
        output = args.output or embed_file(spec)
        raw_to_safetensors(args.from_raw, output, spec) if args.from_raw else fetch_embed(output, spec)
    else:
        replay(args)


if __name__ == "__main__":
    main()
