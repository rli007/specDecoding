#!/usr/bin/env python
"""SGLang harness for EAGLE-3 *tree* drafting, on one Modal GPU.

Why a second engine: vLLM 0.33 only drafts chains. (vLLM 0.11-0.20 had a
`speculative_token_tree` option, but only the drafting used the tree; the verify step
still treated the drafts as one chain, and 0.21 removed it.) SGLang drafts AND verifies
EAGLE-style trees. Its DFlash is chain-only, so this harness covers EAGLE-3 trees only.

Same shape as scripts/vllm_harness.py: one run = one config, same prompts (MT-Bench
first turns, chat template, greedy), same headline numbers, same JSON layout.

A tree is three numbers:
  steps  draft levels = longest path. Max tokens per step = steps + 1.
  topk   branches kept per node at each level. topk 1 = a chain.
  nodes  tokens the target verifies per step, root included. Chain: steps + 1.
The official EAGLE code counts differently: `depth=5, top_k=10, total_token=60`
(what the August run used) == steps 6, topk 10, nodes 60 here.

Examples (repo root; prefix MODAL_PROFILE=ryan10035869; add --detach for long runs):

  # one tree on the BF16 target
  modal run scripts/sglang_tree_harness.py::main --steps 6 --topk 10 --nodes 60

  # chain vs trees x {BF16, FP8, INT8, NVFP4}; start with --only bf16 to test the image
  modal run scripts/sglang_tree_harness.py::sweep --only bf16

Results: run_logs/sglang/<tag>.json locally, plus a copy on the specdecoding-results
volume under sglang/.
"""

import json
import os
import time
from pathlib import Path

import modal

SGLANG_VERSION = "0.5.23"
GPU = os.environ.get("SGLANG_GPU", "RTX-PRO-6000")  # same card as the vLLM sweep
DRAFTER = "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B"
ATTENTION = "flashinfer"  # explicit: SGLang's trtllm_mha backend refuses topk > 1

app = modal.App("sglang-tree-harness")
image = (
    # Official SGLang image for CUDA 13 (Blackwell). Not "-runtime": FlashInfer may JIT kernels.
    modal.Image.from_registry(f"lmsysorg/sglang:v{SGLANG_VERSION}-cu130")
    .entrypoint([])
    .run_commands('command -v python || ln -s "$(command -v python3)" /usr/local/bin/python')
    .env({"HF_HOME": "/cache/huggingface"})  # same weights cache as the vLLM harness
)
hf_cache = modal.Volume.from_name("specdecoding-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("specdecoding-results", create_if_missing=True)


@app.function(
    image=image,
    gpu=GPU,
    timeout=60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/results": results},
)
def run(config: dict, questions: list[str]) -> dict:
    import sglang
    from transformers import AutoTokenizer

    # 1. Engine = target model (+ EAGLE-3 tree). Quantized checkpoints need no flag.
    spec = {}
    if config["steps"]:
        spec = dict(
            speculative_algorithm="EAGLE3",
            speculative_draft_model_path=config["draft"],
            speculative_num_steps=config["steps"],
            speculative_eagle_topk=config["topk"],
            speculative_num_draft_tokens=config["nodes"],
            speculative_draft_model_quantization="unquant",  # drafter stays BF16, as in the vLLM sweep
        )
    start = time.perf_counter()
    engine = sglang.Engine(
        model_path=config["model"],
        attention_backend=ATTENTION,
        max_running_requests=1,  # batch size 1, like the rest of this repo
        context_length=4096,
        log_level="warning",
        **spec,
    )
    startup_s = time.perf_counter() - start

    # 2. Prompts in the model's chat format; greedy.
    tok = AutoTokenizer.from_pretrained(config["model"])
    prompts = [encode_chat(tok, q) for q in questions]
    params = {"temperature": config["temperature"], "max_new_tokens": config["max_tokens"]}

    # 3. Warm up once, then time each prompt. Streaming gives the time of the first
    #    token, so prefill and decode can be separated.
    engine.generate(input_ids=prompts[0], sampling_params={"temperature": 0, "max_new_tokens": 8})
    start = time.perf_counter()
    per_request = [timed_request(engine, q, ids, params) for q, ids in zip(questions, prompts)]
    seconds = time.perf_counter() - start
    engine.shutdown()

    # 4. Headline numbers. One verify step = one target forward over the whole tree.
    steps = sum(r["meta_info"].get("spec_verify_ct", 0) for r in per_request)
    accepted = sum(r["meta_info"].get("spec_num_correct_drafts", 0) for r in per_request)
    out_tokens = sum(r["output_tokens"] for r in per_request)
    decoded = sum(r["decoded_tokens"] for r in per_request)
    decode_s = sum(r["decode_s"] for r in per_request)
    result = {
        "config": config,
        "gpu": GPU,
        "sglang_version": SGLANG_VERSION,
        "engine_startup_s": startup_s,
        "output_tokens": out_tokens,
        "seconds": seconds,
        "tokens_per_second": out_tokens / seconds,  # end to end, includes prefill
        "decode_tokens_per_second": decoded / decode_s if decode_s else None,
        "verify_steps": steps,
        # same definition as the vLLM harness: 1 + accepted drafts per verify step
        "mean_acceptance_length": 1 + accepted / steps if steps else 1.0,
        # how many steps accepted 0, 1, 2, ... drafts (summed over prompts)
        "accepted_histogram": sum_lists(r["meta_info"].get("spec_correct_drafts_histogram") or []
                                        for r in per_request),
        "per_request": per_request,  # timing, SGLang's per-request spec metrics, text
    }

    path = Path("/results/sglang") / f"{config['tag']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    results.commit()
    return result


def encode_chat(tok, question: str) -> list[int]:
    """Same prompt as the vLLM harness: user turn only, model's chat template."""
    text = tok.apply_chat_template([{"role": "user", "content": question}],
                                   add_generation_prompt=True, tokenize=False)
    return tok.encode(text, add_special_tokens=False)  # template already has BOS


def timed_request(engine, question: str, ids: list[int], params: dict) -> dict:
    """Run one prompt, streaming. Chunks carry the text and token count so far."""
    start = time.perf_counter()
    first = first_tokens = None
    for chunk in engine.generate(input_ids=ids, sampling_params=params, stream=True):
        if first is None:
            first, first_tokens = time.perf_counter(), chunk["meta_info"]["completion_tokens"]
    last = time.perf_counter()
    meta = chunk["meta_info"]  # the final chunk has the spec-decoding metrics
    n = meta["completion_tokens"]
    return {
        "question": question,
        "text": chunk["text"],
        "output_tokens": n,
        "finish_reason": meta.get("finish_reason"),
        "prefill_s": first - start,
        "decode_s": last - first,
        "decoded_tokens": n - first_tokens,  # tokens produced after the first chunk
        "decode_tokens_per_second": (n - first_tokens) / (last - first) if last > first else None,
        "meta_info": meta,
    }


def sum_lists(lists) -> list[int]:
    total = []
    for xs in lists:
        total += [0] * (len(xs) - len(total))
        for i, x in enumerate(xs):
            total[i] += x
    return total


QUESTIONS = "data/mt_bench/question.jsonl"


def load_questions(path: str, n: int) -> list[str]:
    """First turn of the first n MT-Bench questions."""
    return [json.loads(line)["turns"][0] for line in Path(path).read_text().splitlines()[:n]]


def make_config(model, steps=0, topk=0, nodes=0, draft=DRAFTER, max_tokens=256,
                temperature=0.0, tag="") -> dict:
    if not tag:  # e.g. Llama-3.1-8B-Instruct_s6_k10_n60_<time>
        shape = f"s{steps}_k{topk}_n{nodes}" if steps else "baseline"
        tag = f"{model.split('/')[-1]}_{shape}_{time.strftime('%Y%m%d-%H%M%S')}"
    return dict(tag=tag, model=model, steps=steps, topk=topk, nodes=nodes,
                draft=draft if steps else None, max_tokens=max_tokens, temperature=temperature)


def save_local(result: dict) -> Path:
    out = Path("run_logs/sglang") / f"{result['config']['tag']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    return out


@app.local_entrypoint()
def main(
    model: str = "meta-llama/Llama-3.1-8B-Instruct",
    steps: int = 6,
    topk: int = 10,
    nodes: int = 60,
    draft: str = DRAFTER,
    num_prompts: int = 5,
    max_tokens: int = 256,
    temperature: float = 0.0,
    questions: str = QUESTIONS,
):
    """One config. --steps 0 = plain decoding."""
    qs = load_questions(questions, num_prompts)
    config = make_config(model, steps, topk, nodes, draft, max_tokens, temperature)
    r = run.remote(config, qs)
    out = save_local(r)
    print(f"\n=== {config['tag']} on {GPU} ===")
    print(f"prompts x max tokens      : {len(qs)} x {max_tokens} (generated {r['output_tokens']})")
    print(f"mean acceptance length    : {r['mean_acceptance_length']:.3f} tokens/step")
    print(f"accepted drafts histogram : {r['accepted_histogram']}")
    print(f"decode tokens/s (GPU)     : {r['decode_tokens_per_second']}")
    print(f"end-to-end tokens/s (GPU) : {r['tokens_per_second']:.1f}")
    print(f"saved                     : {out}")


# ---------------------------------------------------------------------------
# Sweep: every tree shape x every target precision, one GPU per run, in parallel.
#   modal run scripts/sglang_tree_harness.py::sweep [--only bf16,fp8_tree60] [--into folder]

# Same target checkpoints as the vLLM sweep.
TARGETS = {
    "bf16": "meta-llama/Llama-3.1-8B-Instruct",
    "fp8": "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8",
    "int8": "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8",
    "nvfp4": "RedHatAI/Llama-3.1-8B-Instruct-NVFP4",
}
# Shape = (steps, topk, nodes).
SHAPES = {
    "baseline": (0, 0, 0),
    "chain": (5, 1, 6),  # = the vLLM sweep's eagle3 k=5; checks the two engines agree
    "tree24": (6, 6, 24),  # the Sphinx-sized pick (EAGLE depth 5, top_k 6, 24 nodes)
    "tree60": (6, 10, 60),  # official EAGLE-3 default, as in the August run
}


@app.function(
    image=image,
    timeout=60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache},
)
def prefetch(repos: list[str]):
    """Download all weights once on a CPU container (a no-op if the vLLM sweep cached them)."""
    from huggingface_hub import snapshot_download

    for repo in repos:
        snapshot_download(repo, ignore_patterns=["original/*", "*.pth"])
    hf_cache.commit()


@app.local_entrypoint()
def sweep(num_prompts: int = 5, max_tokens: int = 256, questions: str = QUESTIONS,
          only: str = "", into: str = ""):
    qs = load_questions(questions, num_prompts)
    folder = into or f"sweep_{time.strftime('%Y%m%d-%H%M%S')}"
    wanted = [w for w in only.split(",") if w]  # "bf16" matches every bf16 run
    configs = []
    for prec, model in TARGETS.items():
        for shape, (steps, topk, nodes) in SHAPES.items():
            name = f"{prec}_{shape}"
            if wanted and not any(name.startswith(w) for w in wanted):
                continue
            configs.append(make_config(model, steps, topk, nodes, max_tokens=max_tokens,
                                       tag=f"{folder}/{name}"))

    prefetch.remote(sorted({c["model"] for c in configs} | {DRAFTER}))
    for c, r in zip(configs, run.starmap([(c, qs) for c in configs], return_exceptions=True)):
        if isinstance(r, Exception):
            print(f"FAILED {c['tag']}: {str(r).splitlines()[0][:120] if str(r) else type(r).__name__}")
        else:
            save_local(r)
    summarize(Path("run_logs/sglang") / folder)


def summarize(folder: Path):
    """Table of every run in a sweep folder. Speedup = decode tokens/s over the same
    precision's baseline (prefill excluded)."""
    runs = {f.stem: json.loads(f.read_text()) for f in folder.glob("*.json")}
    cols = ["precision", "shape", "tokens_per_step", "decode_tok_s", "e2e_tok_s", "speedup", "startup_s"]
    lines = [",".join(cols)]
    print(f"\n{'precision':9} {'shape':9} {'tok/step':>8} {'dec tok/s':>9} {'e2e tok/s':>9} {'speedup':>8}")
    for prec in TARGETS:
        base = runs.get(f"{prec}_baseline", {}).get("decode_tokens_per_second")
        for shape in SHAPES:
            r = runs.get(f"{prec}_{shape}")
            if r is None:
                print(f"{prec:9} {shape:9} (missing or failed)")
                lines.append(f"{prec},{shape}" + "," * (len(cols) - 2))
                continue
            al, e2e = r["mean_acceptance_length"], r["tokens_per_second"]
            dec = r["decode_tokens_per_second"] or float("nan")
            speedup = dec / base if base else float("nan")
            print(f"{prec:9} {shape:9} {al:8.2f} {dec:9.1f} {e2e:9.1f} {speedup:7.2f}x")
            lines.append(f"{prec},{shape},{al:.3f},{dec:.2f},{e2e:.2f},{speedup:.3f},{r['engine_startup_s']:.0f}")
    (folder / "summary.csv").write_text("\n".join(lines) + "\n")
    print(f"saved: {folder / 'summary.csv'}")
