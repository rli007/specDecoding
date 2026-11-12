#!/usr/bin/env python
"""Minimal vLLM harness: speculative decoding x quantization, on one Modal GPU.

One run = one config. It reports:
  - mean acceptance length  (tokens emitted per target forward = paper's tau + 1)
  - per-position acceptance (how often draft token 1, 2, 3, ... was accepted)
  - output tokens/s at batch size 1  (real GPU kernels; NOT a Sphinx number)
  - every generated text, so greedy runs can be diffed against a baseline

Examples (run from the repo root; prefix MODAL_PROFILE=ryan10035869):

  # plain decoding, checkpoint precision
  modal run scripts/vllm_harness.py --model meta-llama/Llama-3.1-8B-Instruct

  # EAGLE-3, 5 draft tokens per step
  modal run scripts/vllm_harness.py --model meta-llama/Llama-3.1-8B-Instruct \
      --spec eagle3 --draft yuhuili/EAGLE3-LLaMA3.1-Instruct-8B --k 5

  # same, with the target quantized to FP8 when it loads
  ... --quant fp8_per_tensor

  # small draft model (must share the target's tokenizer)
  ... --spec draft_model --draft meta-llama/Llama-3.2-1B-Instruct --k 4

  # n-gram prompt lookup (no draft weights)
  ... --spec ngram --k 4

Knobs:
  --quant        Target precision. Omit for the checkpoint's own dtype. Applied at
                 load time: fp8_per_tensor, fp8_per_block, mxfp4, bitsandbytes (NF4).
                 Pre-quantized checkpoints (AWQ, GPTQ, compressed-tensors) need no
                 flag: pass the quantized repo as --model.
  --draft-quant  Same, but for the --spec draft_model drafter.
  --spec         vLLM speculative method: ngram, draft_model, eagle, eagle3, suffix, ...
  --k            Draft tokens proposed per step.
  VLLM_GPU=...   Environment variable for the GPU type (default L4: 24 GB, native FP8).

Results: run_logs/vllm/<tag>.json locally, plus a copy on the
specdecoding-results volume under vllm/ in case the connection drops
(use `modal run --detach` for long runs).
"""

import json
import os
import time
from pathlib import Path

import modal

VLLM_VERSION = "0.33.0"
GPU = os.environ.get("VLLM_GPU", "L4")

app = modal.App("vllm-harness")
image = (
    # vLLM 0.33 ships torch built for CUDA 13; the devel image adds nvcc for kernel JIT.
    modal.Image.from_registry("nvidia/cuda:13.0.2-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "vllm-bnb-plugin")  # plugin = NF4 support
    .env({"HF_HOME": "/cache/huggingface"})
)
hf_cache = modal.Volume.from_name("specdecoding-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("specdecoding-results", create_if_missing=True)

VICUNA_SYSTEM = (
    "A chat between a curious user and an artificial intelligence assistant. "
    "The assistant gives helpful, detailed, and polite answers to the user's questions."
)


@app.function(
    image=image,
    gpu=GPU,
    timeout=60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache, "/results": results},
)
def run(config: dict, questions: list[str]) -> dict:
    from vllm import LLM, SamplingParams

    # 1. Engine = target model (+ quantization) (+ speculator).
    spec = None
    if config["spec"]:
        spec = {"method": config["spec"], "num_speculative_tokens": config["k"]}
        if config["draft"]:
            spec["model"] = config["draft"]
        if config["draft_quant"]:
            spec["quantization"] = config["draft_quant"]
        if config["quant"] == "bitsandbytes" and config["draft"]:
            # The NF4 loader can't read EAGLE heads; load drafter weights normally.
            spec["draft_load_config"] = {"load_format": "auto"}
    llm = LLM(
        model=config["model"],
        quantization=config["quant"],  # None = checkpoint precision
        speculative_config=spec,  # None = plain decoding
        max_model_len=4096,
        max_num_seqs=1,  # batch size 1, like the rest of this repo
        disable_log_stats=False,  # turns on the spec-decode counters
    )

    # 2. Prompts in the model's chat format; greedy by default (lossless).
    tok = llm.get_tokenizer()
    prompts = [{"prompt_token_ids": encode_chat(tok, q)} for q in questions]
    params = SamplingParams(temperature=config["temperature"], max_tokens=config["max_tokens"])

    # 3. Warm up once, then time the real run. Counters are cumulative,
    #    so subtract the warm-up's share.
    llm.generate(prompts[:1], SamplingParams(max_tokens=8))
    before = spec_counters(llm)
    start = time.perf_counter()
    outputs = llm.generate(prompts, params)
    seconds = time.perf_counter() - start
    after = spec_counters(llm)

    steps = after["drafts"] - before["drafts"]
    accepted = after["accepted"] - before["accepted"]
    per_pos = [a - b for a, b in zip(after["per_pos"], before["per_pos"] or [0] * len(after["per_pos"]))]
    out_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)

    result = {
        "config": config,
        "gpu": GPU,
        "vllm_version": VLLM_VERSION,
        "output_tokens": out_tokens,
        "seconds": seconds,
        "tokens_per_second": out_tokens / seconds,
        "verify_steps": steps,
        "mean_acceptance_length": 1 + accepted / steps if steps else 1.0,
        "acceptance_per_position": [n / steps for n in per_pos] if steps else [],
        "outputs": [{"question": q, "text": o.outputs[0].text} for q, o in zip(questions, outputs)],
    }

    path = Path("/results/vllm") / f"{config['tag']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    results.commit()
    return result


def encode_chat(tok, question: str) -> list[int]:
    """Wrap one question in the model's chat format and tokenize it."""
    if getattr(tok, "chat_template", None):  # Llama-3-Instruct, Qwen, ...
        text = tok.apply_chat_template(
            [{"role": "user", "content": question}], add_generation_prompt=True, tokenize=False
        )
        return tok.encode(text, add_special_tokens=False)  # template already has BOS
    # No template (e.g. Vicuna v1.3): same format as tools/run_medusa_mtbench.py.
    return tok.encode(f"{VICUNA_SYSTEM} USER: {question} ASSISTANT:")


def spec_counters(llm) -> dict:
    """vLLM's cumulative speculative-decoding counters (all zero without --spec)."""
    counts = {"drafts": 0, "accepted": 0, "per_pos": []}
    for m in llm.get_metrics():
        if m.name == "vllm:spec_decode_num_drafts":
            counts["drafts"] += m.value
        elif m.name == "vllm:spec_decode_num_accepted_tokens":
            counts["accepted"] += m.value
        elif m.name == "vllm:spec_decode_num_accepted_tokens_per_pos":
            counts["per_pos"] = list(m.values)
    return counts


@app.local_entrypoint()
def main(
    model: str,
    quant: str = "",
    spec: str = "",
    draft: str = "",
    k: int = 5,
    draft_quant: str = "",
    num_prompts: int = 10,
    max_tokens: int = 256,
    temperature: float = 0.0,
    questions: str = "data/mt_bench/question.jsonl",
):
    lines = Path(questions).read_text().splitlines()[:num_prompts]
    qs = [json.loads(line)["turns"][0] for line in lines]  # first turn of each MT-Bench question

    name = [model.split("/")[-1], quant or "noquant"]
    if spec:
        name += [spec, draft.split("/")[-1], f"k{k}"] if draft else [spec, f"k{k}"]
    tag = "_".join(name + [time.strftime("%Y%m%d-%H%M%S")])
    config = dict(
        tag=tag, model=model, quant=quant or None, spec=spec or None, draft=draft or None,
        k=k, draft_quant=draft_quant or None, max_tokens=max_tokens, temperature=temperature,
    )

    r = run.remote(config, qs)

    out = Path("run_logs/vllm") / f"{tag}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(r, indent=2))
    print(f"\n=== {tag} on {GPU} ===")
    print(f"prompts x max tokens      : {len(qs)} x {max_tokens} (generated {r['output_tokens']})")
    print(f"mean acceptance length    : {r['mean_acceptance_length']:.3f} tokens/step")
    print(f"acceptance by position    : {' '.join(f'{p:.2f}' for p in r['acceptance_per_position'])}")
    print(f"tokens/s (batch 1, GPU)   : {r['tokens_per_second']:.1f}")
    print(f"saved                     : {out}")
