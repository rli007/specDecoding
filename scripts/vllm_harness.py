#!/usr/bin/env python
"""Minimal vLLM harness: speculative decoding x quantization, on one Modal GPU.

One run = one config. It reports:
  - mean acceptance length  (tokens emitted per target forward = paper's tau + 1)
  - per-position acceptance (how often draft token 1, 2, 3, ... was accepted)
  - output tokens/s at batch size 1  (real GPU kernels; NOT a Sphinx number)
  - every generated text, so greedy runs can be diffed against a baseline

Examples (run from the repo root; prefix MODAL_PROFILE=ryan10035869):

  # plain decoding, checkpoint precision
  modal run scripts/vllm_harness.py::main --model meta-llama/Llama-3.1-8B-Instruct

  # EAGLE-3, 5 draft tokens per step
  modal run scripts/vllm_harness.py::main --model meta-llama/Llama-3.1-8B-Instruct \
      --spec eagle3 --draft yuhuili/EAGLE3-LLaMA3.1-Instruct-8B --k 5

  # same, with the target quantized to FP8 when it loads
  ... --quant fp8_per_tensor

  # small draft model (must share the target's tokenizer)
  ... --spec draft_model --draft meta-llama/Llama-3.2-1B-Instruct --k 4

  # n-gram prompt lookup (no draft weights)
  ... --spec ngram --k 4

  # full grid: {baseline, EAGLE-3, DFlash, draft-model SD} x {BF16, FP8, INT8, NVFP4}
  VLLM_GPU=RTX-PRO-6000 modal run scripts/vllm_harness.py::sweep

  # the same grid for another target family (FAMILIES below), e.g. Qwen3-8B
  VLLM_GPU=RTX-PRO-6000 modal run scripts/vllm_harness.py::sweep --family qwen3_8b

  # one Qwen3 config. Qwen3's chat template thinks by default; the Qwen3-8B targets in
  # FAMILIES run with thinking off unless --thinking on is passed
  modal run scripts/vllm_harness.py::main --model Qwen/Qwen3-8B \
      --spec dflash --draft z-lab/Qwen3-8B-DFlash-b16 --k 15

Knobs:
  --quant        Target precision. Omit for the checkpoint's own dtype. Applied at
                 load time: fp8_per_tensor, fp8_per_block, mxfp4, bitsandbytes (NF4).
                 Pre-quantized checkpoints (AWQ, GPTQ, compressed-tensors) need no
                 flag: pass the quantized repo as --model.
  --draft-quant  Same, but for the --spec draft_model drafter.
  --spec         vLLM speculative method: ngram, draft_model, eagle, eagle3, suffix, ...
  --k            Draft tokens proposed per step.
  --thinking     on / off: passes enable_thinking to the chat template (Qwen3). Omitted, a
                 model listed in FAMILIES gets its family's setting (Qwen3-8B: off) and any
                 other model the template's own default.
  VLLM_GPU=...   Environment variable for the GPU type (default L4: 24 GB, native FP8).

Results: run_logs/vllm/<tag>.json locally, plus a copy on the
specdecoding-results volume under vllm/ in case the connection drops
(use `modal run --detach` for long runs).
"""

import dataclasses
import json
import os
import re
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
    start = time.perf_counter()
    llm = LLM(
        model=config["model"],
        quantization=config["quant"],  # None = checkpoint precision
        speculative_config=spec,  # None = plain decoding
        max_model_len=4096,
        max_num_seqs=1,  # batch size 1, like the rest of this repo
        disable_log_stats=False,  # turns on vLLM's metrics
        **({"per_request_spec_decode_metrics": "detailed"} if spec else {}),  # per-step acceptance log
        **({"linear_backend": config["linear_backend"]} if config["linear_backend"] else {}),
    )
    startup_s = time.perf_counter() - start

    # 2. Prompts in the model's chat format; greedy by default (lossless).
    tok = llm.get_tokenizer()
    prompts = [{"prompt_token_ids": encode_chat(tok, q, config.get("chat") or {})} for q in questions]
    params = SamplingParams(temperature=config["temperature"], max_tokens=config["max_tokens"])

    # 3. Warm up once, then time the real run. vLLM's metrics are running
    #    totals, so snapshot before and after and keep the difference.
    llm.generate(prompts[:1], SamplingParams(max_tokens=8))
    before = llm.get_metrics()
    start = time.perf_counter()
    outputs = llm.generate(prompts, params)
    seconds = time.perf_counter() - start
    engine = metrics_delta(before, llm.get_metrics())

    # 4. Headline numbers. One verify step = one target forward over the drafts.
    steps = engine.get("vllm:spec_decode_num_drafts", 0)
    drafted = engine.get("vllm:spec_decode_num_draft_tokens", 0)
    accepted = engine.get("vllm:spec_decode_num_accepted_tokens", 0)
    per_pos = engine.get("vllm:spec_decode_num_accepted_tokens_per_pos", [])
    per_request = [request_record(q, o) for q, o in zip(questions, outputs)]
    out_tokens = sum(r["output_tokens"] for r in per_request)
    decode_s = sum(r["decode_s"] or 0 for r in per_request)
    result = {
        "config": config,
        "gpu": GPU,
        "vllm_version": VLLM_VERSION,
        "engine_startup_s": startup_s,
        "output_tokens": out_tokens,
        "seconds": seconds,
        "tokens_per_second": out_tokens / seconds,  # end to end, includes prefill
        # decode only: the first token of each answer comes from prefill
        "decode_tokens_per_second": (out_tokens - len(outputs)) / decode_s if decode_s else None,
        "verify_steps": steps,
        "mean_acceptance_length": 1 + accepted / steps if steps else 1.0,
        "draft_acceptance_rate": accepted / drafted if drafted else None,
        "acceptance_per_position": [n / steps for n in per_pos] if steps else [],
        "per_request": per_request,  # timing, acceptance histogram, per-step log, text
        "vllm_metrics": engine,  # every engine metric, timed run only
    }

    path = Path("/results/vllm") / f"{config['tag']}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2))
    results.commit()
    return result


def encode_chat(tok, question: str, chat: dict | None = None) -> list[int]:
    """Wrap one question in the model's chat format and tokenize it.
    `chat` = extra chat-template arguments, e.g. {"enable_thinking": False} for Qwen3."""
    if getattr(tok, "chat_template", None):  # Llama-3-Instruct, Qwen, ...
        text = tok.apply_chat_template(
            [{"role": "user", "content": question}], add_generation_prompt=True, tokenize=False,
            **(chat or {}),
        )
        return tok.encode(text, add_special_tokens=False)  # template already has BOS
    # No template (e.g. Vicuna v1.3): same format as tools/run_medusa_mtbench.py.
    return tok.encode(f"{VICUNA_SYSTEM} USER: {question} ASSISTANT:")


def request_record(question: str, out) -> dict:
    """Everything vLLM reports about one request."""
    c = out.outputs[0]
    t = dataclasses.asdict(out.metrics) if dataclasses.is_dataclass(out.metrics) else {}
    n = len(c.token_ids)
    decode_s = t["last_token_ts"] - t["first_token_ts"] if t else None
    return {
        "question": question,
        "text": c.text,
        "output_tokens": n,
        "finish_reason": c.finish_reason,
        "prefill_s": t["first_token_ts"] - t["scheduled_ts"] if t else None,
        "decode_s": decode_s,
        "decode_tokens_per_second": (n - 1) / decode_s if decode_s else None,
        "timing": t,  # raw engine timestamps
        "spec_decode": c.spec_decode_metrics.to_dict() if c.spec_decode_metrics else None,
    }


def metrics_delta(before: list, after: list) -> dict:
    """Every vLLM engine metric over the timed run: after minus before.
    Gauges (levels such as KV-cache usage) are kept as-is."""

    def key(m):
        labels = ",".join(f"{k}={v}" for k, v in sorted(m.labels.items()) if k not in ("model_name", "engine"))
        return f"{m.name}{{{labels}}}" if labels else m.name

    old = {key(m): m for m in before}
    delta = {}
    for m in after:
        b, kind = old.get(key(m)), type(m).__name__
        if kind == "Counter":
            delta[key(m)] = m.value - (b.value if b else 0)
        elif kind == "Vector":
            delta[key(m)] = [x - (b.values[i] if b else 0) for i, x in enumerate(m.values)]
        elif kind == "Histogram":
            delta[key(m)] = {
                "count": m.count - (b.count if b else 0),
                "sum": m.sum - (b.sum if b else 0.0),
                "buckets": {le: n - (b.buckets.get(le, 0) if b else 0) for le, n in m.buckets.items()},
            }
        else:  # Gauge
            delta[key(m)] = m.value
    return delta


QUESTIONS = "data/mt_bench/question.jsonl"


def load_questions(path: str, n: int) -> list[str]:
    """First turn of the first n MT-Bench questions."""
    return [json.loads(line)["turns"][0] for line in Path(path).read_text().splitlines()[:n]]


def make_config(model, quant="", spec="", draft="", k=5, draft_quant="",
                max_tokens=256, temperature=0.0, tag="", linear_backend="", chat=None) -> dict:
    if not tag:  # e.g. Llama-3.1-8B-Instruct_noquant_eagle3_EAGLE3-..._k5_<time>
        name = [model.split("/")[-1], quant or "noquant"]
        if spec:
            name += [spec, draft.split("/")[-1], f"k{k}"] if draft else [spec, f"k{k}"]
        tag = "_".join(name + [time.strftime("%Y%m%d-%H%M%S")])
    return dict(
        tag=tag, model=model, quant=quant or None, spec=spec or None, draft=draft or None,
        k=k, draft_quant=draft_quant or None, max_tokens=max_tokens, temperature=temperature,
        linear_backend=linear_backend or None,
        chat=chat or {},  # extra chat-template arguments (Qwen3: {"enable_thinking": False})
    )


def save_local(result: dict) -> Path:
    out = Path("run_logs/vllm") / f"{result['config']['tag']}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    return out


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
    linear_backend: str = "",
    questions: str = QUESTIONS,
    thinking: str = "",
):
    if thinking not in ("", "on", "off"):
        raise ValueError("--thinking takes on or off")
    qs = load_questions(questions, num_prompts)
    config = make_config(model, quant, spec, draft, k, draft_quant, max_tokens, temperature,
                         linear_backend=linear_backend, chat=chat_arguments(model, thinking))
    r = run.remote(config, qs)
    out = save_local(r)
    print(f"\n=== {config['tag']} on {GPU} ===")
    print(f"prompts x max tokens      : {len(qs)} x {max_tokens} (generated {r['output_tokens']})")
    print(f"mean acceptance length    : {r['mean_acceptance_length']:.3f} tokens/step")
    print(f"acceptance by position    : {' '.join(f'{p:.2f}' for p in r['acceptance_per_position'])}")
    print(f"draft acceptance rate     : {r['draft_acceptance_rate']}")
    print(f"decode tokens/s (GPU)     : {r['decode_tokens_per_second']}")
    print(f"end-to-end tokens/s (GPU) : {r['tokens_per_second']:.1f}")
    print(f"saved                     : {out}")


# ---------------------------------------------------------------------------
# Sweep: every algorithm x every target precision, one GPU per run, in parallel.
#   VLLM_GPU=RTX-PRO-6000 modal run scripts/vllm_harness.py::sweep
# Rerun some configs into an existing sweep folder:
#   ... ::sweep --only bf16_baseline,int8 --into sweep_20261113-101823
# (add the folder's --family for any target but Llama; a mismatched folder is refused)

# Precision = which target checkpoint. The quantized ones are all RedHatAI
# llm-compressor checkpoints (weights AND activations quantized).
TARGETS = {
    "bf16": "meta-llama/Llama-3.1-8B-Instruct",
    "fp8": "RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8",  # W8A8 FP8, per-tensor scales
    "int8": "RedHatAI/Meta-Llama-3.1-8B-Instruct-quantized.w8a8",  # W8A8 INT8
    "nvfp4": "RedHatAI/Llama-3.1-8B-Instruct-NVFP4",  # W4A4 NVFP4, 16-value groups
}
# vLLM 0.33's CUTLASS INT8 kernel refuses Blackwell (SM120), so INT8 uses its Triton kernel.
BACKENDS = {"int8": "triton"}
# Algorithm = (vLLM method, drafter weights, draft tokens per step). Drafters stay BF16.
ALGOS = {
    "baseline": ("", "", 0),
    "eagle3": ("eagle3", "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B", 5),
    "dflash": ("dflash", "z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat", 9),  # model card's k
    "sd": ("draft_model", "meta-llama/Llama-3.2-1B-Instruct", 5),
}

# Qwen3-8B (wired 2026-11-28 from Hub cards and configs; not run yet). The quantized
# targets are RedHatAI llm-compressor checkpoints again; there is no W8A8 INT8 one.
QWEN3_8B_TARGETS = {
    "bf16": "Qwen/Qwen3-8B",
    "fp8": "RedHatAI/Qwen3-8B-FP8-dynamic",  # FP8 weights, FP8 activations with dynamic scales
    "nvfp4": "RedHatAI/Qwen3-8B-NVFP4",  # W4A4 NVFP4
}
QWEN3_8B_ALGOS = {
    "baseline": ("", "", 0),
    "eagle3": ("eagle3", "AngelSlim/Qwen3-8B_eagle3", 5),  # the drafter tools/eagle3_search.py loads
    "dflash": ("dflash", "z-lab/Qwen3-8B-DFlash-b16", 15),  # model card's k (block 16)
    "sd": ("draft_model", "Qwen/Qwen3-0.6B", 5),  # smallest model sharing the tokenizer
}
# Family = one target model: its precisions, algorithms, kernel overrides and extra
# chat-template arguments. Qwen3 answers in thinking mode unless told otherwise, and
# its drafters were trained with thinking off.
FAMILIES = {
    "llama31_8b": dict(targets=TARGETS, algos=ALGOS, backends=BACKENDS, chat={}),
    "qwen3_8b": dict(targets=QWEN3_8B_TARGETS, algos=QWEN3_8B_ALGOS, backends={},
                     chat={"enable_thinking": False}),
}


def chat_arguments(model: str, thinking: str = "") -> dict:
    """Chat-template arguments for a one-off run: --thinking on/off if given, otherwise
    the family's own setting for a model listed above, otherwise none."""
    if thinking:
        return {"enable_thinking": thinking == "on"}
    return next((f["chat"] for f in FAMILIES.values() if model in f["targets"].values()), {})


def folder_family(folder: str) -> str | None:
    """The family a sweep folder belongs to, read from its name (None = name does not say)."""
    for key in FAMILIES:
        if key != "llama31_8b" and folder.startswith(f"sweep_{key}_"):
            return key
    return "llama31_8b" if re.fullmatch(r"sweep_\d{8}-\d{6}", folder) else None


@app.function(
    image=image,
    timeout=60 * 60,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/cache": hf_cache},
)
def prefetch(repos: list[str]):
    """Download all weights once on a cheap CPU container, so parallel GPU runs don't race."""
    from huggingface_hub import snapshot_download

    for repo in repos:
        snapshot_download(repo, ignore_patterns=["original/*", "*.pth"])
    hf_cache.commit()


@app.local_entrypoint()
def sweep(num_prompts: int = 20, max_tokens: int = 256, questions: str = QUESTIONS,
          only: str = "", into: str = "", family: str = "llama31_8b"):
    if family not in FAMILIES:
        raise ValueError(f"--family takes one of {sorted(FAMILIES)}")
    fam = FAMILIES[family]
    qs = load_questions(questions, num_prompts)
    prefix = "sweep_" if family == "llama31_8b" else f"sweep_{family}_"  # Llama folders keep their old names
    folder = into or f"{prefix}{time.strftime('%Y%m%d-%H%M%S')}"
    if into:  # run names repeat across families, so a folder holds one family: never mix or overwrite
        held = {json.loads(f.read_text()).get("config", {}).get("model")
                for f in (Path("run_logs/vllm") / into).glob("*.json")} - {None}
        if folder_family(into) not in (None, family) or not held <= set(fam["targets"].values()):
            raise ValueError(f"--into {into} is not a {family} sweep folder; pass the matching --family")
    wanted = [w for w in only.split(",") if w]  # "int8" matches every int8 run
    configs = []
    for prec, model in fam["targets"].items():
        for algo, (method, drafter, k) in fam["algos"].items():
            name = f"{prec}_{algo}"
            if wanted and not any(name.startswith(w) for w in wanted):
                continue
            configs.append(make_config(model, spec=method, draft=drafter, k=k, max_tokens=max_tokens,
                                       tag=f"{folder}/{name}", linear_backend=fam["backends"].get(prec, ""),
                                       chat=fam["chat"]))

    prefetch.remote(sorted({c["model"] for c in configs} | {c["draft"] for c in configs if c["draft"]}))
    for c, r in zip(configs, run.starmap([(c, qs) for c in configs], return_exceptions=True)):
        if isinstance(r, Exception):
            print(f"FAILED {c['tag']}: {str(r).splitlines()[0][:120]}")
        else:
            save_local(r)
    summarize(Path("run_logs/vllm") / folder, family)


def summarize(folder: Path, family: str = "llama31_8b"):
    """Table of every run saved in a sweep folder. Speedup uses decode-only tokens/s
    (prefill excluded) against the same precision's baseline."""
    targets, algos = FAMILIES[family]["targets"], FAMILIES[family]["algos"]
    runs = {f.stem: json.loads(f.read_text()) for f in folder.glob("*.json")}
    cols = ["precision", "algo", "tokens_per_step", "draft_acceptance_rate",
            "decode_tok_s", "e2e_tok_s", "speedup", "startup_s"]
    lines = [",".join(cols)]
    print(f"\n{'precision':9} {'algo':9} {'tok/step':>8} {'acc.rate':>8} {'dec tok/s':>9} {'e2e tok/s':>9} {'speedup':>8}")
    for prec in targets:
        base = runs.get(f"{prec}_baseline", {}).get("decode_tokens_per_second")
        for algo in algos:
            r = runs.get(f"{prec}_{algo}")
            if r is None:
                print(f"{prec:9} {algo:9} (missing or failed)")
                lines.append(f"{prec},{algo}" + "," * (len(cols) - 2))
                continue
            al, e2e = r["mean_acceptance_length"], r["tokens_per_second"]
            dec = r["decode_tokens_per_second"] or float("nan")
            rate = r["draft_acceptance_rate"] if r["draft_acceptance_rate"] is not None else float("nan")
            speedup = dec / base if base else float("nan")
            print(f"{prec:9} {algo:9} {al:8.2f} {rate:8.2f} {dec:9.1f} {e2e:9.1f} {speedup:7.2f}x")
            lines.append(f"{prec},{algo},{al:.3f},{rate:.3f},{dec:.2f},{e2e:.2f},{speedup:.3f},{r['engine_startup_s']:.0f}")
    (folder / "summary.csv").write_text("\n".join(lines) + "\n")
    print(f"saved: {folder / 'summary.csv'}")
