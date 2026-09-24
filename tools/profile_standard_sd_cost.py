"""Cost a native verification graph with the acceptance runner's quantization.

Uses the pinned compiler snapshot and exact example-runner qconfig, BF16 norms
and softmax, signed KIVI parameters, and a 2048-slot static cache. Does not
modify the separate upstream profiler or the user's Voyager checkout.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
COMPILER = ROOT / "scratch/standard_sd_search_20260907/voyager-compiler"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(COMPILER / "src"))
sys.path.insert(0, str(COMPILER / "examples/language_modeling"))

import torch
from torch.utils._pytree import tree_flatten
from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig
from voyager_compiler import (DEFAULT_RUNTIME_TOLERANCE, ShapeProp, bufferize_graph,
    build_interstellar_tiler, convert_pt2e, fake_like, plan_memory, prepare_pt2e, transform)
from voyager_compiler.codegen.reporting import report
import common
from quantization_configs import annotate_kivi_cache
from tools.profile_spec_verify import _load_test_modules, _test_codegen_parser


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--tokens", type=int, required=True)
    parser.add_argument("--qconfig", default="mxnf4_attn_head_int6")
    parser.add_argument("--kivi", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--random-weights", action="store_true")
    parser.add_argument("--pe-array-size", default="64,64")
    parser.add_argument("--dram-bandwidth", type=float, default=32)
    parser.add_argument("--scratchpad-size", type=int, default=1835008)
    parser.add_argument("--vector-unit-width", type=int)
    parser.add_argument("--double-buffered-l2", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, required=True)
    own = parser.parse_args()
    torch.set_num_threads(own.threads)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    own.output.mkdir(parents=True, exist_ok=True)
    test, llama = _load_test_modules(COMPILER)
    llama._prompt_ids = lambda tokenizer, length: torch.arange(length).remainder(tokenizer.vocab_size - 3).add(3).unsqueeze(0)
    # Match the existing executable acceptance cache's 2048 slots.
    llama.DECODE_MAX_GEN = 2048 - own.context
    argv = ["llama_decode", "--model_name_or_path", own.model, "--qconfig", own.qconfig,
            "--bf16", "--compile_single_layer", "--layout_policy", "systolic",
            "--pe_array_size", own.pe_array_size, "--scratchpad_size", str(own.scratchpad_size),
            "--num_banks", "16", "--bank_width", "32",
            "--frequency", "1.0", "--dram_bandwidth", str(own.dram_bandwidth), "--dram_access_latency", "100",
            "--context_length", str(own.context), "--model_output_dir", str(own.output)]
    if own.double_buffered_l2:
        argv.append("--double_buffered_l2")
    if own.vector_unit_width is not None:
        argv.extend(["--vector_unit_width", str(own.vector_unit_width)])
    args = _test_codegen_parser(test).parse_args(argv)
    # The compiler parser defaults L2 buffering on, so omitting its flag is
    # insufficient to represent an explicit --no-double-buffered-l2 request.
    args.double_buffered_l2 = own.double_buffered_l2
    start = time.monotonic()
    try:
        config_model = AutoConfig.from_pretrained(own.model)
    except OSError:
        if own.model != "meta-llama/Llama-2-7b-hf":
            raise
        config_model = LlamaConfig(vocab_size=32000, hidden_size=4096,
            intermediate_size=11008, num_hidden_layers=32, num_attention_heads=32,
            num_key_value_heads=32, max_position_embeddings=4096,
            rms_norm_eps=1e-5, tie_word_embeddings=False)
    full_layers = config_model.num_hidden_layers
    if own.random_weights:
        config_model.num_hidden_layers = own.layers
        model = AutoModelForCausalLM.from_config(config_model,
            torch_dtype=torch.bfloat16, attn_implementation=args.attn_implementation).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(own.model, num_hidden_layers=own.layers,
                    torch_dtype=torch.bfloat16, attn_implementation=args.attn_implementation).eval()
    # Qwen2 configs retain one cache-type entry per checkpoint layer even when
    # Transformers constructs a truncated stack for a compiler probe. Keep the
    # metadata aligned so StaticCache exports only the layers that exist.
    if getattr(model.config, "layer_types", None) is not None:
        model.config.layer_types = model.config.layer_types[: own.layers]
    # The profiler supplies synthetic calibration IDs; no tokenizer files are
    # required or used to interpret acceptance tokens.
    tokenizer = SimpleNamespace(vocab_size=model.config.vocab_size)
    ta = llama.get_transform_args(args, test.VECTOR_PIPELINE)
    ca = llama.get_compile_args(args)
    graph, ea, ek = llama.build_decode(model, tokenizer, args, ta["config"], own.tokens)
    common.rewrite_for_compiler(graph, model, own.tokens)
    quantizer = common.build_quantizer(own.qconfig, True, own.kivi)
    if own.kivi:
        annotate_kivi_cache(graph)
    kv = llama.kv_cache_state(graph)
    graph = prepare_pt2e(graph, quantizer, ea, ek)
    for _ in range(2):
        llama.restore_kv_cache(graph, kv)
        graph(*ea, **ek)
    llama.restore_kv_cache(graph, kv)
    convert_pt2e(graph)
    transform(graph, ea, ek, **ta)
    config = ca["config"]
    flat, _ = tree_flatten((ea, ek))
    ShapeProp(graph).propagate(*map(fake_like, flat))
    tolerance = ca["runtime_tolerance"]
    tiler = build_interstellar_tiler(config, runtime_tolerance=DEFAULT_RUNTIME_TOLERANCE if tolerance is None else tolerance)
    bufferize_graph(graph, pipelined=config.double_buffered_l2, tiler=tiler)
    memory = plan_memory(graph, config)
    result = report(graph, config, output_dir=str(own.output), basename=f"N{own.tokens}")
    records = [r for r in result.records if any(f"layers_{i}_" in r.node_name + r.kernel for i in range(own.layers))]
    if not records:
        raise RuntimeError("No decoder-layer records")
    layer_cycles = max(r.end for r in records) - min(r.start for r in records)
    rest_cycles = result.total_latency - layer_cycles
    ms = lambda cycles: cycles / (config.frequency * 1e6)
    payload = {
        "status": "complete", "model": own.model, "tokens": own.tokens,
        "qconfig": own.qconfig, "kivi": own.kivi, "norm_softmax": "bf16",
        "context": own.context, "cache_slots": 2048,
        "voyager_commit": "67a0e907f02c8af29ec4061187e786fb89b97d23",
        "hardware": vars(config), "latency_ms": ms(result.total_latency),
        "decoder_layer_ms": ms(layer_cycles), "rest_ms": ms(rest_cycles),
        "probe_layers": own.layers, "extrapolated_layers": full_layers,
        "weights": "seeded random, architecture matched" if own.random_weights else "checkpoint",
        "extrapolated_full_model_ms": ms(rest_cycles + full_layers / own.layers * layer_cycles),
        "extrapolation": "Rest plus full/probe layer-count times decoder-block span",
        "dram_read_bytes": result.dram_read_bytes, "dram_write_bytes": result.dram_write_bytes,
        "dram_kv_bytes": result.dram_kv_bytes, "scratchpad_bytes": memory.scratchpad_bytes,
        "elapsed_seconds": time.monotonic() - start,
    }
    (own.output / "summary.json").write_text(json.dumps(payload, indent=2, default=str) + "\n")
    print("RESULT " + json.dumps(payload, default=str), flush=True)


if __name__ == "__main__":
    main()
