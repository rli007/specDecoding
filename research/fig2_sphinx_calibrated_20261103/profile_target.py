"""Compile one N-row target (or draft-LLM) decode/verify step on a chosen
Voyager checkout and record its modeled latency.

This is the September 29 ``run_profile.py --kind target|draft`` chain
(tools/profile_standard_sd_cost.py + profile_standard_sd_tree_cost.py)
rewritten as ONE self-contained script so the compiler root is a parameter
instead of a hard-coded snapshot path.  Behaviour kept on purpose:

* seeded random weights, architecture matched (cost only; no acceptance)
* one decoder layer compiled (``--layers``), rest + 32/1 x layer span
  extrapolated; ``--layers 2`` gives the cross-check the upstream help
  recommends (the last layer is built differently from the others)
* prefix 1024, static cache of ``--cache-slots`` (2048, as September 29)
* runtime tree mask + depth position ids; chain/binary/star layouts all
  cost the same because the mask is a dense addend (the September control)
* attention/head int6 under NF4 (no KIVI split quantizer), norms/softmax bf16
* the same Sphinx hardware flags, now passed through the upstream CLI,
  including the NEW ``--matrix_vector_unit_width`` (128) which upstream
  otherwise defaults to the array columns (64).

Outputs in ``--output``: ``manifest.json`` (every input + compiler
identity), ``summary.json`` (latencies, bytes, dispatch), ``operations.json``
(kernel rows, ops, records), ``N<tokens>.xlsx`` (the compiler workbook with
its Calibration sheet), optional perfetto trace.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw  # noqa: E402

hw.offline_env()

MODELS = {
    "target": ("meta-llama/Llama-3.1-8B-Instruct", HERE / "model_configs/llama-3.1-8b-instruct.json"),
    "draft": ("meta-llama/Llama-3.2-1B", HERE / "model_configs/llama-3.2-1b.json"),
}


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compiler-root", type=Path, required=True, help="voyager-compiler checkout / worktree")
    p.add_argument("--kind", choices=sorted(MODELS), default="target",
                   help="target = Llama-3.1-8B-Instruct; draft = Llama-3.2-1B chain-SD drafter")
    p.add_argument("--model", default=None, help="HF id override (config must be in the local HF cache)")
    p.add_argument("--config-json", type=Path, default=None,
                   help="model config JSON (any architecture transformers knows, by its model_type) to use instead of the HF cache (default: the bundled one for --kind)")
    p.add_argument("--tokens", type=int, required=True, help="N: rows in the step (1 = plain decode)")
    p.add_argument("--precision", choices=sorted(hw.PRECISIONS), default="nf4")
    p.add_argument("--qconfig", default=None, help="explicit upstream qconfig name (overrides --precision)")
    p.add_argument("--layout", choices=("chain", "binary", "star"), default="chain",
                   help="tree topology of the runtime mask (cost-identical; chain = causal control)")
    p.add_argument("--layers", type=int, default=1, help="decoder layers compiled before extrapolation")
    p.add_argument("--context", type=int, default=1024, help="prefilled prefix length")
    p.add_argument("--cache-slots", type=int, default=2048, help="static KV cache slots (Sept 29: 2048)")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--perfetto", action="store_true", help="also write the perfetto trace (large)")
    p.add_argument("--no-records", action="store_true", help="omit per-record timeline from operations.json")
    p.add_argument("--output", type=Path, required=True)
    hw.add_hardware_args(p)
    return p.parse_args()


def main():
    own = parse()
    own.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    qconfig = own.qconfig or hw.PRECISIONS[own.precision][0]
    if qconfig in hw.EXTRA_QCONFIGS:
        hw.register_extra_qconfig(own.compiler_root, qconfig)
    model_id, bundled = MODELS[own.kind]
    model_id = own.model or model_id
    manifest = {
        "status": "running", "kind": own.kind, "model": model_id, "tokens": own.tokens,
        "precision": own.precision, "qconfig": qconfig, "layout": own.layout, "layers": own.layers,
        "context": own.context, "cache_slots": own.cache_slots,
        "hardware": hw.hardware_dict(own), "compiler": hw.compiler_identity(own.compiler_root),
        "environment": hw.environment_note(),
        "weights": "seeded random, architecture matched; cost only, no acceptance",
        "exclusions": ["prefill", "sampling/top-k", "tree construction", "accepted-path commit/gather",
                       "host launch overhead", "target feature export"],
        "cache": f"BF16, {own.cache_slots} static slots, {own.context} prefix; attention quantized per qconfig",
    }
    hw.write_json(own.output / "manifest.json", manifest)

    try:
        summary = run(own, qconfig, model_id, bundled)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = repr(exc)
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - started
        hw.write_json(own.output / "manifest.json", manifest)
    print("RESULT " + json.dumps(summary, default=str), flush=True)


def run(own, qconfig, model_id, bundled):
    test, llama = hw.load_compiler(own.compiler_root)
    import common  # noqa: PLC0415  (examples/language_modeling/common.py of the loaded checkout)
    import torch  # noqa: PLC0415
    from torch._export.utils import _disable_aten_to_metadata_assertions  # noqa: PLC0415
    from torch.utils._pytree import tree_flatten  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig  # noqa: PLC0415
    from transformers.integrations.executorch import TorchExportableModuleWithStaticCache  # noqa: PLC0415
    from voyager_compiler import (DEFAULT_RUNTIME_TOLERANCE, ShapeProp, bufferize_graph,  # noqa: PLC0415
                                  build_interstellar_tiler, convert_pt2e, fake_like, plan_memory,
                                  prepare_pt2e, transform)
    from voyager_compiler.codegen.reporting import report  # noqa: PLC0415

    torch.set_num_threads(own.threads)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)

    # Same two patches as the September profiler: synthetic prompt ids (no
    # tokenizer / dataset needed) and a cache sized to --cache-slots.
    llama._prompt_ids = lambda tokenizer, length: (
        torch.arange(length).remainder(tokenizer.vocab_size - 3).add(3).unsqueeze(0))
    llama.DECODE_MAX_GEN = own.cache_slots - own.context

    args = hw.parse_compiler_args(test, hw.hardware_argv(
        own, qconfig=qconfig, layers=own.layers, context=own.context, output_dir=own.output))
    args.double_buffered_l2 = own.double_buffered_l2  # parser default is True; honour --no-

    # Model config: HF cache first, bundled JSON as the offline fallback.
    if own.config_json is not None:
        fields = json.loads(Path(own.config_json).read_text())
        config_model = AutoConfig.for_model(fields.pop("model_type", "llama"), **fields)
        config_source = str(own.config_json)
    else:
        try:
            config_model = AutoConfig.from_pretrained(model_id)
            config_source = f"hf-cache:{model_id}"
        except OSError:
            config_model = LlamaConfig(**json.loads(bundled.read_text()))
            config_source = f"bundled:{bundled.name}"
    full_layers = config_model.num_hidden_layers
    config_model.num_hidden_layers = own.layers
    if getattr(config_model, "layer_types", None) is not None:
        config_model.layer_types = config_model.layer_types[: own.layers]
    model = AutoModelForCausalLM.from_config(
        config_model, torch_dtype=torch.bfloat16, attn_implementation=args.attn_implementation).eval()
    tokenizer = SimpleNamespace(vocab_size=model.config.vocab_size)

    ta = llama.get_transform_args(args, test.VECTOR_PIPELINE)
    ca = llama.get_compile_args(args)
    config = ta["config"]

    # 1. Upstream builds the causal decode graph + a prefilled, split cache.
    baseline, _, example = llama.build_decode(model, tokenizer, args, config, own.tokens)
    cache_slots = llama.max_cache_len(args, config)
    if cache_slots != own.cache_slots:
        raise RuntimeError(f"cache sized {cache_slots}, wanted {own.cache_slots}")

    # 2. Re-export with a RUNTIME tree mask and depth position ids
    #    (profile_standard_sd_tree_cost.TreeWrapper), copying the prefilled
    #    cache in.  No cache split on this graph (September setting).
    class TreeWrapper(TorchExportableModuleWithStaticCache):
        def forward(self, input_ids, cache_position, position_ids, attention_mask):
            for layer in self.static_cache.layers:
                layer.cumulative_length.copy_(cache_position[0])
            return self.model(input_ids=input_ids, position_ids=position_ids,
                              attention_mask=attention_mask, past_key_values=self.static_cache,
                              use_cache=True).logits

    prefix, tokens = own.context, own.tokens
    length = llama.residual_length(args)
    done = prefix // length * length
    wrapper = TreeWrapper(model)
    for i, layer in enumerate(wrapper.static_cache.layers):
        for name, buffer in (("key", layer.keys), ("value", layer.values)):
            buffer[:, :, :done].copy_(baseline.get_buffer(f"{name}_cache_{i}")[:, :, :done])
            if prefix - done:
                buffer[:, :, done:prefix].copy_(
                    baseline.get_buffer(f"{name}_cache_{i}_residual")[:, :, : prefix - done])
    parents = [(-1 if i == 0 else i - 1 if own.layout == "chain" else 0 if own.layout == "star"
                else (i - 1) // 2) for i in range(tokens)]
    depth, mask = [], torch.full((1, 1, tokens, cache_slots), torch.finfo(model.dtype).min, dtype=model.dtype)
    mask[..., :prefix] = 0
    for i, parent in enumerate(parents):
        depth.append(0 if parent < 0 else depth[parent] + 1)
        j = i
        while j >= 0:
            mask[:, :, i, prefix + j] = 0
            j = parents[j]
    kwargs = {**example, "position_ids": torch.tensor([[prefix + d for d in depth]]), "attention_mask": mask}
    with _disable_aten_to_metadata_assertions():
        graph = torch.export.export(wrapper, args=(), kwargs=kwargs, strict=True).module()
    ea, ek = (), kwargs
    del baseline

    # 3. Quantize (calibrate twice with the cache restored), lower, tile, report.
    common.rewrite_for_compiler(graph, model, tokens)
    quantizer = common.build_quantizer(qconfig, False, False)
    kv = llama.kv_cache_state(graph)
    graph = prepare_pt2e(graph, quantizer, ea, ek)
    for _ in range(2):
        llama.restore_kv_cache(graph, kv)
        graph(*ea, **ek)
    llama.restore_kv_cache(graph, kv)
    convert_pt2e(graph)
    transform(graph, ea, ek, **ta)
    flat, _ = tree_flatten((ea, ek))
    ShapeProp(graph).propagate(*map(fake_like, flat))
    tol = ca["runtime_tolerance"]
    tiler = build_interstellar_tiler(config, runtime_tolerance=DEFAULT_RUNTIME_TOLERANCE if tol is None else tol)
    bufferize_graph(graph, pipelined=config.double_buffered_l2, tiler=tiler)
    memory = plan_memory(graph, config)
    result = report(graph, config, output_dir=str(own.output), basename=f"N{tokens}", perfetto=own.perfetto)

    # 4. Layer extrapolation exactly as before: rest + full/probe x layer span.
    records = [r for r in result.records
               if any(f"layers_{i}_" in r.node_name + r.kernel for i in range(own.layers))]
    if not records:
        raise RuntimeError("No decoder-layer records")
    layer_cycles = max(r.end for r in records) - min(r.start for r in records)
    rest_cycles = result.total_latency - layer_cycles
    ms = lambda cycles: cycles / (config.frequency * 1e6)  # noqa: E731
    captured = hw.capture_schedule(result, config, own.output, keep_records=not own.no_records)
    summary = {
        "status": "complete", "kind": own.kind, "model": model_id, "config_source": config_source,
        "tokens": tokens, "precision": own.precision, "qconfig": qconfig, "layout": own.layout,
        "context": own.context, "cache_slots": cache_slots, "residual_length": length,
        "probe_layers": own.layers, "extrapolated_layers": full_layers,
        "latency_ms": ms(result.total_latency), "decoder_layer_ms": ms(layer_cycles), "rest_ms": ms(rest_cycles),
        "extrapolated_full_model_ms": ms(rest_cycles + full_layers / own.layers * layer_cycles),
        "extrapolation": "rest + (full/probe) x decoder-block span",
        "hardware": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(config).items()},
        "scratchpad_bytes": memory.scratchpad_bytes,
        "compiler_commit": hw.compiler_identity(own.compiler_root).get("commit"),
        **captured,
    }
    hw.write_json(own.output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    main()
