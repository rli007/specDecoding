"""Compile one EAGLE-3 drafter call (accepted-feature carry or sibling
frontier) on a chosen Voyager checkout.

Port of tools/profile_eagle3_cost.py to a parameterised compiler root and the
upstream CLI (``--num_hidden_layers 1`` replaces ``--compile_single_layer``;
``--matrix_vector_unit_width`` is passed explicitly).  Model: the official
EAGLE-3 Llama-3.1-8B adapter shapes (one decoder layer whose Q/K/V read a
2 x 4096 concat of normalised embedding + feature; fc 12288 -> 4096 on the
carry; 32000-token draft head; log-softmax included by default as in the
September 29 campaign).  Weights are seeded random; cost only.

* ``carry``:  ``--width`` accepted positions, causal among themselves
  (one call per round, width ~ accepted tokens + 1).
* ``frontier``: ``--width`` independent siblings at one depth
  (one call per tree depth, width = top-K).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import hw  # noqa: E402

hw.offline_env()


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--compiler-root", type=Path, required=True)
    p.add_argument("--mode", choices=("carry", "frontier"), required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--precision", choices=sorted(hw.PRECISIONS), default="nf4")
    p.add_argument("--qconfig", default=None)
    p.add_argument("--include-logsoftmax", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct", help="target this drafter serves (a label)")
    p.add_argument("--hidden", type=int, default=4096, help="hidden size shared by target and drafter")
    p.add_argument("--intermediate", type=int, default=14336, help="drafter MLP width")
    p.add_argument("--head-dim", type=int, default=None, help="attention head size (default hidden / 32)")
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--cache-slots", type=int, default=2048)
    p.add_argument("--draft-vocab", type=int, default=32000)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--perfetto", action="store_true")
    p.add_argument("--no-records", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    hw.add_hardware_args(p)
    return p.parse_args()


def main():
    own = parse()
    own.output.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    qconfig = own.qconfig or hw.PRECISIONS[own.precision][1]
    manifest = {
        "status": "running", "kind": "eagle3_" + own.mode, "mode": own.mode, "width": own.width,
        "precision": own.precision, "qconfig": qconfig, "context": own.context, "cache_slots": own.cache_slots,
        "include_logsoftmax": own.include_logsoftmax, "hardware": hw.hardware_dict(own),
        "compiler": hw.compiler_identity(own.compiler_root), "environment": hw.environment_note(),
        "weights": "seeded random, official EAGLE-3 8B adapter shapes; cost only",
        "simplifications": ["embeddings precomputed (gather DMA excluded)", "draft cache rebuilt per step excluded",
                            "target feature export excluded"],
    }
    hw.write_json(own.output / "manifest.json", manifest)
    try:
        summary = run(own, qconfig)
        manifest["status"] = "complete"
    except Exception as exc:
        manifest["status"] = "failed"
        manifest["error"] = repr(exc)
        raise
    finally:
        manifest["elapsed_seconds"] = time.monotonic() - started
        hw.write_json(own.output / "manifest.json", manifest)
    print("RESULT " + json.dumps(summary, default=str), flush=True)


def run(own, qconfig):
    test, llama = hw.load_compiler(own.compiler_root)
    import common  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from torch import nn  # noqa: PLC0415
    from torch.utils._pytree import tree_flatten  # noqa: PLC0415
    from transformers import LlamaConfig, StaticCache  # noqa: PLC0415
    from transformers.models.llama.modeling_llama import (  # noqa: PLC0415
        LlamaDecoderLayer, LlamaRMSNorm, LlamaRotaryEmbedding)
    from voyager_compiler import (DEFAULT_RUNTIME_TOLERANCE, ShapeProp, bufferize_graph,  # noqa: PLC0415
                                  build_interstellar_tiler, convert_pt2e, export_model, fake_like,
                                  plan_memory, prepare_pt2e, transform)
    from voyager_compiler.codegen import replace_rmsnorm_with_layer_norm  # noqa: PLC0415
    try:  # upstream renamed the softmax bf16 rewrite (af3f0cc)
        from voyager_compiler.codegen import remove_fp32_casts as remove_softmax_dtype_cast  # noqa: PLC0415
    except ImportError:
        from voyager_compiler.codegen import remove_softmax_dtype_cast  # noqa: PLC0415
    from voyager_compiler.codegen.reporting import report  # noqa: PLC0415

    torch.set_num_threads(own.threads)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)

    args = hw.parse_compiler_args(test, hw.hardware_argv(
        own, qconfig=qconfig, layers=1, context=own.context, output_dir=own.output))
    args.double_buffered_l2 = own.double_buffered_l2
    ta = llama.get_transform_args(args, test.VECTOR_PIPELINE)
    ca = llama.get_compile_args(args)
    accelerator = ca["config"]

    hidden, head_dim = own.hidden, own.head_dim or own.hidden // 32
    cfg = LlamaConfig(vocab_size=128256, hidden_size=hidden, intermediate_size=own.intermediate, num_hidden_layers=1,
                      num_attention_heads=32, num_key_value_heads=8, head_dim=head_dim, rms_norm_eps=1e-5,
                      rope_theta=500000.0)
    cfg._attn_implementation = "eager"

    class Eagle3Layer(nn.Module):
        """Official EAGLE-3 layer shape: two normalised H inputs feed Q/K/V."""

        def __init__(self, config):
            super().__init__()
            base = LlamaDecoderLayer(config, layer_idx=0)
            self.self_attn = base.self_attn
            self.self_attn.q_proj = nn.Linear(2 * config.hidden_size, config.num_attention_heads * head_dim, bias=False)
            kv = config.num_key_value_heads * head_dim
            self.self_attn.k_proj = nn.Linear(2 * config.hidden_size, kv, bias=False)
            self.self_attn.v_proj = nn.Linear(2 * config.hidden_size, kv, bias=False)
            self.mlp = base.mlp
            self.hidden_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.input_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.post_attention_layernorm = base.post_attention_layernorm

        def forward(self, input_embeds, hidden_states, attention_mask, position_embeddings,
                    past_key_values, cache_position):
            residual = hidden_states
            attention_input = torch.cat((self.input_norm(input_embeds), self.hidden_norm(hidden_states)), dim=-1)
            hidden_states = self.self_attn(attention_input, attention_mask=attention_mask,
                                           position_embeddings=position_embeddings,
                                           past_key_values=past_key_values, cache_position=cache_position)[0]
            hidden_states = residual + hidden_states
            residual = hidden_states
            return residual + self.mlp(self.post_attention_layernorm(hidden_states))

    layer = Eagle3Layer(cfg).to(torch.bfloat16).eval()
    rotary = LlamaRotaryEmbedding(config=cfg).to(torch.bfloat16).eval()
    cache = StaticCache(config=cfg, max_cache_len=own.cache_slots)
    n, prefix, slots = own.width, own.context, own.cache_slots
    neg = torch.finfo(torch.bfloat16).min
    # Warm the drafter cache with a causal prefix so the step reads real contents.
    initial = torch.randn(1, prefix, hidden, dtype=torch.bfloat16)
    initial_mask = torch.full((1, 1, prefix, slots), neg, dtype=torch.bfloat16)
    initial_mask[..., :prefix] = torch.triu(torch.full((prefix, prefix), neg, dtype=torch.bfloat16), 1)
    pos = torch.arange(prefix)
    layer(initial, initial, initial_mask, rotary(initial, pos[None]), cache, pos)

    mode, logsoftmax, draft_vocab = own.mode, own.include_logsoftmax, own.draft_vocab

    class Step(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer = layer
            self.fc = nn.Linear(3 * hidden, hidden, bias=False).to(torch.bfloat16)
            self.norm = LlamaRMSNorm(hidden, eps=1e-5).to(torch.bfloat16)
            self.head = nn.Linear(hidden, draft_vocab, bias=False).to(torch.bfloat16)
            self.rotary = rotary
            self.cache = cache
            for i, c in enumerate(cache.layers):
                self.register_buffer(f"key_cache_{i}", c.keys, persistent=False)
                self.register_buffer(f"value_cache_{i}", c.values, persistent=False)

        def forward(self, embeddings, features, attention_mask, position_ids, cache_position):
            for c in self.cache.layers:
                c.cumulative_length.copy_(cache_position[0])
            states = self.fc(features) if mode == "carry" else features
            states = self.layer(embeddings, states, attention_mask, self.rotary(embeddings, position_ids),
                                self.cache, cache_position)
            logits = self.head(self.norm(states[:, -1:] if mode == "carry" else states))
            return torch.log_softmax(logits, dim=-1) if logsoftmax else logits

    step = Step().eval()
    embeddings = torch.randn(1, n, hidden, dtype=torch.bfloat16)
    features = torch.randn(1, n, 3 * hidden if mode == "carry" else hidden, dtype=torch.bfloat16)
    mask = torch.full((1, 1, n, slots), neg, dtype=torch.bfloat16)
    mask[..., :prefix] = 0
    for i in range(n):
        mask[:, :, i, prefix:(prefix + i + 1) if mode == "carry" else prefix] = 0
        mask[:, :, i, prefix + i] = 0
    positions = (torch.arange(prefix, prefix + n) if mode == "carry" else torch.full((n,), prefix))[None]
    example = (embeddings, features, mask, positions, torch.arange(prefix, prefix + n))

    graph = export_model(step, example)
    remove_softmax_dtype_cast(graph)
    replace_rmsnorm_with_layer_norm(graph, layer.input_norm, (embeddings,))
    quantizer = common.build_quantizer(qconfig, False, False)
    graph = prepare_pt2e(graph, quantizer, example)
    for _ in range(2):
        graph(*example)
    convert_pt2e(graph)
    transform(graph, example, {}, **ta)
    flat, _ = tree_flatten((example, {}))
    ShapeProp(graph).propagate(*map(fake_like, flat))
    tol = ca["runtime_tolerance"]
    tiler = build_interstellar_tiler(accelerator, runtime_tolerance=DEFAULT_RUNTIME_TOLERANCE if tol is None else tol)
    bufferize_graph(graph, pipelined=accelerator.double_buffered_l2, tiler=tiler)
    memory = plan_memory(graph, accelerator)
    result = report(graph, accelerator, output_dir=str(own.output), basename=f"{mode}{n}", perfetto=own.perfetto)
    captured = hw.capture_schedule(result, accelerator, own.output, keep_records=not own.no_records)
    summary = {
        "status": "complete", "kind": "eagle3_" + mode, "model": own.model, "hidden": hidden, "intermediate": own.intermediate, "mode": mode, "width": n, "tokens": n,
        "precision": own.precision, "qconfig": qconfig, "context": prefix, "cache_slots": slots,
        "latency_ms": result.total_latency / (accelerator.frequency * 1e6),
        "extrapolated_full_model_ms": result.total_latency / (accelerator.frequency * 1e6),
        "extrapolation": "none (complete adapter compiled)",
        "hardware": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(accelerator).items()},
        "scratchpad_bytes": memory.scratchpad_bytes, "head_logsoftmax": logsoftmax,
        "compiler_commit": hw.compiler_identity(own.compiler_root).get("commit"),
        **captured,
    }
    hw.write_json(own.output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    main()
