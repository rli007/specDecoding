"""Compile one steady-state DFlash drafter call on a chosen Voyager checkout.

Model: the official `z-lab/LLaMA3.1-8B-Instruct-DFlash-UltraChat` shapes
(config @ d3af30d): fc 5x4096 -> 4096 + RMSNorm over the newly accepted
target features, five Qwen3-style layers (hidden 4096, MLP 12288, 32 query /
8 KV heads, head_dim 128, per-head q/k RMSNorm), final RMSNorm, and the
TARGET's 128,256-token lm_head, which DFlash borrows. Weights are seeded random;
the output is cost only. The whole drafter is compiled, with no layer extrapolation.

One call, as in the official `spec_generate` with a persistent draft cache:
* ``--carry`` rows of new target features (the previous round's appended
  tokens) go through fc and become K/V only (no query, no MLP);
* ``--block`` rows (pending root + masked slots) are the queries; they run
  q/k/v, attention over the cached context + carry + the whole block
  (non-causal), o_proj and the MLP;
* lm_head (+ log-softmax by default, for top-k tree building) on block-1 rows.
Context K/V and block K/V are projected by one linear over the concatenated
rows; the official code calls k_proj/v_proj twice, which is mathematically
the same but streams those weights twice.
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
    p.add_argument("--block", type=int, default=13, help="root + masked slots (E43/replay horizon 12 -> 13)")
    p.add_argument("--carry", type=int, default=5, help="new context rows (appended tokens of the last round)")
    p.add_argument("--precision", choices=sorted(hw.PRECISIONS), default="nf4")
    p.add_argument("--qconfig", default=None)
    p.add_argument("--include-logsoftmax", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--draft-vocab", type=int, default=128256,
                   help="rows of the borrowed target lm_head used for drafting (FR-Spec style frequent-token "
                        "subset, e.g. 32768); verification keeps the full vocabulary")
    p.add_argument("--model", default="meta-llama/Llama-3.1-8B-Instruct", help="target this drafter serves (a label)")
    p.add_argument("--hidden", type=int, default=4096, help="hidden size shared by target and drafter")
    p.add_argument("--intermediate", type=int, default=12288, help="drafter MLP width")
    p.add_argument("--context", type=int, default=1024)
    p.add_argument("--cache-slots", type=int, default=2048)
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
        "status": "running", "kind": "dflash_block", "block": own.block, "carry": own.carry,
        "precision": own.precision, "qconfig": qconfig, "context": own.context, "cache_slots": own.cache_slots,
        "include_logsoftmax": own.include_logsoftmax, "draft_vocab": own.draft_vocab,
        "hardware": hw.hardware_dict(own),
        "compiler": hw.compiler_identity(own.compiler_root), "environment": hw.environment_note(),
        "weights": "seeded random, official DFlash Llama-3.1-8B drafter shapes (config d3af30d); cost only",
        "simplifications": ["noise embeddings precomputed (gather DMA excluded)",
                            "target feature export excluded", "draft-cache crop of block rows not modelled",
                            "context and block K/V projected in one linear (official: two calls)"],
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
        LlamaMLP, LlamaRMSNorm, LlamaRotaryEmbedding, eager_attention_forward, rotate_half)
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

    layers_n, hidden, heads, kv_heads, head_dim = 5, own.hidden, 32, 8, 128
    cfg = LlamaConfig(vocab_size=own.draft_vocab, hidden_size=hidden, intermediate_size=own.intermediate, num_hidden_layers=layers_n,
                      num_attention_heads=heads, num_key_value_heads=kv_heads, head_dim=head_dim,
                      rms_norm_eps=1e-6, rope_theta=1000000.0)
    cfg._attn_implementation = "eager"
    block, carry, prefix, slots = own.block, own.carry, own.context, own.cache_slots

    class DFlashLayer(nn.Module):
        """Qwen3DFlashDecoderLayer: block queries; K/V over [context carry ; block]."""

        def __init__(self, idx):
            super().__init__()
            self.idx = idx
            self.num_key_value_groups = heads // kv_heads
            self.q_proj = nn.Linear(hidden, heads * head_dim, bias=False)
            self.k_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
            self.v_proj = nn.Linear(hidden, kv_heads * head_dim, bias=False)
            self.o_proj = nn.Linear(heads * head_dim, hidden, bias=False)
            self.q_norm = LlamaRMSNorm(head_dim, eps=1e-6)
            self.k_norm = LlamaRMSNorm(head_dim, eps=1e-6)
            self.input_layernorm = LlamaRMSNorm(hidden, eps=1e-6)
            self.post_attention_layernorm = LlamaRMSNorm(hidden, eps=1e-6)
            self.mlp = LlamaMLP(cfg)

        def forward(self, hidden_states, context, attention_mask, cos, sin, cache, cache_position):
            residual = hidden_states
            x = self.input_layernorm(hidden_states)
            q = self.q_norm(self.q_proj(x).view(1, block, heads, head_dim)).transpose(1, 2)
            rows = torch.cat((context, x), dim=1)
            k = self.k_norm(self.k_proj(rows).view(1, carry + block, kv_heads, head_dim)).transpose(1, 2)
            v = self.v_proj(rows).view(1, carry + block, kv_heads, head_dim).transpose(1, 2)
            c, s = cos.unsqueeze(1), sin.unsqueeze(1)
            q = q * c[..., -block:, :] + rotate_half(q) * s[..., -block:, :]
            k = k * c + rotate_half(k) * s
            k, v = cache.update(k, v, self.idx, {"cache_position": cache_position})
            attn = eager_attention_forward(self, q, k, v, attention_mask, scaling=head_dim ** -0.5)[0]
            hidden_states = residual + self.o_proj(attn.reshape(1, block, heads * head_dim))
            return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))

    layers = nn.ModuleList(DFlashLayer(i) for i in range(layers_n)).to(torch.bfloat16).eval()
    rotary = LlamaRotaryEmbedding(config=cfg).to(torch.bfloat16).eval()
    cache = StaticCache(config=cfg, max_cache_len=slots)
    # Warm the draft cache with `prefix` context positions so the step reads real contents.
    for i in range(layers_n):
        cache.update(torch.randn(1, kv_heads, prefix, head_dim, dtype=torch.bfloat16),
                     torch.randn(1, kv_heads, prefix, head_dim, dtype=torch.bfloat16),
                     i, {"cache_position": torch.arange(prefix)})
    logsoftmax = own.include_logsoftmax

    class Step(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(5 * hidden, hidden, bias=False).to(torch.bfloat16)
            self.hidden_norm = LlamaRMSNorm(hidden, eps=1e-6).to(torch.bfloat16)
            self.layers = layers
            self.norm = LlamaRMSNorm(hidden, eps=1e-6).to(torch.bfloat16)
            self.lm_head = nn.Linear(hidden, cfg.vocab_size, bias=False).to(torch.bfloat16)
            self.rotary = rotary
            self.cache = cache
            for i, c in enumerate(cache.layers):
                self.register_buffer(f"key_cache_{i}", c.keys, persistent=False)
                self.register_buffer(f"value_cache_{i}", c.values, persistent=False)

        def forward(self, noise_embedding, features, attention_mask, position_ids, cache_position):
            for c in self.cache.layers:
                c.cumulative_length.copy_(cache_position[0])
            context = self.hidden_norm(self.fc(features))
            cos, sin = self.rotary(noise_embedding, position_ids)
            h = noise_embedding
            for layer in self.layers:
                h = layer(h, context, attention_mask, cos, sin, self.cache, cache_position)
            logits = self.lm_head(self.norm(h[:, 1:]))
            return torch.log_softmax(logits, dim=-1) if logsoftmax else logits

    step = Step().eval()
    noise = torch.randn(1, block, hidden, dtype=torch.bfloat16)
    features = torch.randn(1, carry, 5 * hidden, dtype=torch.bfloat16)
    neg = torch.finfo(torch.bfloat16).min
    mask = torch.full((1, 1, block, slots), neg, dtype=torch.bfloat16)
    mask[..., : prefix + carry + block] = 0   # all context + carry + whole block (non-causal)
    positions = torch.arange(prefix, prefix + carry + block)
    example = (noise, features, mask, positions[None], positions)

    graph = export_model(step, example)
    remove_softmax_dtype_cast(graph)
    replace_rmsnorm_with_layer_norm(graph, layers[0].input_layernorm, (noise,))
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
    result = report(graph, accelerator, output_dir=str(own.output), basename=f"block{block}_carry{carry}",
                    perfetto=own.perfetto)
    captured = hw.capture_schedule(result, accelerator, own.output, keep_records=not own.no_records)
    ms = lambda cycles: cycles / (accelerator.frequency * 1e6)  # noqa: E731
    head = [r for r in result.records if "lm_head" in r.node_name + r.kernel]
    summary = {
        "status": "complete", "kind": "dflash_block", "model": own.model, "hidden": hidden, "intermediate": own.intermediate, "block": block, "carry": carry,
        "head_rows": block - 1, "draft_vocab": own.draft_vocab, "precision": own.precision, "qconfig": qconfig, "context": prefix,
        "cache_slots": slots, "latency_ms": ms(result.total_latency),
        "lm_head_span_ms": ms(max(r.end for r in head) - min(r.start for r in head)) if head else None,
        "extrapolation": "none (complete drafter compiled)",
        "hardware": {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(accelerator).items()},
        "scratchpad_bytes": memory.scratchpad_bytes, "head_logsoftmax": logsoftmax,
        "compiler_commit": hw.compiler_identity(own.compiler_root).get("commit"),
        **captured,
    }
    hw.write_json(own.output / "summary.json", summary)
    return summary


if __name__ == "__main__":
    main()
