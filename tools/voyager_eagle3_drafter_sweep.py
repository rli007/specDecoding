#!/usr/bin/env python
"""Compile the two EAGLE-3 drafter forwards used by one speculative step.

EAGLE-3 has two distinct incremental paths:

* ``carry`` ingests the newly accepted target features (three target layers
  concatenated), applies ``fc(3H -> H)``, updates the drafter KV cache, and
  evaluates the 32K draft head only at the final position.
* ``frontier`` expands ten candidates at a time from existing drafter hidden
  states.  It skips ``fc`` and evaluates the draft head at all ten positions.

The official depth-5 configuration performs five P=10 frontier forwards per
speculative step.  This script prices carry widths P=1..7 and frontier P=10.
Weights are random but all tensor shapes match
``yuhuili/EAGLE3-LLaMA3.1-Instruct-8B``; Voyager cycle estimates depend on
those shapes, not trained values.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch
import torch.nn as nn
from transformers import LlamaConfig, StaticCache
from transformers.models.llama.modeling_llama import (
    LlamaDecoderLayer,
    LlamaRMSNorm,
    LlamaRotaryEmbedding,
)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from torch.utils._pytree import tree_flatten

from voyager_compiler import (
    QuantizationConfig,
    QuantizationSpec,
    ShapeProp,
    add_compile_args,
    add_quantization_args,
    convert_pt2e,
    export_model,
    get_default_quantizer,
    prepare_pt2e,
    transform,
)
from voyager_compiler import compile as voyager_compile
from voyager_compiler.codegen import remove_softmax_dtype_cast, replace_rmsnorm_with_layer_norm
from voyager_compiler.codegen.reporting import report
from voyager_compiler.hardware_config import AcceleratorConfig

from tools.voyager_common import (
    DEFAULT_VOYAGER_ROOT,
    add_sphinx_defaults,
    build_vector_pipeline,
    load_set_qconfig,
    print_rows,
    schedule_row,
    sphinx_transform_args,
    stamp_unplaced_constants_as_dram,
    write_csv,
    write_run_provenance,
)


class Eagle3Layer(nn.Module):
    """Official EAGLE-3 layer shape: two normalized H inputs feed Q/K/V."""

    def __init__(self, config: LlamaConfig) -> None:
        super().__init__()
        base = LlamaDecoderLayer(config, layer_idx=0)
        self.self_attn = base.self_attn
        self.self_attn.q_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        kv_size = config.num_key_value_heads * (config.hidden_size // config.num_attention_heads)
        self.self_attn.k_proj = nn.Linear(2 * config.hidden_size, kv_size, bias=False)
        self.self_attn.v_proj = nn.Linear(2 * config.hidden_size, kv_size, bias=False)
        self.mlp = base.mlp
        self.hidden_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = base.post_attention_layernorm

    def forward(
        self,
        input_embeds,
        hidden_states,
        attention_mask,
        position_embeddings,
        past_key_values,
        cache_position,
    ):
        residual = hidden_states
        attention_input = torch.cat(
            (self.input_norm(input_embeds), self.hidden_norm(hidden_states)), dim=-1
        )
        hidden_states = self.self_attn(
            attention_input,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            past_key_values=past_key_values,
            cache_position=cache_position,
        )[0]
        hidden_states = residual + hidden_states
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return residual + hidden_states


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context_length", type=int, default=512)
    parser.add_argument("--carry_widths", default="1,2,3,4,5,6,7")
    parser.add_argument("--frontier_width", type=int, default=10)
    parser.add_argument("--hidden_size", type=int, default=4096)
    parser.add_argument("--intermediate_size", type=int, default=14336)
    parser.add_argument("--num_attention_heads", type=int, default=32)
    parser.add_argument("--num_key_value_heads", type=int, default=8)
    parser.add_argument("--target_vocab_size", type=int, default=128256)
    parser.add_argument("--draft_vocab_size", type=int, default=32000)
    parser.add_argument(
        "--enable_mixed_precision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use the Sphinx nf4_6/int6 Linear scheme; disable for BF16/FP16.",
    )
    parser.add_argument("--output_dir", default=str(ROOT / "voyager_out/eagle3_drafter"))
    parser.add_argument("--csv", default=None)
    parser.add_argument("--voyager_root", default=str(DEFAULT_VOYAGER_ROOT))
    parser.add_argument("--calibration_runs", type=int, default=2)
    parser.add_argument("--dump_tensors", action="store_true")
    add_quantization_args(parser)
    add_compile_args(parser)
    add_sphinx_defaults(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv) if args.csv else output_dir / "drafter_sweep.csv"
    accelerator = AcceleratorConfig.from_args(args)
    carry_widths = sorted({int(value) for value in args.carry_widths.split(",") if value.strip()})
    jobs = [("carry", width) for width in carry_widths] + [("frontier", args.frontier_width)]
    provenance_workload = {
        "kind": "eagle3_drafter_sweep",
        "jobs": [{"mode": mode, "width": width} for mode, width in jobs],
        "output_csv": str(csv_path.resolve()),
    }
    write_run_provenance(
        output_dir,
        args,
        voyager_root=args.voyager_root,
        status="running",
        workload=provenance_workload,
    )

    config = LlamaConfig(
        vocab_size=args.target_vocab_size,
        hidden_size=args.hidden_size,
        intermediate_size=args.intermediate_size,
        num_hidden_layers=1,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_key_value_heads,
        hidden_act="silu",
        rms_norm_eps=1e-5,
        rope_theta=500000.0,
        attention_bias=False,
        mlp_bias=False,
    )
    layer = Eagle3Layer(config).to(torch.float16).eval()
    fc = nn.Linear(3 * args.hidden_size, args.hidden_size, bias=False).to(torch.float16).eval()
    norm = LlamaRMSNorm(args.hidden_size, eps=config.rms_norm_eps).to(torch.float16).eval()
    lm_head = nn.Linear(args.hidden_size, args.draft_vocab_size, bias=False).to(torch.float16).eval()
    rotary = LlamaRotaryEmbedding(config=config).to(torch.float16).eval()
    set_qconfig = load_set_qconfig(args.voyager_root) if args.enable_mixed_precision else None

    block = accelerator.vector_lanes
    max_cache_len = -(-(args.context_length + 128) // block) * block
    static_cache = StaticCache(
        config=config,
        max_batch_size=1,
        max_cache_len=max_cache_len,
        dtype=torch.float16,
    )

    prefix = args.context_length
    prefix_input = torch.randn(1, prefix, args.hidden_size, dtype=torch.float16)
    prefix_hidden = torch.randn(1, prefix, args.hidden_size, dtype=torch.float16)
    prefix_positions = torch.arange(prefix)
    prefix_mask = torch.full(
        (1, 1, prefix, max_cache_len), torch.finfo(torch.float16).min, dtype=torch.float16
    )
    prefix_mask[..., :prefix].tril_(0)
    layer(
        prefix_input,
        prefix_hidden,
        prefix_mask,
        rotary(prefix_hidden, prefix_positions.unsqueeze(0)),
        static_cache,
        prefix_positions,
    )
    pristine = [
        (cache_layer.keys.detach().clone(), cache_layer.values.detach().clone(), cache_layer.cumulative_length.detach().clone())
        for cache_layer in static_cache.layers
    ]

    def restore_cache() -> None:
        for cache_layer, (keys, values, cumulative) in zip(static_cache.layers, pristine):
            cache_layer.keys.copy_(keys)
            cache_layer.values.copy_(values)
            cache_layer.cumulative_length.copy_(cumulative)

    rows: list[dict] = []
    for mode, width in jobs:
        print(f"\n=== {mode} P={width} ===", flush=True)
        restore_cache()
        input_embeds = torch.randn(1, width, args.hidden_size, dtype=torch.float16)
        feature_size = 3 * args.hidden_size if mode == "carry" else args.hidden_size
        features = torch.randn(1, width, feature_size, dtype=torch.float16)
        positions = torch.arange(prefix, prefix + width)
        mask = torch.full(
            (1, 1, width, max_cache_len), torch.finfo(torch.float16).min, dtype=torch.float16
        )
        mask[..., :prefix] = 0.0
        for row_index in range(width):
            mask[..., row_index, prefix + row_index] = 0.0
        position_ids = torch.full((1, width), prefix, dtype=torch.long)
        position_embeddings = rotary(input_embeds, position_ids)
        example_args = (input_embeds, features, mask, position_embeddings, positions)

        class DraftStep(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.fc = fc
                self.layer = layer
                self.norm = norm
                self.lm_head = lm_head
                self.static_cache = static_cache
                for index, cache_layer in enumerate(self.static_cache.layers):
                    self.register_buffer(f"key_cache_{index}", cache_layer.keys, persistent=False)
                    self.register_buffer(f"value_cache_{index}", cache_layer.values, persistent=False)

            def forward(self, input_embeds, features, attention_mask, position_embeddings, cache_position):
                hidden_states = self.fc(features) if mode == "carry" else features
                hidden_states = self.layer(
                    input_embeds,
                    hidden_states,
                    attention_mask,
                    position_embeddings,
                    self.static_cache,
                    cache_position,
                )
                if mode == "carry":
                    hidden_states = hidden_states[:, -1:]
                return self.lm_head(self.norm(hidden_states))

        gm = export_model(DraftStep(), example_args)
        remove_softmax_dtype_cast(gm)
        norm_width = 1 if mode == "carry" else width
        replace_rmsnorm_with_layer_norm(gm, layer.input_norm, (torch.randn(1, width, args.hidden_size, dtype=torch.float16),))
        replace_rmsnorm_with_layer_norm(gm, layer.hidden_norm, (torch.randn(1, width, args.hidden_size, dtype=torch.float16),))
        replace_rmsnorm_with_layer_norm(gm, layer.post_attention_layernorm, (torch.randn(1, width, args.hidden_size, dtype=torch.float16),))
        replace_rmsnorm_with_layer_norm(gm, norm, (torch.randn(1, norm_width, args.hidden_size, dtype=torch.float16),))

        quantizer = get_default_quantizer(
            input_activation=args.activation,
            output_activation=args.output_activation,
            weight=args.weight,
            bias=args.bias,
            force_scale_power_of_two=args.force_scale_power_of_two,
        )
        if args.enable_mixed_precision:
            bs = args.pe_array_size[1]
            set_qconfig(
                quantizer,
                {
                    torch.nn.Linear: [
                        f"int6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3",
                        f"nf4_6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3",
                    ]
                },
            )
            fp8_qspec = QuantizationSpec.from_str("fp8_e4m3,qs=per_tensor_symmetric,qmax=240")
            fp8_qconfig = QuantizationConfig(fp8_qspec, None, None, None)
            quantizer.set_object_type(torch.ops.aten.softmax.int, fp8_qconfig)
            quantizer.set_object_type(torch.ops.aten.layer_norm.default, fp8_qconfig)

        gm = prepare_pt2e(gm, quantizer, example_args)
        for _ in range(args.calibration_runs):
            restore_cache()
            gm(*example_args)
        convert_pt2e(gm, args.bias)
        restore_cache()
        flat_args, _ = tree_flatten(example_args)
        ShapeProp(gm).propagate(*flat_args)
        transform(gm, example_args, **sphinx_transform_args(args, build_vector_pipeline()))
        label = f"eagle3_{mode}_P{width}"
        voyager_compile(
            gm,
            example_args,
            config=accelerator,
            output_dir=str(output_dir),
            output_file=label,
            dump_tensors=args.dump_tensors,
            runtime_tolerance=args.runtime_tolerance,
        )
        stamp_unplaced_constants_as_dram(gm)
        result = report(gm, accelerator, output_dir=str(output_dir), basename=label)
        row = schedule_row(label, width, result, accelerator)
        row["mode"] = mode
        rows.append(row)
        write_csv(csv_path, rows)
        write_run_provenance(
            output_dir,
            args,
            voyager_root=args.voyager_root,
            status="running",
            workload={
                **provenance_workload,
                "completed_jobs": [
                    {"mode": row["mode"], "width": row["size"]} for row in rows
                ],
            },
        )
        print(f"{label}: {row['cycles']:,} cycles ({row['ms']:.6f} ms)", flush=True)
        del gm
        gc.collect()

    print()
    print_rows(rows)
    write_csv(csv_path, rows)
    write_run_provenance(
        output_dir,
        args,
        voyager_root=args.voyager_root,
        status="complete",
        workload={
            **provenance_workload,
            "completed_jobs": [
                {"mode": row["mode"], "width": row["size"]} for row in rows
            ],
        },
    )


if __name__ == "__main__":
    main()
