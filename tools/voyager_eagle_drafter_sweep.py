#!/usr/bin/env python
"""Cost of one EAGLE-1 draft forward on Sphinx, swept over frontier width P.

A draft forward at width P is: fc(cat(token_embeds, features)) -> one
decoder layer against a prefilled KV cache -> lm_head over the P outputs.
The default tree's frontiers are widths {4, 8, 8, 3, 2}; a step also ingests
the ~tokens_per_step accepted pairs (width ~3). Sweeping P prices all of it.

The drafter is ONE decoder layer, so the multi-layer export bug
(VOYAGER_BUG_REPORT.md issue 1) does not apply — this makes EAGLE the first
method whose drafting cost is measured, not roofline-bounded.

Simplifications (disclosed):
- token embeddings are a precomputed input: the embedding lookup is a gather
  (DMA), not matmul work, and keeping aten.embedding out of the export avoids
  an untested quantizer path.
- lm_head weights are random at the right shape; values only steer
  calibration scales, cycles depend on shapes.
- `--head_weight_spec` quantizes the lm_head separately from the drafter body
  (the speculation path needs top-4 ranking, not exactness -> §6(b)): try
  'uint2,bs={bs},qs=group_wise_affine,ax=-1,scale=fp8_e5m3'.

Example (tiny no-download smoke):
    python tools/voyager_eagle_drafter_sweep.py --random_weights \
        --hidden_size 128 --vocab_size 512 --context_length 32 --widths 1

Real run (uses the published drafter config/weights):
    python tools/voyager_eagle_drafter_sweep.py --widths 1,2,3,4,8
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import torch
import torch.nn as nn
from transformers import LlamaConfig, StaticCache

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
from voyager_compiler.codegen import (
    remove_softmax_dtype_cast,
    replace_rmsnorm_with_layer_norm,
)
from voyager_compiler.codegen.reporting import report
from voyager_compiler.hardware_config import AcceleratorConfig

from decoders.eagle_speculative_decoder import (
    DEFAULT_EAGLE_DRAFTER,
    EagleDrafterModel,
    load_official_eagle_drafter,
)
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

DEFAULT_WIDTHS = "1,2,3,4,8"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drafter_path", default=DEFAULT_EAGLE_DRAFTER)
    parser.add_argument(
        "--random_weights",
        action="store_true",
        help="Skip the checkpoint download; cycles depend on shapes, not values.",
    )
    # Geometry overrides for the tiny smoke; defaults follow the checkpoint config.
    parser.add_argument("--hidden_size", type=int, default=None)
    parser.add_argument("--vocab_size", type=int, default=None)
    parser.add_argument("--context_length", type=int, default=512, help="Prefix pairs prefilled into the drafter cache.")
    parser.add_argument("--widths", default=DEFAULT_WIDTHS, help="Comma-separated frontier widths P.")
    parser.add_argument(
        "--enable_mixed_precision",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Sphinx nf4_6/int6 scheme on every Linear (drafter body + lm_head).",
    )
    parser.add_argument(
        "--head_weight_spec",
        default=None,
        help="Optional separate weight spec for lm_head only ({bs} filled from the PE column count).",
    )
    parser.add_argument("--output_dir", default=str(ROOT / "voyager_out" / "eagle_drafter"))
    parser.add_argument("--csv", default=None, help="Defaults to <output_dir>/drafter_sweep.csv")
    parser.add_argument("--voyager_root", default=str(DEFAULT_VOYAGER_ROOT))
    parser.add_argument("--calibration_runs", type=int, default=2)
    parser.add_argument("--dump_tensors", action="store_true")
    add_quantization_args(parser)
    add_compile_args(parser)
    add_sphinx_defaults(parser)
    return parser.parse_args()


def build_drafter(args) -> tuple[EagleDrafterModel, LlamaConfig]:
    if args.random_weights:
        config = LlamaConfig(
            vocab_size=args.vocab_size or 32000,
            hidden_size=args.hidden_size or 4096,
            intermediate_size=(args.hidden_size or 4096) * 2,
            num_hidden_layers=1,
            num_attention_heads=max((args.hidden_size or 4096) // 128, 1),
            num_key_value_heads=max((args.hidden_size or 4096) // 128, 1),
        )
        torch.manual_seed(0)
        drafter = EagleDrafterModel(config).to(torch.float16).eval()
    else:
        drafter = load_official_eagle_drafter(args.drafter_path, device="cpu", dtype=torch.float16)
        config = drafter.config
    return drafter, config


def main() -> None:
    args = parse_args()
    torch.manual_seed(0)
    torch.set_grad_enabled(False)

    widths = sorted({int(part) for part in args.widths.split(",") if part.strip()})
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = Path(args.csv) if args.csv else output_dir / "drafter_sweep.csv"
    config = AcceleratorConfig.from_args(args)
    provenance_workload = {
        "kind": "eagle1_drafter_sweep",
        "widths": widths,
        "output_csv": str(csv_path.resolve()),
    }
    write_run_provenance(
        output_dir,
        args,
        voyager_root=args.voyager_root,
        status="running",
        workload=provenance_workload,
    )

    drafter, drafter_config = build_drafter(args)
    hidden = drafter_config.hidden_size
    vocab = args.vocab_size or drafter_config.vocab_size
    lm_head = nn.Linear(hidden, vocab, bias=False).to(torch.float16).eval()
    set_qconfig = load_set_qconfig(args.voyager_root) if args.enable_mixed_precision else None

    print(f"widths: {widths}")
    print(f"drafter: hidden={hidden} vocab={vocab} context={args.context_length}")
    print(
        f"config: pe={config.pe_array_size} freq={config.frequency}GHz "
        f"bw={config.dram_bandwidth}GB/s scratchpad={config.scratchpad_size}B"
    )

    # One fixed cache length for every P (context + 128 headroom, lane-rounded),
    # mirroring the milestone-1 convention.
    block = config.vector_lanes
    max_cache_len = -(-(args.context_length + 128) // block) * block

    past_key_values = StaticCache(
        config=drafter_config,
        max_batch_size=1,
        max_cache_len=max_cache_len,
        dtype=torch.float16,
    )

    # Prefill the drafter cache over the prefix pairs (values are random —
    # calibration-only effect; the cache's SHAPE is what matters).
    prefix = args.context_length
    prefill_embeds = torch.randn(1, prefix, hidden, dtype=torch.float16)
    prefill_feats = torch.randn(1, prefix, hidden, dtype=torch.float16)
    causal = torch.full((1, 1, prefix, max_cache_len), torch.finfo(torch.float16).min, dtype=torch.float16)
    causal[..., :prefix].tril_(0)
    positions = torch.arange(prefix)
    hidden_in = drafter.fc(torch.cat([prefill_embeds, prefill_feats], dim=-1))
    position_embeddings = drafter.rotary_emb(hidden_in, positions.unsqueeze(0))
    drafter.layer(
        hidden_in,
        attention_mask=causal,
        position_embeddings=position_embeddings,
        past_key_values=past_key_values,
        use_cache=True,
        cache_position=positions,
    )
    pristine = [
        (layer.keys.detach().clone(), layer.values.detach().clone(), layer.cumulative_length.detach().clone())
        for layer in past_key_values.layers
    ]

    def restore_cache_state() -> None:
        for layer, (keys, values, cumulative) in zip(past_key_values.layers, pristine):
            layer.keys.copy_(keys)
            layer.values.copy_(values)
            layer.cumulative_length.copy_(cumulative)

    rows: list[dict] = []
    for width in widths:
        print(f"\n=== P={width} ===", flush=True)
        restore_cache_state()

        token_embeds = torch.randn(1, width, hidden, dtype=torch.float16)
        features = torch.randn(1, width, hidden, dtype=torch.float16)
        cache_position = torch.arange(prefix, prefix + width)
        # Frontier nodes share a depth: prefix visible, tree structure in the
        # mask values only — cost-equivalent to any mask of the same shape.
        mask = torch.full((1, 1, width, max_cache_len), torch.finfo(torch.float16).min, dtype=torch.float16)
        mask[..., :prefix] = 0.0
        for row in range(width):
            mask[..., row, prefix + row] = 0.0
        position_ids = torch.full((1, width), prefix, dtype=torch.long)
        pos_embeds = drafter.rotary_emb(features, position_ids)
        example_args = (token_embeds, features, mask, pos_embeds, cache_position)

        class DraftStepWrapper(nn.Module):
            """fc -> decoder layer (cached attention) -> lm_head at width P."""

            def __init__(self) -> None:
                super().__init__()
                self.fc = drafter.fc
                self.layer = drafter.layer
                self.lm_head = lm_head
                self.static_cache = past_key_values
                for i in range(len(self.static_cache.layers)):
                    self.register_buffer(f"key_cache_{i}", self.static_cache.layers[i].keys, persistent=False)
                    self.register_buffer(f"value_cache_{i}", self.static_cache.layers[i].values, persistent=False)

            def forward(self, token_embeds, features, attention_mask, position_embeddings, cache_position=None):
                hidden_states = self.fc(torch.cat([token_embeds, features], dim=-1))
                hidden_states = self.layer(
                    hidden_states,
                    attention_mask=attention_mask,
                    position_embeddings=position_embeddings,
                    past_key_values=self.static_cache,
                    cache_position=cache_position,
                )[0]
                return self.lm_head(hidden_states)

        gm = export_model(DraftStepWrapper(), example_args)
        remove_softmax_dtype_cast(gm)
        replace_rmsnorm_with_layer_norm(
            gm,
            drafter.layer.post_attention_layernorm,
            (torch.randn(1, width, hidden, dtype=torch.float16),),
        )

        quantizer = get_default_quantizer(
            input_activation=args.activation,
            output_activation=args.output_activation,
            weight=args.weight,
            bias=args.bias,
            force_scale_power_of_two=args.force_scale_power_of_two,
        )
        if args.enable_mixed_precision:
            bs = args.pe_array_size[1]
            qconfig = {
                torch.nn.Linear: [
                    f"int6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3",
                    f"nf4_6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3",
                ],
            }
            if args.head_weight_spec:
                qconfig[(r"lm_head", torch.ops.aten.linear.default, 0)] = [
                    f"int6,qs=microscaling,bs={bs},ax=-1,scale=fp8_e5m3",
                    args.head_weight_spec.format(bs=bs),
                ]
            set_qconfig(quantizer, qconfig)
            fp8_qspec = QuantizationSpec.from_str("fp8_e4m3,qs=per_tensor_symmetric,qmax=240")
            fp8_qconfig = QuantizationConfig(fp8_qspec, None, None, None)
            quantizer.set_object_type(torch.ops.aten.softmax.int, fp8_qconfig)
            quantizer.set_object_type(torch.ops.aten.layer_norm.default, fp8_qconfig)

        gm = prepare_pt2e(gm, quantizer, example_args)
        for _ in range(args.calibration_runs):
            restore_cache_state()
            gm(*example_args)
        convert_pt2e(gm, args.bias)

        restore_cache_state()
        flatten_args, _ = tree_flatten(example_args)
        ShapeProp(gm).propagate(*flatten_args)

        transform(gm, example_args, **sphinx_transform_args(args, build_vector_pipeline()))
        voyager_compile(
            gm,
            example_args,
            config=config,
            output_dir=str(output_dir),
            output_file=f"eagle_draft_P{width}",
            dump_tensors=args.dump_tensors,
            runtime_tolerance=args.runtime_tolerance,
        )
        stamped = stamp_unplaced_constants_as_dram(gm)
        if stamped:
            print(f"stamped {stamped} folded constant(s) as DRAM for reporting")
        result = report(gm, config, output_dir=str(output_dir), basename=f"eagle_draft_P{width}")
        rows.append(schedule_row(f"eagle_draft_P{width}", width, result, config))
        print(f"P={width}: {rows[-1]['cycles']:,} cycles ({rows[-1]['ms']:.3f} ms)")
        write_csv(csv_path, rows)
        write_run_provenance(
            output_dir,
            args,
            voyager_root=args.voyager_root,
            status="running",
            workload={**provenance_workload, "completed_widths": [row["size"] for row in rows]},
        )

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
        workload={**provenance_workload, "completed_widths": [row["size"] for row in rows]},
    )


if __name__ == "__main__":
    main()
