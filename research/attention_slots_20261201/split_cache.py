#!/usr/bin/env python3
"""Compile the target on the compiler's own split-cache graph (card H16, question 4).  One at a time, one thread.

Every price in CLAIMS.md comes from research/fig2_sphinx_calibrated_20261103/profile_target.py, which re-exports
the decode step as a tree graph over a FLAT 2,048-slot BF16 cache ("No cache split on this graph (September
setting)").  On that graph the quantizer re-encodes the whole value cache on every pass.  The compiler's own
decode and verification graph (`build_decode` in scratch/voyager-compiler-main/test/utils/models/llama.py)
splits each cache into completed chunks, stored quantized when a chunk fills, and a full-precision residual
for the chunk being filled.

This script compiles that split graph with everything else as in profile_target.py: Llama-3.1-8B-Instruct
shapes with seeded random weights, one layer scaled to 32, NF4 (`mxlut4_int6_e5m3_attn_head_int6`), 32 GB/s,
64x64 array, 1,024-token prefix, 2,048 cache slots, residual window 256, the same quantizer builder (with its
decode flag on, so the residual half stays unquantized as the compiler intends) and the same graph rewrites.
The split graph is causal (a chain), which profile_target.py's own `--layout chain` control shows prices the
same as a tree.

    OMP_NUM_THREADS=1 python research/attention_slots_20261201/split_cache.py          # 1, 24 and 64 rows
    OMP_NUM_THREADS=1 python research/attention_slots_20261201/split_cache.py --summary
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FIG2 = ROOT/'research/fig2_sphinx_calibrated_20261103'
sys.path.insert(0, str(FIG2))
import hw  # noqa: E402
import profile_target as pt  # noqa: E402

ROWS = (1, 24, 64)


def folder(rows):
    return HERE/'runs'/f'target_nf4_n{rows}_s2048_split'


def own_args(rows):
    argv = ['profile_target.py', '--compiler-root', str(ROOT/'scratch/voyager-compiler-main'), '--threads', '1', '--output', str(folder(rows)),
            '--kind', 'target', '--tokens', str(rows), '--precision', 'nf4', '--bandwidth', '32.0', '--layers', '1',
            '--extra-compiler-flag=--residual_length=256', '--cache-slots', '2048']
    saved = sys.argv
    sys.argv = argv
    try:
        return pt.parse()
    finally:
        sys.argv = saved


def compile_split(own):
    """profile_target.run with step 2 (the flat tree re-export) removed: the split graph is compiled as built."""
    qconfig = own.qconfig or hw.PRECISIONS[own.precision][0]
    model_id, bundled = pt.MODELS[own.kind]
    test, llama = hw.load_compiler(own.compiler_root)
    import common  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from torch.utils._pytree import tree_flatten  # noqa: PLC0415
    from transformers import AutoConfig, AutoModelForCausalLM, LlamaConfig  # noqa: PLC0415
    from voyager_compiler import (DEFAULT_RUNTIME_TOLERANCE, ShapeProp, bufferize_graph,  # noqa: PLC0415
                                  build_interstellar_tiler, convert_pt2e, fake_like, plan_memory,
                                  prepare_pt2e, transform)
    from voyager_compiler.codegen.reporting import report  # noqa: PLC0415

    torch.set_num_threads(own.threads)
    torch.manual_seed(0)
    torch.set_grad_enabled(False)
    llama._prompt_ids = lambda tokenizer, length: (
        torch.arange(length).remainder(tokenizer.vocab_size - 3).add(3).unsqueeze(0))
    llama.DECODE_MAX_GEN = own.cache_slots - own.context
    args = hw.parse_compiler_args(test, hw.hardware_argv(
        own, qconfig=qconfig, layers=own.layers, context=own.context, output_dir=own.output))
    args.double_buffered_l2 = own.double_buffered_l2
    try:
        config_model = AutoConfig.from_pretrained(model_id)
        config_source = f'hf-cache:{model_id}'
    except OSError:
        config_model = LlamaConfig(**json.loads(bundled.read_text()))
        config_source = f'bundled:{bundled.name}'
    full_layers = config_model.num_hidden_layers
    config_model.num_hidden_layers = own.layers
    model = AutoModelForCausalLM.from_config(
        config_model, torch_dtype=torch.bfloat16, attn_implementation=args.attn_implementation).eval()
    tokenizer = SimpleNamespace(vocab_size=model.config.vocab_size)

    ta = llama.get_transform_args(args, test.VECTOR_PIPELINE)
    ca = llama.get_compile_args(args)
    config = ta['config']
    graph, ea, ek = llama.build_decode(model, tokenizer, args, config, own.tokens)      # causal step, split cache
    cache_slots = llama.max_cache_len(args, config)
    if cache_slots != own.cache_slots:
        raise RuntimeError(f'cache sized {cache_slots}, wanted {own.cache_slots}')

    common.rewrite_for_compiler(graph, model, own.tokens)
    quantizer = common.build_quantizer(qconfig, True, False)      # decode: the residual half of the attention stays unquantized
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
    tol = ca['runtime_tolerance']
    tiler = build_interstellar_tiler(config, runtime_tolerance=DEFAULT_RUNTIME_TOLERANCE if tol is None else tol)
    bufferize_graph(graph, pipelined=config.double_buffered_l2, tiler=tiler)
    memory = plan_memory(graph, config)
    result = report(graph, config, output_dir=str(own.output), basename=f'N{own.tokens}', perfetto=False)

    records = [r for r in result.records if any(f'layers_{i}_' in r.node_name + r.kernel for i in range(own.layers))]
    if not records:
        raise RuntimeError('No decoder-layer records')
    layer_cycles = max(r.end for r in records) - min(r.start for r in records)
    rest_cycles = result.total_latency - layer_cycles
    ms = lambda cycles: cycles / (config.frequency * 1e6)  # noqa: E731
    captured = hw.capture_schedule(result, config, own.output, keep_records=not own.no_records)
    summary = {
        'status': 'complete', 'kind': own.kind, 'model': model_id, 'config_source': config_source, 'graph': 'compiler build_decode: causal step, split cache',
        'tokens': own.tokens, 'precision': own.precision, 'qconfig': qconfig, 'context': own.context, 'cache_slots': cache_slots,
        'residual_length': llama.residual_length(args), 'probe_layers': own.layers, 'extrapolated_layers': full_layers,
        'latency_ms': ms(result.total_latency), 'decoder_layer_ms': ms(layer_cycles), 'rest_ms': ms(rest_cycles),
        'extrapolated_full_model_ms': ms(rest_cycles + full_layers / own.layers * layer_cycles),
        'extrapolation': 'rest + (full/probe) x decoder-block span',
        'hardware': {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(config).items()},
        'scratchpad_bytes': memory.scratchpad_bytes,
        'compiler_commit': hw.compiler_identity(own.compiler_root).get('commit'),
        **captured,
    }
    hw.write_json(own.output/'summary.json', summary)
    return summary


VALUE_CACHE_BYTES = 8*2048*128*2                 # one layer's value cache: 8 key-value heads x 2,048 slots x 128 x bfloat16


def kernels(run):
    ops = json.loads((run/'operations.json').read_text())
    spans = {}
    for k in ops['kernels']:
        spans[k['kernel']] = spans.get(k['kernel'], 0) + k['span']
    sweep = sum(k['span'] for k in ops['kernels'] if k['kernel'].startswith('quantize_mx') and k['read_bytes'] == VALUE_CACHE_BYTES)
    return spans, sweep, ops['total_cycles']


def summarize():
    table, detail = [], {}
    for rows in ROWS:
        split = folder(rows)
        flat = HERE/'runs'/f'target_nf4_n{rows}_s2048'
        if not (split/'summary.json').exists() or not (flat/'summary.json').exists():
            continue
        s, f = (json.loads((d/'summary.json').read_text()) for d in (split, flat))
        if s.get('status') != 'complete':
            continue
        ks, sweep_s, ts = kernels(split)
        kf, sweep_f, tf = kernels(flat)
        renamed = {'softmax': 'softmax_fused'}                     # the split graph does not fuse the softmax with the quantize after it
        only = {name: span for name, span in ks.items() if name not in kf and renamed.get(name) not in kf}
        table.append({'rows': rows, 'flat_pass_ms': round(f['extrapolated_full_model_ms'], 4), 'split_pass_ms': round(s['extrapolated_full_model_ms'], 4),
                      'split_minus_flat_ms': round(s['extrapolated_full_model_ms'] - f['extrapolated_full_model_ms'], 4),
                      'flat_value_cache_sweep_cycles': sweep_f, 'split_value_cache_sweep_cycles': sweep_s,
                      'split_only_kernel_cycles': sum(only.values()), 'one_layer_compile_cycles_flat': tf, 'one_layer_compile_cycles_split': ts,
                      'compiler_commit': s['compiler_commit'][:7]})
        detail[str(rows)] = {'split_only_kernels': dict(sorted(only.items(), key=lambda kv: -kv[1])),
                             'flat_value_cache_sweep_kernel_cycles': sweep_f, 'split_pass_ms': table[-1]['split_pass_ms'],
                             'flat_pass_ms': table[-1]['flat_pass_ms'], 'split_minus_flat_ms': table[-1]['split_minus_flat_ms']}
    if table:
        with (HERE/'split.csv').open('w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        (HERE/'split.json').write_text(json.dumps({'basis': 'Llama-3.1-8B-Instruct shapes, NF4 (mxlut4_int6_e5m3_attn_head_int6), 32 GB/s, 64x64 array, Voyager db08440, '
                                                            '1,024-token prefix, 2,048 slots, residual window 256, one layer scaled to 32',
                                                   'flat': 'research/fig2_sphinx_calibrated_20261103/profile_target.py graph (tree re-export, no cache split), compiled here as the controls',
                                                   'split': 'the compiler\'s build_decode graph (causal step, split cache), this script', 'by_rows': detail}, indent=2) + '\n')
    for r in table:
        print(r)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary', action='store_true')
    a = ap.parse_args()
    if not a.summary:
        for rows in ROWS:
            if (folder(rows)/'summary.json').exists():
                continue
            own = own_args(rows)
            own.output.mkdir(parents=True, exist_ok=True)
            started = time.time()
            print('compiling the split-cache graph at', rows, 'rows', flush=True)
            try:
                compile_split(own)
            except Exception as error:                       # record the failure, never a number
                (own.output/'failed.txt').write_text(f'{type(error).__name__}: {error}\n')
                print('  FAILED:', type(error).__name__, str(error)[:500], flush=True)
                continue
            print(f'  done in {time.time() - started:.0f} s', flush=True)
    summarize()


if __name__ == '__main__':
    main()
