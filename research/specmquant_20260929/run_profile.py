"""Matched Voyager operation profiles. No checkpoint quality/acceptance claims.

Reuses the existing project export code read-only. All outputs stay beside this
script. Target/draft Llama costs extrapolate one layer (or validate with two).
The complete EAGLE-3 adapter is compiled without layer extrapolation.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import json
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

PROJECT = Path('/Users/rli7/Desktop/specDecoding')
COMPILER = PROJECT / 'scratch/standard_sd_search_20260907/voyager-compiler'
os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sys.dont_write_bytecode = True
sys.path.insert(0, str(PROJECT))
from tools import profile_standard_sd_tree_cost as tree
from tools import profile_eagle3_cost as eagle
from voyager_compiler.codegen.reporting.summary import kernel_rows


def compiler_identity():
    # The snapshot has no .git: running rev-parse inside it returns the parent
    # research project's commit. Verify its contents against the real checkout.
    repository = Path('/Users/rli7/Desktop/voyager/voyager-compiler')
    revision = '67a0e907f02c8af29ec4061187e786fb89b97d23'
    entries = subprocess.check_output(['git', '-C', str(repository), 'ls-tree', '-r', revision], text=True)
    count = 0
    for entry in entries.splitlines():
        info, relative = entry.split('\t', 1)
        mode, kind, expected = info.split()
        if kind != 'blob':
            continue
        data = (COMPILER / relative).read_bytes()
        actual = hashlib.sha1(b'blob ' + str(len(data)).encode() + b'\0' + data).hexdigest()
        if actual != expected:
            raise RuntimeError(f'Compiler snapshot differs from {revision}: {relative}')
        count += 1
    return {'commit': revision, 'identity_method': 'all tracked file contents verified against git blobs',
            'verified_files': count, 'snapshot': str(COMPILER)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=['target', 'draft', 'carry', 'frontier'], required=True)
    p.add_argument('--tokens', type=int, required=True)
    p.add_argument('--precision', choices=['bf16', 'nf4', 'mxint8'], required=True)
    p.add_argument('--layout', choices=['chain', 'binary', 'star'], default='chain')
    p.add_argument('--layers', type=int, default=1)
    p.add_argument('--bandwidth', type=float, default=64)
    p.add_argument('--vector-width', type=int, default=128)
    p.add_argument('--array', default='64,64')
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    manifest = {**vars(args), 'output': str(args.output), 'status': 'running',
                'argv': sys.argv.copy(), 'source_project': str(PROJECT),
                'compiler_identity': compiler_identity(),
                'precision_note': 'BF16 or Sphinx NF4/INT6; MXINT8 is a diagnostic, not GPU SmoothQuant',
                'weights': 'seeded random architecture matched; no acceptance measurement',
                'exclusions': ['prefill', 'sampling/topk', 'tree construction', 'accepted-path commit/gather', 'host launch overhead', 'target feature export'],
                'cache': 'BF16, 2048 static slots, 1024 prefix; attention quantized only in NF4/MXINT8'}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))
    # Force every entry point to use exactly the same hardware assumptions.
    orig_parser = tree.cost._test_codegen_parser
    def parser_factory(test):
        parser = orig_parser(test)
        orig_parse = parser.parse_args
        def parse(argv=None, namespace=None):
            result = orig_parse(argv, namespace)
            for key, value in dict(pe_array_size=tuple(map(int, args.array.split(','))),
                    frequency=1.0, dram_bandwidth=args.bandwidth, dram_access_latency=100.0,
                    scratchpad_size=2097152, num_banks=16, bank_width=128,
                    double_buffered_l2=True, vector_unit_width=args.vector_width,
                    input_buffer_size=512, weight_buffer_size=1152, accum_buffer_size=512,
                    double_buffered_accum_buffer=True).items():
                setattr(result, key, value)
            return result
        parser.parse_args = parse
        return parser
    tree.cost._test_codegen_parser = parser_factory
    orig_quantizer = tree.cost.common.build_quantizer
    tree.cost.common.build_quantizer = lambda qconfig, decode, kivi: orig_quantizer(qconfig, False, False)
    tree.split_kv_cache = lambda *a, **kw: None

    original_report = tree.cost.report
    def capture(graph, config, **kw):
        result = original_report(graph, config, **kw)
        rows = kernel_rows(result)
        counts = Counter(r.op_key for r in result.records if r.kind == 'compute')
        for skip in result.skips:
            for eid in skip.template:
                rec = result.records[eid]
                if rec.kind == 'compute':
                    counts[rec.op_key] += skip.repeats
        payload = {
            'total_cycles': result.total_latency,
            'busy_compute': result.busy_compute, 'busy_dram': result.busy_dram,
            'busy_any': result.busy_any,
            'hardware': vars(config),
            'dram_read_bytes': result.dram_read_bytes, 'dram_write_bytes': result.dram_write_bytes,
            'dram_weight_bytes': result.dram_weight_bytes, 'dram_kv_bytes': result.dram_kv_bytes,
            'dram_activation_bytes': result.dram_activation_bytes,
            'kernels': [{**asdict(row), 'span': row.span, 'bound': row.bound} for row in rows],
            'operations': [{**asdict(op), 'count': counts[op.key],
                            'total_compute_cycles': counts[op.key] * op.effective_cycles} for op in result.ops],
            'records': [asdict(r) for r in result.records],
            'skips': [asdict(s) for s in result.skips],
        }
        (args.output / 'operations.json').write_text(json.dumps(payload, indent=2, default=str))
        return result
    tree.cost.report = capture
    eagle.report = capture
    try:
        if args.kind in ('target', 'draft'):
            model = 'meta-llama/Llama-3.1-8B-Instruct' if args.kind == 'target' else 'meta-llama/Llama-3.2-1B'
            qconfig = 'mxnf4_attn_head_int6' if args.precision == 'nf4' else args.precision
            sys.argv = [__file__, '--model', model, '--tokens', str(args.tokens),
                        '--qconfig', qconfig, '--no-kivi', '--context', '1024',
                        '--layers', str(args.layers), '--random-weights', '--tree-layout', args.layout,
                        '--output', str(args.output)]
            tree.main()
        else:
            qconfig = 'mxnf4_int6' if args.precision == 'nf4' else args.precision
            sys.argv = [__file__, '--mode', args.kind, '--width', str(args.tokens),
                        '--qconfig', qconfig, '--include-logsoftmax', '--output', str(args.output)]
            eagle.main()
        manifest['status'] = 'complete'
    except Exception as exc:
        manifest['status'] = 'failed'
        manifest['error'] = repr(exc)
        raise
    finally:
        manifest['elapsed_seconds'] = time.monotonic() - start
        (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
