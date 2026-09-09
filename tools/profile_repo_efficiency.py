"""Local sensitivity probes around the frozen September 7 cost model.

Overrides are explicit in each summary. These probes change no saved campaign
and establish compiler cost sensitivity, not numerical equivalence or silicon
performance. Run with HF_HUB_OFFLINE=1 and --random-weights for local probes.
"""
import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--audit-mode', choices=('chain', 'tree', 'floating_tree'), default='chain')
    parser.add_argument('--audit-vector', type=int)
    parser.add_argument('--audit-slide-buffers', action='store_true')
    parser.add_argument('--audit-double-accum', action='store_true')
    parser.add_argument('--audit-cache-slots', type=int, default=2048)
    own, remaining = parser.parse_known_args()
    sys.argv = [sys.argv[0]] + remaining
    from tools import profile_standard_sd_cost as cost
    if own.audit_mode == 'floating_tree':
        from tools import profile_eagle3_target_cost as entry
        run = entry.tree.main
    elif own.audit_mode == 'tree':
        from tools import profile_standard_sd_tree_cost as entry
        run = entry.main
    else:
        run = cost.main

    base_parser = cost._test_codegen_parser
    def test_parser(test):
        result = base_parser(test)
        parse = result.parse_args
        def parse_args(args):
            extra = []
            if own.audit_vector is not None:
                extra += ['--vector_unit_width', str(own.audit_vector)]
            if own.audit_slide_buffers:
                extra += ['--input_buffer_size', '512', '--weight_buffer_size', '1152',
                          '--accum_buffer_size', '512', '--double_buffered_accum_buffer']
            elif own.audit_double_accum:
                extra += ['--double_buffered_accum_buffer']
            return parse(args + extra)
        result.parse_args = parse_args
        return result
    cost._test_codegen_parser = test_parser

    loader = cost._load_test_modules
    def load(root):
        test, llama = loader(root)
        build = llama.build_decode
        def build_decode(model, tokenizer, args, config, tokens):
            alignment = math.lcm(config.vector_lanes, llama.residual_length(args))
            if own.audit_cache_slots % alignment:
                raise ValueError(f'Cache slots must be a multiple of {alignment}; avoid silent rounding')
            if own.audit_cache_slots < args.context_length + tokens:
                raise ValueError('Cache must hold the committed prefix and all verification positions')
            llama.DECODE_MAX_GEN = own.audit_cache_slots - args.context_length
            return build(model, tokenizer, args, config, tokens)
        llama.build_decode = build_decode
        return test, llama
    cost._load_test_modules = load

    report = cost.report
    def capture(graph, config, **kwargs):
        result = report(graph, config, **kwargs)
        payload = {k: getattr(result, k) for k in ('total_latency', 'dram_read_bytes',
                    'dram_write_bytes', 'busy_compute', 'busy_dram', 'busy_any')}
        for k in ('records', 'ops', 'skips', 'loops'):
            payload[k] = [asdict(x) for x in getattr(result, k)]
        Path(kwargs['output_dir'], 'schedule.json').write_text(json.dumps(payload, indent=2, default=str) + '\n')
        return result
    cost.report = capture
    run()
    path = Path(remaining[remaining.index('--output') + 1]) / 'summary.json'
    result = json.loads(path.read_text())
    result['audit_overrides'] = vars(own)
    result['cache_slots'] = own.audit_cache_slots
    result['scope'] = 'Local analytical compiler probe; no runtime numerical validation'
    path.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
