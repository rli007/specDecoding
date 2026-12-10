#!/usr/bin/env python3
"""Where the drafter pass's 31.48 ms goes (card H10).  Reads one saved compile; no model, no run.

Groups the weight-streaming kernels of the compiled DFlash pass by how many bytes each reads: the 128k-entry
output head (about 262 MB at 4 bits), the FFN projections (about 29 MB each), the attention projections
(about 8 MB for q and o, 2 MB for k and v) and the feature-fusion layer (about 42 MB).

    python research/draft_economy_20261201/anatomy.py       writes anatomy.json next to this file
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUN = HERE.parent/'fig2_sphinx_calibrated_20261103/runs_bw32/dflash_block_nf4_b13_c5'


def kind(megabytes):
    if megabytes > 200:
        return 'output_head'
    if 35 < megabytes <= 200:
        return 'feature_fusion'
    if 25 < megabytes <= 35:
        return 'ffn_projections'
    if 7 < megabytes <= 10:
        return 'attention_q_o'
    if 1.5 < megabytes <= 3:
        return 'attention_k_v'
    return 'other_streams'


def main():
    summary = json.loads((RUN/'summary.json').read_text())
    ops = json.loads((RUN/'operations.json').read_text())
    total = ops['total_cycles']
    spans, counts = {}, {}
    for k in ops['kernels']:
        name = kind(k['read_bytes']/1e6) if k['read_bytes'] > 1e6 else 'small_kernels'
        spans[name] = spans.get(name, 0) + k['span']
        counts[name] = counts.get(name, 0) + 1
    assert abs(sum(spans.values()) - total) < 1e-6*total, 'kernel spans must add up to the pass'
    assert counts['ffn_projections'] == 15 and counts['output_head'] == 1, counts      # 5 layers x (gate, up, down); one head
    ms = {name: span/1e6 for name, span in spans.items()}
    head, ffn = ms['output_head'], ms['ffn_projections']
    out = {'source': str((RUN/'operations.json').relative_to(HERE.parents[1])), 'basis': 'NF4, 32 GB/s', 'block': summary['block'],
           'pass_ms': total/1e6, 'ms': {k: round(v, 3) for k, v in sorted(ms.items(), key=lambda kv: -kv[1])},
           'share_pct': {k: round(100*v/(total/1e6), 1) for k, v in sorted(ms.items(), key=lambda kv: -kv[1])},
           'kernels': counts, 'head_ms': head, 'ffn_ms': ffn,
           'saved_ms_head_16k_of_128k': head*(1 - 16000/128256), 'saved_ms_half_ffn': ffn*0.5,
           'saved_ms_half_ffn_gate_first': ffn*(1 - (1/3 + 0.5*2/3))}
    out['saved_ms_head_16k_plus_half_ffn'] = out['saved_ms_head_16k_of_128k'] + out['saved_ms_half_ffn']
    round_ms = 194.798201
    out['gain_pct_head_16k_plus_half_ffn_at_unchanged_acceptance'] = 100*(round_ms/(round_ms - out['saved_ms_head_16k_plus_half_ffn']) - 1)
    (HERE/'anatomy.json').write_text(json.dumps(out, indent=2) + '\n')
    for name, value in out['ms'].items():
        print(f'{name:18s} {value:7.3f} ms  {out["share_pct"][name]:5.1f}%   ({counts[name]} kernels)')
    print(f'head to 16k tokens saves {out["saved_ms_head_16k_of_128k"]:.2f} ms; half the FFN neurons saves {out["saved_ms_half_ffn"]:.2f} ms; '
          f'both: +{out["gain_pct_head_16k_plus_half_ffn_at_unchanged_acceptance"]:.1f}% tokens/s at unchanged acceptance')


if __name__ == '__main__':
    main()
