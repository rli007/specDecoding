#!/usr/bin/env python3
"""Where the per-row cost of the attention matmul comes from (card H25): bytes per kernel in the saved 16K compiles."""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
out = {}
for n in (1, 24, 64):
    o = json.loads((HERE/f'runs/target_nf4_n{n}_c16384/operations.json').read_text())
    for k in o['kernels']:
        for pre, name in (('matmul_mx_default_fused', 'scores_matmul'), ('matmul_mx_default_1_fused', 'context_matmul'), ('softmax', 'softmax')):
            if k['kernel'].startswith(pre):
                out[f'{n}_{name}'] = {'read_mb': round(k['read_bytes']/1e6, 1), 'write_mb': round(k['write_bytes']/1e6, 1), 'bound': k['bound']}
    out[f'{n}_dram_activation_mb'] = round(o['dram_activation_bytes']/1e6, 1)
out['score_array_mb_64_rows'] = round(64*16640*32*2/1e6, 1)      # rows x slots x heads x BF16 bytes
(HERE/'traffic.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
