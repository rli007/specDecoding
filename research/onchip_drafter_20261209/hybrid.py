#!/usr/bin/env python3
"""Card H27: what a thinner DFlash block plus a small previous-token head could gain.  Arithmetic, seconds; a bound.

Price of the block: the compiled five-layer DFlash pass (research/attention_slots_20261201/anatomy.csv) with everything
except the output head and the feature-fusion matrix divided evenly by layer.  Price of the head: one stream of a
rank-256 by 128,256 matrix at 4 bits, at 32 GB/s.  NOT priced: the vector-unit work on the head's scores, the lookup of
the previous token's row.  Acceptance is a free parameter here: nothing was trained or measured.

    python3 research/onchip_drafter_20261209/hybrid.py
"""
import csv, json
from pathlib import Path
import bound as b
A = {r['kernels']: float(r['drafter_ms']) for r in csv.DictReader(open(b.ROOT/'research/attention_slots_20261201/anatomy.csv'))}
assert abs(sum(A.values()) - b.draft) < .01
fusion = 5*4096*4096*0.5/1e6/b.GBPS                       # five target features in, one out, 4-bit
per_layer = (b.draft - A['output head'] - fusion)/5
head = b.V*256*0.5/1e6/b.GBPS
out = {'dflash_ms': round(b.draft, 2), 'per_layer_ms': round(per_layer, 2), 'previous_token_head_ms': round(head, 2), 'layers': {}}
for n in (5, 3, 2, 1):
    ms = b.draft - (5 - n)*per_layer + head
    out['layers'][str(n)] = {'draft_ms': round(ms, 2), 'break_even_tokens_per_round': round(b.y*(b.verify + ms)/(b.verify + b.draft), 3),
                             'gain_pct_by_acceptance': {str(m): round(100*(b.rate(b.y*m, ms)/b.base - 1), 2) for m in (.9, .95, 1, 1.05, 1.1, 1.16)}}
out['recurrent_break_even_tokens_per_round'] = b.designs[1]['break_even_tokens_per_round']
out['dflash_tokens_per_round'] = b.y
(b.HERE/'hybrid.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
