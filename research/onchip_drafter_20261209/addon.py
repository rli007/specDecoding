#!/usr/bin/env python3
"""Card H33: what an add-on that sees the previous word costs on the reference system.  Arithmetic, seconds; a bound.

treeflash  its published add-on for an 8B target, +251M parameters, then the target's output head again, because its
           result is a corrected hidden state.  Lower bound: one stream of each, so at most 64 (slot, word) pairs.
table      W1[previous word] x W2, rank 256 (DSpark's): one stream of W2; W1 is a lookup.
gated      ours: [block state, previous word's embedding] -> 256 gated -> W2, rank 256.  Two 8192 x 256 matrices + W2.
4-bit weights, 32 GB/s.  NOT priced: vector-unit work, lookups, launch overheads.

    python3 research/onchip_drafter_20261209/addon.py
"""
import contextlib, csv, glob, io, json, statistics
with contextlib.redirect_stdout(io.StringIO()):
    import bound as b
A = {r['kernels']: float(r['drafter_ms']) for r in csv.DictReader(open(b.ROOT/'research/attention_slots_20261201/anatomy.csv'))}
H = json.load(open(b.HERE/'hybrid.json'))
stream = lambda params: params*0.5/1e6/b.GBPS
cost = {'treeflash': stream(251e6) + A['output head'], 'table': stream(256*b.V), 'gated': stream(256*b.V + 2*8192*256)}
out = {'add_ons': {}, 'thin': {}}
for k, ms in cost.items():
    out['add_ons'][k] = {'ms': round(ms, 2), 'more_tokens_to_break_even_pct': round(100*ms/(b.verify + b.draft), 2),
                         'gain_pct_by_more_tokens': {str(p): round(100*((1 + p/100)*(b.verify + b.draft)/(b.verify + b.draft + ms) - 1), 2) for p in (3, 5, 6.48, 7.5, 9, 12.4)}}
for n in (5, 3, 2):
    ms = b.draft - (5 - n)*H['per_layer_ms'] + cost['gated']
    out['thin'][str(n)] = {'draft_ms': round(ms, 2), 'share_of_dflash_tokens_to_break_even_pct': round(100*(b.verify + ms)/(b.verify + b.draft), 2)}
out['share_of_5_layer_plus_add_on_tokens_for_2_layers_to_win_pct'] = round(100*(b.verify + out['thin']['2']['draft_ms'])/(b.verify + out['thin']['5']['draft_ms']), 2)
out['weights_mb'] = {'gated': round((256*b.V + 2*8192*256)*.5/1e6, 1), 'output_head': round(b.V*4096*.5/1e6, 1)}
(b.HERE/'addon.json').write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(out, indent=1))
