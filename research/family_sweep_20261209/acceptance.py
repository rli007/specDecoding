#!/usr/bin/env python3
"""Score and price the Qwen3 acceptance runs of card H31 beside Llama, on the same 16 prompts.

    OMP_NUM_THREADS=1 /opt/anaconda3/bin/python research/family_sweep_20261209/acceptance.py

Reads the saved DFlash candidate lists and EAGLE-3 traces in run_logs/ (oracle replay: each drafter is scored against its
own target's saved greedy answer) and the compiled costs through lab/price.py.  Writes acceptance.csv, speedups.csv,
headline.csv and acceptance.json.  Needs torch only to open the list files; no model is loaded.
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'lab')]
import price  # noqa: E402
from tools.dflash_tree_replay import replay, replay_record  # noqa: E402

PROMPTS = sorted(q for c in range(8) for q in (82 + 10*c, 83 + 10*c))
RUNS = ROOT/'run_logs'
QWEN = RUNS/'qwen3_acceptance_20261209'
DFLASH_ROWS = (4, 8, 10, 13, 16, 20, 24, 28, 32, 40, 48, 64)
EAGLE = ('N24_D5_K6', 'N30_D5_K10', 'N40_D5_K10', 'N50_D5_K10', 'N60_D5_K10', 'N64_D7_K10')
MODELS = {
    'Llama-3.1-8B': (price.LLAMA, {'nf4': (RUNS/'dflash_topk_sphinx_20261113/topk.pt', RUNS/'eagle3_matched_heldout16_sphinx_20261113'),
                                   'bf16': (RUNS/'dflash_topk_20261112/topk.pt', RUNS/'eagle3_matched_heldout16_20261112')}),
    # EAGLE-3 on Qwen3 at the RoPE base its training code uses (10000), except 4B at BF16, run only at the config's 1e6.
    'Qwen3-8B': ('Qwen/Qwen3-8B', {p: (QWEN/f'qwen3_8b/dflash_{p}_16q_20261209/topk.pt', QWEN/f'qwen3_8b/eagle_{p}_rope1e4_20261209') for p in ('nf4', 'bf16')}),
    'Qwen3-4B': ('Qwen/Qwen3-4B', {'nf4': (QWEN/'qwen3_4b/dflash_nf4_16q_20261209/topk.pt', QWEN/'qwen3_4b/eagle_nf4_rope1e4_20261209'),
                                   'bf16': (QWEN/'qwen3_4b/dflash_bf16_16q_20261209/topk.pt', QWEN/'qwen3_4b/eagle_bf16_16q_20261209')}),
}
RESAMPLES, SEED = 10000, 0
EASY = [q for q in PROMPTS if 110 <= q < 140]          # math, coding, extraction


def dflash_counts(path):
    """{rows or 'chain': {prompt: (tokens, rounds)}} for the 12-slot lists."""
    records = torch.load(path, weights_only=True)['records']
    out = {}
    for rows in (None, *DFLASH_ROWS):
        out['chain' if rows is None else rows] = {q: (r['tokens'], r['rounds']) for q in PROMPTS for r in [replay_record(records[q], 12, rows)]}
    return out


def eagle_counts(folder):
    out = {}
    for name in EAGLE:
        js = json.loads((folder/f'{name}.json').read_text())
        assert js['status'] == 'complete' and js['oracle_replay'] and js['prompt_format'] == 'user_only' and js['max_tokens'] == 160
        got = {r['question_id']: (len(r['tokens']), len(r['steps'])) for r in js['records']}
        assert sorted(got) == PROMPTS and all(r['greedy_equal'] for r in js['records'])
        out[name] = got
    return out


def pooled(counts, prompts=PROMPTS):
    return sum(counts[q][0] for q in prompts)/sum(counts[q][1] for q in prompts)


def interval(f, resamples=RESAMPLES):
    rng = random.Random(SEED)
    values = sorted(f([rng.choice(PROMPTS) for _ in PROMPTS]) for _ in range(resamples))
    return values[int(.025*resamples)], values[int(.975*resamples)]


def write(name, rows):
    with (HERE/name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def main():
    counts = {(m, p): {'dflash': dflash_counts(a), 'eagle': eagle_counts(b)} for m, (_, files) in MODELS.items() for p, (a, b) in files.items()}

    accept = []
    for (model, precision), c in counts.items():
        for rows, by_prompt in c['dflash'].items():
            accept.append({'model': model, 'precision': precision, 'method': 'DFlash chain' if rows == 'chain' else 'DFlash + DDTree', 'shape': 'block 13',
                           'rows': 13 if rows == 'chain' else rows, 'tokens_per_round': pooled(by_prompt), 'tokens': sum(v[0] for v in by_prompt.values())})
        for name, by_prompt in c['eagle'].items():
            accept.append({'model': model, 'precision': precision, 'method': 'EAGLE-3 greedy', 'shape': name, 'rows': int(name[1:3]),
                           'tokens_per_round': pooled(by_prompt), 'tokens': sum(v[0] for v in by_prompt.values())})
    write('acceptance.csv', accept)

    priced = []
    for model, (repo, _) in MODELS.items():
        c = counts[model, 'nf4']
        for gbps in (32.0, 64.0):
            b = price.Basis('nf4', gbps, model=repo)
            options = [('DFlash + DDTree', f'{r} rows', r, c['dflash'][r], price.dflash_draft_ms(b)) for r in DFLASH_ROWS if r >= 24]
            options += [('EAGLE-3 greedy', n, int(n[1:3]), c['eagle'][n], price.eagle_draft_ms(b, int(n.split('_')[1][1:]), int(n.split('_')[2][1:]))) for n in EAGLE]
            for method, shape, rows, by_prompt, (draft, note) in options:
                if draft is None:
                    continue
                p = price.round_price(b, pooled(by_prompt), rows, draft)
                if p['speedup'] is None:
                    continue
                lo, hi = interval(lambda s: pooled(by_prompt, s)*p['plain_ms']/p['round_ms'])
                priced.append({'model': model, 'gbps': gbps, 'method': method, 'shape': shape, 'rows': rows, 'tokens_per_round': p['tokens_per_round'],
                               'verify_ms': p['verify_ms'], 'draft_ms': draft, 'round_ms': p['round_ms'], 'plain_ms': p['plain_ms'], 'speedup': p['speedup'],
                               'speedup_lo95': lo, 'speedup_hi95': hi, 'tokens_per_s': p['tokens_per_s'], 'verify_price': p['note'], 'draft_price': note})
    write('speedups.csv', priced)

    headline = []
    for model, (repo, _) in MODELS.items():
        b = price.Basis('nf4', 32.0, model=repo)
        best = {m: max((r for r in priced if r['model'] == model and r['gbps'] == 32.0 and r['method'] == m), key=lambda r: r['speedup'])
                for m in ('DFlash + DDTree', 'EAGLE-3 greedy')}
        d, e = best['DFlash + DDTree'], best['EAGLE-3 greedy']
        dc, ec = counts[model, 'nf4']['dflash'][d['rows']], counts[model, 'nf4']['eagle'][e['shape']]
        lead = 100*(d['speedup']/e['speedup'] - 1)
        lo, hi = interval(lambda s: 100*(pooled(dc, s)/d['round_ms']/(pooled(ec, s)/e['round_ms']) - 1))
        full = price.plain_ms(price.Basis('bf16', 32.0, model=repo))
        home = price.round_price(price.REFERENCE, 1.0, 24, price.dflash_draft_ms(price.REFERENCE)[0])
        llama = counts['Llama-3.1-8B', 'nf4']['dflash'][24]
        against = lambda s: 100*(pooled(dc, s)*d['plain_ms']/d['round_ms']/(pooled(llama, s)*home['plain_ms']/home['round_ms']) - 1)
        b4, b16 = counts[model, 'nf4']['dflash'][24], counts[model, 'bf16']['dflash'][24]
        bits = lambda s: 100*(pooled(b4, s)/pooled(b16, s) - 1)
        split = lambda s: 100*(pooled(dc, s)/d['round_ms']/(pooled(ec, s)/e['round_ms']) - 1)
        headline.append({'model': model, 'plain_tok_s': 1000/d['plain_ms'], 'quantization_speedup': full/d['plain_ms'],
                         'dflash_rows': d['rows'], 'dflash_tokens_per_round': d['tokens_per_round'], 'dflash_speedup': d['speedup'], 'dflash_lo95': d['speedup_lo95'],
                         'dflash_hi95': d['speedup_hi95'], 'dflash_tok_s': d['tokens_per_s'], 'eagle_shape': e['shape'], 'eagle_tokens_per_round': e['tokens_per_round'],
                         'eagle_speedup': e['speedup'], 'eagle_lo95': e['speedup_lo95'], 'eagle_hi95': e['speedup_hi95'], 'dflash_lead_pct': lead, 'lead_lo95': lo, 'lead_hi95': hi,
                         'lead_easy_prompts_pct': split(EASY), 'lead_other_prompts_pct': split([q for q in PROMPTS if q not in EASY]),
                         'lead_if_eagle_drafting_were_free_pct': 100*(d['tokens_per_round']/d['round_ms']/(e['tokens_per_round']/e['verify_ms']) - 1),
                         'speedup_vs_llama_pct': against(PROMPTS), 'vs_llama_lo95': interval(against)[0], 'vs_llama_hi95': interval(against)[1],
                         'total_vs_bf16_plain': full/d['plain_ms']*d['speedup'], 'nf4_vs_bf16_dflash24_tokens_pct': bits(PROMPTS),
                         'nf4_lo95': interval(bits)[0], 'nf4_hi95': interval(bits)[1]})
    write('headline.csv', headline)

    # The Qwen3 drafters were trained on 16-token blocks; everything above uses 13, as on Llama.  One check, BF16, 8B.
    lists = {h: torch.load(QWEN/f'qwen3_8b/dflash_bf16_{tag}_20261209/topk.pt', weights_only=True)['records'] for h, tag in ((12, '16q'), (15, 'h15'))}
    assert all(lists[12][q]['tokens'] == lists[15][q]['tokens'] for q in PROMPTS)
    block = {str(rows or 'chain'): {f'block_{h + 1}': round(replay([r[q] for q in PROMPTS], h, rows)['tokens_per_round'], 4) for h, r in lists.items()}
             for rows in (None, 24, 32, 64)}
    for v in block.values():
        v['change_pct'] = round(100*(v['block_16']/v['block_13'] - 1), 2)

    theirs = {q: v for q, v in eagle_counts(QWEN/'qwen3_8b/eagle_nf4_16q_20261209')['N30_D5_K10'].items()}
    small = {q: v for q, v in eagle_counts(QWEN/'qwen3_4b/eagle_nf4_16q_20261209')['N30_D5_K10'].items()}
    rope = {m: {'config_base_1e6': round(pooled(old), 4), 'training_base_1e4': round(pooled(counts[m, 'nf4']['eagle']['N30_D5_K10']), 4),
                'change_pct': round(100*(pooled(counts[m, 'nf4']['eagle']['N30_D5_K10'])/pooled(old) - 1), 2)} for m, old in (('Qwen3-8B', theirs), ('Qwen3-4B', small))}

    at64 = {r['model']: r['speedup'] for r in priced if r['gbps'] == 64.0 and r['method'] == 'DFlash + DDTree' and r['rows'] == 24}
    (HERE/'acceptance.json').write_text(json.dumps({
        'prompts': PROMPTS, 'basis': 'NF4/INT6 target and drafter (fake quantization), 160 tokens, user-only prompt, Qwen3 thinking off, oracle replay; Voyager db08440 costs',
        'dflash_24_rows_speedup_at_64_gbps': {k: round(v, 4) for k, v in at64.items()},
        'qwen3_8b_bf16_block_length': block,
        'eagle_rope_base_30_rows_nf4': rope,
        'llama_check_tokens_per_round_24_rows': round(pooled(counts['Llama-3.1-8B', 'nf4']['dflash'][24]), 4)}, indent=2) + '\n')
    for r in headline:
        print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
    for m in MODELS:
        print(m, [(r['rows'], round(r['tokens_per_round'], 2), round(r['speedup'], 3)) for r in priced if r['model'] == m and r['gbps'] == 32 and r['method'][0] == 'D'],
              [(r['shape'], round(r['tokens_per_round'], 2), round(r['speedup'], 3)) for r in priced if r['model'] == m and r['gbps'] == 32 and r['method'][0] == 'E'])
    print((HERE/'acceptance.json').read_text())


if __name__ == '__main__':
    main()
