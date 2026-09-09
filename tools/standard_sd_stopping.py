"""Causal stopping rules with real off-path draft statistics.

The collector visits every committed prefix once and records a greedy branch
only where draft and target first disagree. All policies can then share those
branches. No target prediction is exposed to the stopping rule. Timing remains
conditional on an equivalent batched target verifier, as in the original search.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.standard_sd_search import (cap_budget, draft_logit_statistics, evaluate,
    generator_args, interpolate, simulate_turn, write_json)

BANK = [1, 2, 4, 8, 12, 16, 24, 32]


def branch_statistics(record, offset, limit):
    """Draft-only view: after a mismatch, use its actual neural continuation."""
    for i in range(limit):
        j = offset + i
        stat = {'token': record['draft_argmax'][j],
                'confidence': record['draft_confidence'][j], 'margin': record['draft_margin'][j]}
        yield stat
        if stat['token'] != record['target_tokens'][j]:
            branch = record.get('off_path', {}).get(str(j), [])
            if len(branch) < limit-i-1:
                raise ValueError(f'Missing off-path statistics at {j}: need {limit-i-1}, have {len(branch)}')
            yield from branch[:limit-i-1]
            return


def should_stop(rule, threshold, stats, calibration=None):
    """Only reads statistics of already proposed draft tokens."""
    if rule == 'confidence':
        return min(s['confidence'] for s in stats) < threshold
    if rule == 'margin':
        return min(s['margin'] for s in stats) < threshold
    if rule == 'calibrated':
        survival = 1.
        for s in stats:
            survival *= calibration[min(9, int(10*s['confidence']))]
        return survival < threshold
    if rule == 'fixed':
        return False
    raise ValueError(rule)


def simulate(record, policy, calibration=None):
    offset, rows = 0, []
    targets = record['target_tokens']
    while offset < len(targets):
        prefix = len(record['prompt_ids']) + offset
        limit = cap_budget(policy['max_k'], prefix, len(targets)-offset,
                           record.get('target_residual_length', 128))
        checkpoints = policy['checkpoints']
        limit = max([0]+[k for k in checkpoints if k <= limit])
        stats, decisions = [], 0
        for stat in branch_statistics(record, offset, limit):
            stats.append(stat)
            if len(stats) in checkpoints:
                decisions += 1
                if should_stop(policy['rule'], policy['threshold'], stats, calibration):
                    break
        k = len(stats)
        accepted = 0
        # Verification is deliberately after the proposal decision.
        for stat, target in zip(stats, targets[offset:]):
            if stat['token'] != target:
                break
            accepted += 1
        appended = accepted+1
        final = offset+appended == len(targets)
        catchup = 0 if final else (2 if k and accepted == k else 1)
        residual = record.get('draft_residual_length', 128)
        sequential = bool(catchup == 2 and residual and (prefix+accepted-1)%residual == residual-1)
        rows.append({'offset': offset, 'prefix_length': prefix, 'k': k, 'accepted': accepted,
                     'appended': appended, 'target_positions': k+1,
                     'draft_decode_calls': max(0,k-1), 'draft_catchup_width': catchup,
                     'sequential_catchup': sequential, 'decisions': decisions})
        offset += appended
    return rows


def price(records, policy, costs, calibration=None, decision_us=10):
    total = Counter()
    for record in records:
        for row in simulate(record, policy, calibration):
            total['target_ms'] += interpolate(row['target_positions'], costs['target_ms'])
            total['draft_ms'] += row['draft_decode_calls']*costs['draft_ms']['1']
            width = row['draft_catchup_width']
            if width:
                total['draft_ms'] += 2*costs['draft_ms']['1'] if row['sequential_catchup'] else interpolate(width,costs['draft_ms'])
            # Maintaining the running score needs every proposed token,
            # including tokens between precompiled stopping checkpoints.
            total['controller_ms'] += row['k']*decision_us/1000
            total['tokens'] += row['appended']
            total['steps'] += 1
            total['draft_guesses'] += row['k']
            total['accepted_guesses'] += row['accepted']
    elapsed = total['target_ms']+total['draft_ms']+total['controller_ms']
    return {**total, 'total_ms': elapsed, 'tokens_per_second': 1000*total['tokens']/elapsed,
            'tokens_per_step': total['tokens']/total['steps']}


def configurations():
    result = []
    for max_k in (8, 16, 24, 32):
        for mode in ('every', 'bank'):
            checkpoints = list(range(1,max_k+1)) if mode == 'every' else [k for k in BANK if k<=max_k]
            for rule, thresholds in [('confidence',(.4,.6,.8,.9)),('margin',(.5,1.,2.,3.)),
                                     ('calibrated',(.3,.5,.7)),('fixed',(0.,))]:
                for threshold in thresholds:
                    result.append({'name':f'{rule}_{threshold:g}_k{max_k}_{mode}',
                                   'rule':rule,'threshold':threshold,'max_k':max_k,
                                   'checkpoints':checkpoints,'kernel_bank':mode=='bank'})
    return result


def fit_calibration(records):
    matches, counts = [0]*10, [0]*10
    for r in records:
        for p, t, c in zip(r['draft_argmax'],r['target_tokens'],r['draft_confidence']):
            b = min(9,int(10*c)); counts[b] += 1; matches[b] += p==t
    return [(m+1)/(n+2) for m,n in zip(matches,counts)]


def screen(args):
    source = json.loads(args.agreement.read_text())
    if source.get('status') != 'complete' or source.get('collection') != 'actual_greedy_off_path':
        raise ValueError('Complete actual off-path collection required')
    reference = json.loads(args.reference.read_text())
    costs, records = reference['costs'], source['records']
    train = [r for r in records if r['question_id'] in (81,82,83)]
    held = [r for r in records if r['question_id'] in (84,85)]
    calibration = fit_calibration(train)
    rows = [{'policy':p,'training':price(train,p,costs,calibration)} for p in configurations()]
    rows.sort(key=lambda r:r['training']['tokens_per_second'],reverse=True)
    selected = [rows[0], next(r for r in rows if r['policy']['kernel_bank']),
                next(r for r in rows if r['policy']['kernel_bank'] and r['policy']['rule']=='margin')]
    unique = {r['policy']['name']:r for r in selected}
    # Selection above uses tuning questions only. Evaluate a small finalist set.
    for row in unique.values():
        p=row['policy']; row['all']=price(records,p,costs,calibration)
        row['heldout']=price(held,p,costs,calibration)
        row['sensitivity_tok_s']={str(us):price(records,p,costs,calibration,us)['tokens_per_second'] for us in (0,10,50,100)}
    baseline=reference['training_selected']['policy']
    payload={'status':'complete','ranked_training':rows,'finalists':list(unique.values()),
             'calibration':calibration,'baseline_policy':baseline,
             'baseline':{name:evaluate(rs,baseline,costs) for name,rs in [('all',records),('training',train),('heldout',held)]},
             'source_sha256':hashlib.sha256(args.agreement.read_bytes()).hexdigest(),
             'caveat':'Existing within-campaign heldout questions, not fresh external validation. Target verifier equivalence remains unvalidated.'}
    write_json(args.output,payload)
    for r in unique.values():print(r['policy']['name'],r['all']['tokens_per_second'],r['heldout']['tokens_per_second'])


def collect(args):
    import torch
    from tools.run_quantized_sd_two_phase import build_one, initialize_one
    source = json.loads(args.agreement.read_text())
    if source['draft_qconfig'] != args.qconfig or source['draft_kivi'] != args.kivi or not args.kivi or source['draft_model'] != args.draft_model:
        raise ValueError('Draft model/precision mismatch')
    torch.set_num_threads(args.threads)
    started=time.monotonic()
    common,draft,_,device=build_one(generator_args(args),args.draft_model)
    residuals=[b for n,b in draft.decode.named_buffers() if n.endswith('_residual')]
    if not residuals:raise ValueError('Expected native residual buffers for rollback')
    records=source['records'][:args.turn_limit or None]
    done=[]; forwards=0; checked=0
    with torch.inference_mode():
        for original in records:
            record=dict(original,off_path={})
            logits=initialize_one(draft,torch.tensor([record['prompt_ids']],device=device),common.SEQ_BLOCK)
            prefix=len(record['prompt_ids'])
            for offset,target in enumerate(record['target_tokens']):
                pred,confidence,margin=draft_logit_statistics(logits)
                if pred!=record['draft_argmax'][offset] or abs(confidence-record['draft_confidence'][offset])>1e-6 or abs(margin-record['draft_margin'][offset])>1e-6:
                    raise AssertionError(f'True-prefix statistic mismatch {record["question_id"]}/{record["turn_index"]}/{offset}')
                checked+=1
                cap=cap_budget(32,prefix+offset,len(record['target_tokens'])-offset,record['target_residual_length'])
                if pred!=target and cap>1:
                    snapshot=[b.clone() for b in residuals]
                    branch=[]; token=pred
                    for depth in range(1,cap):
                        position=prefix+offset+depth-1
                        if position%128==127:raise AssertionError('Speculative fold forbidden')
                        next_logits=draft.step(token,position);forwards+=1
                        token,prob,gap=draft_logit_statistics(next_logits)
                        branch.append({'token':token,'confidence':prob,'margin':gap})
                    record['off_path'][str(offset)]=branch
                    for b,saved in zip(residuals,snapshot):b.copy_(saved)
                if offset+1<len(record['target_tokens']):
                    logits=draft.step(target,prefix+offset);forwards+=1
            done.append(record)
            payload={**{k:v for k,v in source.items() if k!='records'},'status':'running',
                     'collection':'actual_greedy_off_path','records':done,'checked_prefixes':checked,
                     'neural_forwards':forwards,'elapsed_seconds':time.monotonic()-started,
                     'agreement_sha256':hashlib.sha256(args.agreement.read_bytes()).hexdigest()}
            write_json(args.output,payload)
            print('COLLECT',record['question_id'],record['turn_index'],checked,forwards,flush=True)
    payload['status']='complete';write_json(args.output,payload)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase',choices=('collect','screen'))
    p.add_argument('--agreement',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    p.add_argument('--draft-model')
    p.add_argument('--qconfig',default='mxnf4_int6')
    p.add_argument('--kivi',action=argparse.BooleanOptionalAction,default=True)
    p.add_argument('--voyager-root',type=Path,default=ROOT/'scratch/standard_sd_search_20260907/voyager-compiler')
    p.add_argument('--device',default='cuda')
    p.add_argument('--build-device',default=None)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--turn-limit',type=int,default=0)
    args=p.parse_args()
    collect(args) if args.phase=='collect' else screen(args)


if __name__=='__main__':main()
