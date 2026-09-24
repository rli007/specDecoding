"""Reproducible CPU experiments for the September 23 research memo.

Saved real-model traces + compiler costs are replayed, not remeasured hardware.
The roofline sweep and removal of boundary caps are explicit counterfactuals.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from tools.standard_sd_search import evaluate, simulate_turn
from tools.eagle3_quantization import Quantizer

OUT = ROOT/'voyager_out/research_directions_20260923'
SOURCES = {}


def read(path):
    path = ROOT/path
    SOURCES[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return json.loads(path.read_text())


def fixed(k):
    return {'kind': 'fixed', 'k': k, 'name': f'fixed_k{k}'}


def compact(result):
    return {k: result[k] for k in ['policy','tokens','steps','tokens_per_step','tokens_per_second','total_ms','target_ms','draft_ms']}


def pair_data(name):
    base = 'run_logs/standard_sd_search_20260907/results/'
    q = 'mxnf4_attn_head_int6' if name == 'qwama' else 'mxnf4_int6'
    suffix = '_quantized' if name == 'qwama' else ''
    records = read(f'{base}{name}_{q}_kivi_turns10{suffix}/agreement.json')['records']
    costs = read(f'voyager_out/standard_sd_search_20260907/policy_search/{name}_{q}/costs.json')
    return records, costs


def boundary_experiment():
    result = []
    for name in ['jack160','amd135','qwama','llama1b']:
        records, costs = pair_data(name)
        train = [r for r in records if r['question_id'] <= 83]
        held = [r for r in records if r['question_id'] > 83]
        k = max(range(1,33), key=lambda k: evaluate(train, fixed(k), costs)['tokens_per_second'])
        for split, rows in [('train',train),('heldout',held)]:
            baseline = evaluate(rows, fixed(k), costs)
            # Keep draft fold/catch-up costs. Only target proposal cap is removed.
            ideal_rows = [{**r, 'target_residual_length': 0} for r in rows]
            ideal = evaluate(ideal_rows, fixed(k), costs)
            capped = zero = crossing = 0
            for r in rows:
                for s in simulate_turn(r, fixed(k)):
                    if s['k'] < min(k,len(r['target_tokens'])-s['offset']-1):
                        capped += 1
                        zero += int(s['k']==0)
            for r in ideal_rows:
                for s in simulate_turn(r, fixed(k)):
                    p, n = s['prefix_length']-1, s['target_positions']
                    crossing += int(p//128 != (p+n-1)//128 or (p+n-1)%128 ==127)
            saved = baseline['total_ms'] - ideal['total_ms']
            result.append({'model':name,'split':split,'selected_on':'writing questions 81-83',
                'baseline':compact(baseline),'ideal_prefix_consistent_verifier':compact(ideal),
                'gain_percent':100*(baseline['total_ms']/ideal['total_ms']-1),
                'boundary_capped_steps':capped,'boundary_zero_proposal_steps':zero,
                'ideal_calls_touching_or_crossing_fold':crossing,
                'additional_cost_budget_ms_per_ideal_step':saved/ideal['steps'],
                'additional_cost_budget_ms_per_fold_call':saved/crossing if crossing else None})
    return result


def precision_pair_experiment():
    result=[]
    for name in ['jack160','amd135','llama1b']:
        hi,cost_hi=pair_data(name)
        lo=read(f'run_logs/standard_sd_search_20260907/results/{name}_mxnf4_attn_head_int6_kivi_turns10/agreement.json')['records']
        cost_lo=read(f'voyager_out/standard_sd_search_20260907/policy_search/{name}_mxnf4_attn_head_int6/costs.json')
        assert len(lo)==len(hi)
        for a,b in zip(lo,hi):
            assert (a['question_id'],a['turn_index'],a['prompt_ids'],a['target_tokens']) == (b['question_id'],b['turn_index'],b['prompt_ids'],b['target_tokens'])
        chosen={}
        for label,records,cost in [('nf4_activations',lo,cost_lo),('int6_activations',hi,cost_hi)]:
            train=[r for r in records if r['question_id']<=83]
            k=max(range(1,33),key=lambda k:evaluate(train,fixed(k),cost)['tokens_per_second'])
            chosen[label]={'k':k, 'train':compact(evaluate(train,fixed(k),cost)),
                'heldout':compact(evaluate([r for r in records if r['question_id']>83],fixed(k),cost))}
        counts={'both_correct':0,'rescued':0,'harmed':0,'both_wrong':0}
        for a,b in zip(lo,hi):
            for t,x,y in zip(a['target_tokens'],a['draft_argmax'],b['draft_argmax']):
                counts['both_correct' if x==t and y==t else 'rescued' if x!=t and y==t else 'harmed' if x==t else 'both_wrong']+=1
        result.append({'model':name,'comparison':'linear activation NF4 -> INT6; weights, attention and lm_head unchanged',
            'counts':counts,'selection':chosen,'draft_n1_ms':[cost_lo['draft_ms']['1'],cost_hi['draft_ms']['1']]})
    return result


def scale_isolation_experiment():
    path=ROOT/'voyager_out/eagle3_search_20260907/quantization_maps.json'
    SOURCES[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
    quant=Quantizer(path,'cpu')
    torch.manual_seed(2309)
    torch.set_num_threads(2)
    cases=[]
    for length in [1,31,63,64,65,127,128,129]:
        for magnitude in [1.,4.,16.,1000.]:
            for seed in range(8):
                prefix=torch.randn(1,1,length,16,dtype=torch.bfloat16)
                siblings=torch.randn(1,1,8,16,dtype=torch.bfloat16)*magnitude
                original=quant(prefix,axis=-2)
                unsafe=quant(torch.cat([prefix,siblings],dim=-2),axis=-2)[...,:length,:]
                # Token-local groups are independent of physical packing.
                token_local=quant(prefix,axis=-1)
                safe=quant(torch.cat([prefix,siblings],dim=-2),axis=-1)[...,:length,:]
                assert torch.equal(token_local,safe)
                weights=torch.softmax(torch.randn(length),0).to(torch.bfloat16)
                out0=(weights[:,None]*original[0,0]).sum(0)
                out1=(weights[:,None]*unsafe[0,0]).sum(0)
                cases.append({'prefix_tokens':length,'sibling_scale':magnitude,
                    'committed_values_changed':not torch.equal(original,unsafe),
                    'attention_output_changed':not torch.equal(out0,out1),
                    'token_local_invariant':True,'max_abs_output_change':float((out0-out1).abs().max())})
    # Full blocks immutable; raw tail cloned per branch. Fold only the accepted
    # logical path, at the exact same positions as the sequential reference.
    def append(cache, tokens):
        blocks, tail=cache
        blocks=list(blocks)
        tail=tail.clone()
        for token in tokens:
            tail=torch.cat([tail,token.unsqueeze(0)])
            if len(tail)==64:
                blocks.append(quant(tail,axis=0))
                tail=tail[:0].clone()
        return blocks,tail
    comparisons=0
    for n in [0,1,62,63,64,65,126,127,128]:
        tokens=torch.randn(n+40,16,dtype=torch.bfloat16)
        base=append(([],tokens[:0]),tokens[:n])
        for accepted in [0,1,2,7,16,32]:
            seq=append(([],tokens[:0]),tokens[:n+accepted])
            # Rejected sibling computed in a separate snapshot, then discarded.
            _=append(base,torch.full((40,16),1000,dtype=torch.bfloat16))
            transaction=append(base,tokens[n:n+accepted])
            assert len(seq[0])==len(transaction[0])
            assert all(torch.equal(x,y) for x,y in zip(seq[0],transaction[0]))
            assert torch.equal(seq[1],transaction[1])
            comparisons+=1
    return {'tensor_cases':len(cases),'cases':cases,
        'unsafe_committed_changes':sum(x['committed_values_changed'] for x in cases),
        'unsafe_output_changes':sum(x['attention_output_changed'] for x in cases),
        'token_local_invariance_passes':len(cases),'branch_commit_vs_sequential_passes':comparisons,
        'limitation':'Numerical/storage primitive only. Per-token grouping changes the quantizer; transaction test uses immutable full blocks and raw residuals. Neither is an end-to-end tree decoder.'}


def roofline_experiment():
    records,_=pair_data('qwama')
    train=[r for r in records if r['question_id']<=83]
    held=[r for r in records if r['question_id']>83]
    # Ideal dense-weight roofline; parameters and effective precision explicit.
    # Attention, padding, dequantization, synchronization excluded, not calibrated.
    result=[]
    for bits in [4,8,16]:
        for bandwidth in [32,64,256,1024]:
            for tops in [2.048,8.192,32.768,131.072]:
                def latency(p,n):
                    return 1000*max(p*bits/8/(bandwidth*1e9),2*p*n/(tops*1e12))
                costs={'target_ms':{str(n):latency(8e9,n) for n in range(1,34)},
                       'draft_ms':{str(n):latency(.5e9,n) for n in [1,2]}}
                k=max(range(1,33),key=lambda k:evaluate(train,fixed(k),costs)['tokens_per_second'])
                train_sd=evaluate(train,fixed(k),costs)
                row=evaluate(held,fixed(k),costs)
                use_sd=train_sd['speedup']>1.0
                ar_tok_s=1000/costs['target_ms']['1']
                result.append({'effective_weight_bits':bits,'bandwidth_gbs':bandwidth,'compute_tops':tops,
                    'ridge_positions':bits*tops*1000/(16*bandwidth),'selected_k':k if use_sd else 0,
                    'selected_mode':'SD' if use_sd else 'AR', 'best_sd_k':k,
                    'ar_tok_s':ar_tok_s,'heldout_tok_s':row['tokens_per_second'] if use_sd else ar_tok_s,
                    'heldout_speedup':row['speedup'] if use_sd else 1.0})
    return {'assumption':'Fixed observed quantized Qwama agreement across all precisions to isolate COST ONLY; ideal dense-weight roofline, not predicted accuracy or commercial hardware performance.', 'rows':result}


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    results={'boundary':boundary_experiment(),'precision_pairs':precision_pair_experiment(),
             'scale_isolation':scale_isolation_experiment(),'roofline':roofline_experiment()}
    results['provenance']={'sources_sha256':SOURCES,'seed':2309,
        'evidence_classes':['real saved model traces','saved compiler latency projections','new CPU quantizer experiments','analytical counterfactuals'],
        'selection':'81-83 train,84-85 held-out from new selection (historically used in earlier repo screens)'}
    (OUT/'experiments.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps({'boundary':[{'model':r['model'],'split':r['split'],'k':r['baseline']['policy']['k'],'gain_percent':r['gain_percent'],'budget_ms':r['additional_cost_budget_ms_per_ideal_step']} for r in results['boundary']],
        'scale_isolation':{k:v for k,v in results['scale_isolation'].items() if k!='cases'},
        'roofline_selected_k':sorted(set(r['selected_k'] for r in results['roofline']['rows']))},indent=2))


if __name__=='__main__':
    main()
