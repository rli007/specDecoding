"""Check output-position effects and a causal late-output draft cap locally."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.standard_sd_search import choose_budget,cap_budget,update_state,interpolate,evaluate,write_json


def tail_cap(records,policy,costs,after,maximum):
    sums=Counter()
    for r in records:
        state={'budget':policy.get('initial',8),'agreement':.5};offset=0
        while offset<len(r['target_tokens']):
            prefix=len(r['prompt_ids'])+offset
            requested=choose_budget(policy,r['draft_confidence'][offset],state)
            if offset>=after:requested=min(requested,maximum)
            k=cap_budget(requested,prefix,len(r['target_tokens'])-offset,r['target_residual_length'])
            accepted=0
            while accepted<k and r['draft_argmax'][offset+accepted]==r['target_tokens'][offset+accepted]:accepted+=1
            catchup=0 if offset+accepted+1==len(r['target_tokens']) else (2 if k and accepted==k else 1)
            seq=bool(catchup==2 and (prefix+accepted-1)%r['draft_residual_length']==r['draft_residual_length']-1)
            sums['target_ms']+=interpolate(k+1,costs['target_ms'])
            sums['draft_ms']+=max(0,k-1)*costs['draft_ms']['1']
            if catchup:sums['draft_ms']+=2*costs['draft_ms']['1'] if seq else interpolate(catchup,costs['draft_ms'])
            sums['steps']+=1;sums['tokens']+=accepted+1
            update_state(policy,state,k,accepted);offset+=accepted+1
    total=sums['target_ms']+sums['draft_ms']
    return {**sums,'total_ms':total,'tokens_per_second':1000*sums['tokens']/total}


def main():
    result={}
    for key in ('jack160','llama1b'):
        ref=json.loads((ROOT/f'voyager_out/standard_sd_search_20260907/policy_search/{key}_mxnf4_int6/summary.json').read_text())
        records=json.loads(Path(ref['source']).read_text())['records']
        policy,costs=ref['training_selected']['policy'],ref['costs']
        baseline=evaluate(records,policy,costs)
        control=tail_cap(records,policy,costs,100000,32)
        assert control['steps']==baseline['steps']
        assert abs(control['total_ms']-baseline['total_ms'])<1e-6
        windows=[]
        for start in (0,128,256,384):
            counts=Counter()
            for r in records:
                for i in range(start,min(start+128,len(r['target_tokens']))):
                    counts['positions']+=1;counts['matches']+=r['draft_argmax'][i]==r['target_tokens'][i]
                    counts['confidence_sum']+=r['draft_confidence'][i]
                    # A previously observed identical four-token output suffix.
                    if i>=4:
                        suffix=r['target_tokens'][i-3:i+1]
                        counts['repeated_fourgram']+=any(r['target_tokens'][j:j+4]==suffix for j in range(i-3))
            windows.append({'start':start,'end':start+127,**counts,
                            'agreement':counts['matches']/counts['positions'],
                            'mean_confidence':counts['confidence_sum']/counts['positions'],
                            'repeated_fourgram_fraction':counts['repeated_fourgram']/counts['positions']})
        caps=[]
        for after in (128,256):
            for maximum in (4,8,12):
                row=tail_cap(records,policy,costs,after,maximum)
                caps.append({'after':after,'maximum':maximum,**row})
        result[key]={'baseline_tok_s':baseline['tokens_per_second'],'windows':windows,'late_caps':caps}
        print(key,'windows',[(r['start'],round(r['agreement'],3),round(r['repeated_fourgram_fraction'],3)) for r in windows])
        print('late caps',[(r['after'],r['maximum'],round(r['tokens_per_second'],3)) for r in caps])
    write_json(ROOT/'voyager_out/standard_sd_stopping_20260907/output_position.json',result)


if __name__=='__main__':main()
