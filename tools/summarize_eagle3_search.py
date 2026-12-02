"""Price actual EAGLE-3 round traces and choose only on tuning questions."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tools.eagle3_search import TARGET,TRAIN,HELDOUT,write_json
from tools.standard_sd_search import interpolate


def load_costs(root,precision='sphinx_mixed'):
    if precision.startswith('bf16'):precision='bf16'
    draft_dir='draft_bf16' if precision in ('bf16','target_mixed') else 'draft_int6'
    target_dir='target_mixed' if precision in ('target_mixed','sphinx_mixed') else 'target_bf16'
    result={'target':{},'carry':{},'frontier':{},'sources':[]}
    for kind,directory in [('target',target_dir),('carry',draft_dir),('frontier',draft_dir)]:
        pattern='N*/summary.json' if kind=='target' else f'{kind}*/summary.json'
        for path in Path(root,directory).glob(pattern):
            data=json.loads(path.read_text())
            n=data['tokens'] if kind=='target' else data['width']
            result[kind][str(n)]=data['extrapolated_full_model_ms'] if kind=='target' else data['latency_ms']
            result['sources'].append(str(path))
        if not result[kind]:raise ValueError(f'No {kind} costs')
    # The head's log-softmax is needed for cumulative tree scores. Direct
    # probes measure its small incremental latency; frontiers scale by rows.
    for kind,width in [('carry',1),('frontier',6)]:
        path=Path(root,'logsoftmax_probe',f'{kind}{width}','summary.json')
        baseline=Path(root,'draft_int6',f'{kind}{width}','summary.json')
        if path.exists():
            delta=max(0,json.loads(path.read_text())['latency_ms']-json.loads(baseline.read_text())['latency_ms'])
            for n in result[kind]:result[kind][n]+=delta*(int(n)/width if kind=='frontier' else 1)
            result['sources'].append(str(path))
            result[kind+'_logsoftmax_delta_ms']=delta
    return result


def price(records,costs,controller_us=10):
    sums=Counter()
    turns=[]
    for record in records:
        local=Counter()
        for row in record['steps']:
            n,d,k=row['nodes'],row['depth'],row['width']
            local['target_ms']+=interpolate(n,costs['target'])
            local['draft_frontier_ms']+=d*interpolate(k,costs['frontier'])
            if not row['initial_carry']:
                local['draft_carry_ms']+=interpolate(row['carry_width'],costs['carry'])
            # Gather target KV; export/reload three target-layer features;
            # gather embeddings; scan draft and target logits for selection.
            b=row['appended']
            byte_count=(2*b*131072 + (n+b)*3*4096*2
                        +(d*k+(0 if row['initial_carry'] else row['carry_width']))*4096*2
                        +(1+d*k)*32000*2 + n*128256*2)
            local['extra_transfer_ms']+=byte_count/32e6
            local['controller_ms']+=(row['candidate_pool']+n+row.get('bound_checks',0)*(n+1))*controller_us/1000
            local['tokens']+=b
            local['steps']+=1
        assert local['tokens']==len(record['tokens'])
        elapsed=sum(v for k,v in local.items() if k.endswith('_ms'))
        turns.append({'question_id':record['question_id'],'category':record['category'],
                      **dict(local),'total_ms':elapsed,'tokens_per_second':1000*local['tokens']/elapsed})
        sums.update(local)
    if not sums:return None
    elapsed=sum(v for k,v in sums.items() if k.endswith('_ms'))
    return {**dict(sums),'total_ms':elapsed,'tokens_per_second':1000*sums['tokens']/elapsed,
            'tokens_per_step':sums['tokens']/sums['steps'],
            'speedup':sums['tokens']*float(costs['target']['1'])/elapsed,
            'controller_us_per_pool_item':controller_us,'turns':turns}


def summarize(stage,cost_root):
    rows=[]
    for path in sorted(Path(stage).glob('*.json')):
        data=json.loads(path.read_text())
        if not isinstance(data,dict) or data.get('status')!='complete' or 'records' not in data:continue
        # Cost tables and transfer sizes are compiled for the Llama target only (tools/sd_targets.py).
        if data.get('target',TARGET)!=TARGET:
            raise ValueError(f"{path} is a {data['target']} trace; the cost tables are for {TARGET} only")
        costs=load_costs(cost_root,data['precision'])
        records=data['records']
        row={'config':data['config'],'precision':data['precision'],
             'oracle_replay':data.get('oracle_replay',False),'source':str(path),
             'all':price(records,costs),
             'training':price([r for r in records if r['question_id'] in TRAIN],costs),
             'heldout':price([r for r in records if r['question_id'] in HELDOUT],costs),
             'greedy_equal_turns':sum(r['greedy_equal'] for r in records),'turns':len(records)}
        row['sensitivity']={str(us):price(records,costs,us)['tokens_per_second'] for us in (0,10,50,100)}
        rows.append(row)
    rows.sort(key=lambda r:r['training']['tokens_per_second'] if r['training'] else -1,reverse=True)
    return {'stage':str(stage),'candidates':rows,'training_selected':rows[0]['config'] if rows else None}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--stage',type=Path,required=True)
    p.add_argument('--cost-root',type=Path,default=ROOT/'voyager_out/eagle3_search_20260907')
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=summarize(args.stage,args.cost_root)
    write_json(args.output,result)
    for row in result['candidates']:
        print(row['config']['name'],round(row['all']['tokens_per_second'],3),
              round(row['all']['tokens_per_step'],3),row['greedy_equal_turns'],row['turns'])


if __name__=='__main__':main()
