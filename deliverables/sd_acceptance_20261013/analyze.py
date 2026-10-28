"""Reproduce acceptance/work accounting from frozen SD and rank-tree traces.

No models are run. Uses the original cache guards, policies and confirmed costs.
Usage: python analyze.py --repo /path/to/specDecoding --out /path/to/output
"""
import argparse
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

p = argparse.ArgumentParser()
p.add_argument('--repo', type=Path, default=Path('/Users/rli7/Desktop/specDecoding'))
p.add_argument('--out', type=Path, default=Path(__file__).resolve().parent)
args = p.parse_args()
ROOT, OUT = args.repo, args.out
OUT.mkdir(parents=True, exist_ok=True)
(OUT / 'figures').mkdir(exist_ok=True)
(OUT / 'data').mkdir(exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', '/private/tmp/sd_acceptance_mpl')
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
from tools import standard_sd_search as chain
from tools import standard_sd_tree_search as tree
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'figure.facecolor': 'white', 'axes.titleweight': 'bold',
                     'savefig.facecolor': 'white'})
COLORS = {'fixed': '#8997a8', 'chain': '#2776ba', 'hybrid': '#cf722c',
          'tree': '#229982', 'accepted': '#2776ba', 'unused': '#dd9261'}
LABELS = {'jack160': 'Llama-2 7B / JackFram 160M',
          'jack68': 'Llama-2 7B / JackFram 68M',
          'llama1b': 'Llama-3.1 8B / Llama-3.2 1B'}
SHORT = {'jack160': '7B / 160M', 'jack68': '7B / 68M', 'llama1b': '8B / 1B'}
VARIANTS = ['fixed', 'chain', 'hybrid', 'tree']
NAMES = {'fixed': 'Fixed SD', 'chain': 'Adaptive SD', 'hybrid': 'Selected hybrid',
         'tree': 'Same tree, always on'}
comparison_path = ROOT / 'voyager_out/standard_sd_tree_search_20260907/comparison.json'
comparison = json.loads(comparison_path.read_text())
sources = [comparison_path, ROOT/'tools/standard_sd_search.py', ROOT/'tools/standard_sd_tree_search.py']
records_by_key = {}
rows_by_key = {}
summary = {}
all_rounds = []
node_rows = []
ablation_rows = []
node_ablation_rows = []
depth_rows = []
rank_rows = []
counterfactual_rows = []
diverse_rows = []
early_rows = []
miss_rows = []
extension_rows = []
repetition_rows = []

def csv_out(name, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (OUT/'data'/name).open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v) if isinstance(v,(list,dict,tuple)) else v for k,v in row.items()})

def saved_fig(fig, name):
    fig.savefig(OUT/'figures'/f'{name}.png', dpi=190, bbox_inches='tight')
    fig.savefig(OUT/'figures'/f'{name}.svg', bbox_inches='tight')
    plt.close(fig)

def accepted_path(rec, row):
    return tuple(rec['target_ranks'][row['offset']:row['offset']+row['accepted']])

def stage_costs(row, costs, is_chain=False):
    t = chain.interpolate(row['nodes']+1, costs['target_ms'])
    d = sum(chain.interpolate(w,costs['draft_ms']) for w in row['frontiers'])
    if row['catchup']:
        d += (2*float(costs['draft_ms']['1']) if row['sequential_catchup']
              else chain.interpolate(row['catchup'],costs['draft_ms']))
    g = s = 0
    if not is_chain and row['branching_parents']:
        g = 2*(row['accepted']*costs['target_kv_bytes_per_token']+
               row['draft_committed']*costs['draft_kv_bytes_per_token'])/32e6
        s = row['branching_parents']*costs['draft_vocab_size']*2/32e6 + row['nodes']*.01
    return t,d,g,s

def describe_round(rec, row, mode, selected_paths):
    row = dict(row)
    a, off = row['accepted'], row['offset']
    row['mode'] = mode
    row['question_id'] = rec['question_id']
    row['turn_index'] = rec['turn_index']
    row['split'] = 'tuning' if rec['question_id']<=83 else 'heldout'
    row['accepted_path'] = accepted_path(rec,row)
    row['active_depth'] = max(map(len,row['active']),default=0)
    row['unused_nodes'] = row['nodes'] - a
    row['guard_zero'] = row['nodes']==0
    row['confidence'] = rec['draft_confidence'][off]
    row['next_rank'] = rec['target_ranks'][off+a]
    path = row['accepted_path']
    active = set(row['active'])
    internal = {p[:-1] for p in active}
    candidate = path+(row['next_rank'],)
    remaining = len(rec['target_tokens'])-off
    if not active:
        cause = 'end_guard' if remaining==1 else 'cache_guard'
    elif candidate in selected_paths and candidate not in active:
        cause = 'output_cap' if len(candidate)>remaining-1 else 'cache_cap'
    elif path and path not in internal:
        cause = 'leaf_or_budget'
    else:
        cause = 'rank_not_offered'
    row['stop_cause'] = cause
    row['off_spine_accepted'] = sum(any(r>1 for r in path[:i]) for i in range(1,a+1))
    row['side_path_used'] = row['off_spine_accepted']>0
    row['draft_forward_positions'] = sum(row['frontiers'])+row['catchup']
    return row

def simulate_variant(key, variant, records):
    ref = comparison[key]
    paths = tree.normalize(ref['selected']['paths'])
    rows = []
    for rec in records:
        if variant in ('fixed','chain'):
            pol = ref['chain_controls']['best_fixed' if variant=='fixed' else 'training_selected']['policy']
            for old in chain.simulate_turn(rec,pol):
                row = {**old,'nodes':old['k'],'active':tuple((1,)*i for i in range(1,old['k']+1)),
                       'frontiers':(1,)*old['draft_decode_calls'],'catchup':old['draft_catchup_width'],
                       'branching_parents':0,'draft_committed':min(old['accepted'],max(0,old['k']-1))}
                selected = {(1,)*i for i in range(1,int(old['requested'])+1)}
                row=describe_round(rec,row,'chain',selected)
                row['first_wrong'] = int(old['accepted']<old['k'])
                row['invalidated_tail'] = max(0,old['k']-old['accepted']-1)
                row['is_full_active_chain'] = bool(old['k'] and old['accepted']==old['k'])
                rows.append(row)
        else:
            adaptive=ref['selected'].get('adaptive') if variant=='hybrid' else None
            for row in tree.simulate(rec,paths,adaptive):
                is_chain=bool(adaptive and rec['draft_top_probabilities'][row['offset']][0]>=adaptive['threshold'])
                selected = ({(1,)*i for i in range(1,row['chain_budget']+1)} if is_chain else set(paths))
                rows.append(describe_round(rec,row,'chain' if is_chain else 'tree',selected))
    for row in rows:
        row['model']=key
        row['variant']=variant
        row['target_ms'],row['draft_ms'],row['gather_ms'],row['selection_ms']=stage_costs(row,ref['costs'],variant in ('fixed','chain'))
        row['total_ms']=sum(row[f'{s}_ms'] for s in ('target','draft','gather','selection'))
    return rows

def summarize(rows):
    n=len(rows); toks=sum(r['appended'] for r in rows); acc=sum(r['accepted'] for r in rows)
    proposed=sum(r['nodes'] for r in rows); zeros=sum(r['guard_zero'] for r in rows)
    out={'tokens':toks,'steps':n,'accepted':acc,'target_supplied':n,
         'mean_accepted':acc/n,'tokens_per_step':toks/n,
         'proposed_nodes':proposed,'unused_nodes':proposed-acc,
         'utilization':acc/proposed if proposed else 0,
         'zero_accepted':sum(r['accepted']==0 for r in rows),
         'guard_only_rounds':zeros,
         'zero_accept_nonempty':sum(r['accepted']==0 and r['nodes']>0 for r in rows)/(n-zeros),
         'draft_forward_positions':sum(r['draft_forward_positions'] for r in rows),
         'target_positions':proposed+n,
         'stop_causes':dict(Counter(r['stop_cause'] for r in rows)),
         'histogram':dict(sorted(Counter(r['accepted'] for r in rows).items())),
         'first_wrong':sum(r.get('first_wrong',0) for r in rows),
         'invalidated_tail':sum(r.get('invalidated_tail',0) for r in rows)}
    for s in ['target','draft','gather','selection','total']:
        out[f'{s}_ms']=sum(r[f'{s}_ms'] for r in rows)
    out['tokens_per_second']=1000*toks/out['total_ms']
    assert acc+n==toks
    assert sum(out['histogram'].values())==n
    return out

def eval_tree(records, paths, key, adaptive):
    return tree.evaluate(records,tree.normalize(paths),comparison[key]['costs'],adaptive)

for key, ref in comparison.items():
    rank_path=next(ROOT.glob(f'run_logs/standard_sd_tree_search_20260907/**/{key}/ranks.json'))
    sources.append(rank_path)
    raw=json.loads(rank_path.read_text())
    assert raw['status']=='complete' and raw['prior_argmax_mismatches']==0
    records=raw['records']; records_by_key[key]=records
    assert all((r==1)==(a==t) for rec in records for r,a,t in zip(rec['target_ranks'],rec['draft_argmax'],rec['target_tokens']))
    repeat_stats=defaultdict(Counter)
    for rec in records:
        seen=set()
        for i in range(3,len(rec['target_tokens'])):
            gram=tuple(rec['target_tokens'][i-3:i+1]);repeated=gram in seen;seen.add(gram)
            for horizon in ['all','first128' if i<128 else 'after128']:
                c=repeat_stats[horizon]
                c['positions']+=1;c['repeated_positions']+=repeated
                c['repeated_top1']+=repeated and rec['target_ranks'][i]==1
                c['novel_top1']+=not repeated and rec['target_ranks'][i]==1
    for horizon,st in repeat_stats.items():
        repetition_rows.append({'model':key,'horizon':horizon,**st,
            'repeat_fraction':st['repeated_positions']/st['positions'],
            'top1_repeated':st['repeated_top1']/st['repeated_positions'],
            'top1_novel':st['novel_top1']/(st['positions']-st['repeated_positions'])})
    summary[key]={}; rows_by_key[key]={}
    for variant in VARIANTS:
        rows=simulate_variant(key,variant,records)
        rows_by_key[key][variant]=rows
        all_rounds.extend(rows)
        info=summarize(rows)
        expected=(ref['chain_controls']['best_fixed' if variant=='fixed' else 'training_selected']['all']
                  if variant in ('fixed','chain') else ref['selected']['all'] if variant=='hybrid' else None)
        if expected:
            for field in ['tokens','steps','total_ms','tokens_per_second']:
                assert math.isclose(info[field],expected[field],rel_tol=1e-10), (key,variant,field)
        info['splits']={split:summarize([r for r in rows if r['split']==split]) for split in ['tuning','heldout']}
        summary[key][variant]=info
        early=[{**rec,'target_tokens':rec['target_tokens'][:128]} for rec in records]
        er=summarize(simulate_variant(key,variant,early))
        early_rows.append({'model':key,'variant':variant,'tokens_per_second':er['tokens_per_second'],
                           'mean_accepted':er['mean_accepted'],'steps':er['steps']})
    paths=tree.normalize(ref['selected']['paths'])
    adaptive=ref['selected']['adaptive']
    pure_tree_rows=[r for r in rows_by_key[key]['hybrid'] if r['mode']=='tree']
    summary[key]['tree_mode']=summarize(pure_tree_rows)
    summary[key]['tree_mode']['side_path_rounds']=sum(r['side_path_used'] for r in pure_tree_rows)
    summary[key]['tree_mode']['off_spine_accepted']=sum(r['off_spine_accepted'] for r in pure_tree_rows)
    summary[key]['tree_mode']['chain_mode_rounds']=sum(r['mode']=='chain' for r in rows_by_key[key]['hybrid'])
    for path in paths:
        exposure=sum(path in r['active'] for r in pure_tree_rows)
        opportunity=sum(path in r['active'] and r['accepted_path'][:len(path)-1]==path[:-1]
                        and r['accepted']>=len(path)-1 for r in pure_tree_rows)
        hits=sum(r['accepted_path'][:len(path)]==path and r['accepted']>=len(path) for r in pure_tree_rows)
        rr={'model':key,'path':'.'.join(map(str,path)),'depth':len(path),'last_rank':path[-1],
            'side_node':any(x>1 for x in path),'exposed':exposure,'parent_reached':opportunity,
            'accepted':hits,'accept_per_exposure':hits/exposure if exposure else 0,
            'accept_per_parent':hits/opportunity if opportunity else None}
        for split in ['tuning','heldout']:
            sr=[r for r in pure_tree_rows if r['split']==split]
            rr[split+'_accepted']=sum(r['accepted_path'][:len(path)]==path and r['accepted']>=len(path) for r in sr)
        node_rows.append(rr)
    for variant in VARIANTS:
        rows=rows_by_key[key][variant]
        for depth in range(1,max(r['active_depth'] for r in rows)+1):
            eligible=[r for r in rows if r['active_depth']>=depth]
            # At-risk means the accepted parent exists AND has an offered child.
            risk=[r for r in eligible if r['accepted']>=depth-1 and any(p[:-1]==r['accepted_path'][:depth-1] and len(p)==depth for p in r['active'])]
            hits=sum(r['accepted']>=depth for r in rows)
            depth_rows.append({'model':key,'variant':variant,'depth':depth,'offered_rounds':len(eligible),
                               'at_risk_rounds':len(risk),'accepted':hits,
                               'conditional_accept':hits/len(risk) if risk else None})
    ranks=Counter(x for r in records for x in r['target_ranks'])
    for rank,hits in sorted(ranks.items()):
        rank_rows.append({'model':key,'rank':rank,'count':hits,'fraction':hits/5120})
    # Same-prefix comparison: exactly the active tree's main spine; then full allowed spine.
    lookup={(r['question_id'],r['turn_index']):r for r in records}
    full_spine={p for p in paths if all(x==1 for x in p)}
    gains=Counter(); clamp_loss=0
    for row in pure_tree_rows:
        rec=lookup[(row['question_id'],row['turn_index'])]
        a=0
        active=set(row['active'])
        while (1,)*(a+1) in active and rec['target_ranks'][row['offset']+a]==1:
            a+=1
        gains[row['accepted']-a]+=1
        remaining=len(rec['target_tokens'])-row['offset']
        safe_spine=tree.active_tree(tuple(p for p in paths if p in full_spine),row['prefix_length'],remaining,rec['target_residual_length'])
        b=0
        while (1,)*(b+1) in safe_spine and rec['target_ranks'][row['offset']+b]==1:
            b+=1
        clamp_loss+=max(0,b-a)
        counterfactual_rows.append({'model':key,'question_id':row['question_id'],'turn_index':row['turn_index'],
            'offset':row['offset'],'actual_accepted':row['accepted'],'same_active_spine_accepted':a,
            'branch_rescue_tokens':row['accepted']-a,'safe_spine_accepted':b,
            'tree_slot_depth_loss':max(0,b-a)})
    summary[key]['tree_mode']['same_start_rescue_histogram']=dict(gains)
    summary[key]['tree_mode']['same_start_rescue_tokens']=sum(k*v for k,v in gains.items())
    summary[key]['tree_mode']['same_start_capacity_spine_loss']=clamp_loss
    # Full replay ablations: resegment rounds and update the original controller normally.
    variants={'original':paths,'spine_only':[p for p in paths if all(x==1 for x in p)],
              'drop_rank3_plus':[p for p in paths if max(p)<3]}
    if key=='jack160':
        variants['cap_tree_spine_at_4']=[p for p in paths if p[:5]!=(1,)*5]
    first_sides=sorted({p[:next(i for i,x in enumerate(p) if x>1)+1] for p in paths if any(x>1 for x in p)})
    for side in first_sides:
        variants['remove_subtree_'+'.'.join(map(str,side))]=[p for p in paths if p[:len(side)]!=side]
    for name,keep in variants.items():
        for split,recs in [('all',records),('tuning',[r for r in records if r['question_id']<=83]),
                           ('heldout',[r for r in records if r['question_id']>=84]),
                           ('first128',[{**r,'target_tokens':r['target_tokens'][:128]} for r in records])]:
            ev=eval_tree(recs,keep,key,adaptive)
            ablation_rows.append({'model':key,'ablation':name,'split':split,'nodes':len(keep),
                                 'steps':ev['steps'],'tokens_per_second':ev['tokens_per_second'],'total_ms':ev['total_ms']})
    misses=Counter()
    for row in pure_tree_rows:
        if row['stop_cause'] in ['rank_not_offered','leaf_or_budget']:
            missing=row['accepted_path']+(row['next_rank'],)
            misses[(missing,row['stop_cause'],row['split'])]+=1
    for (path,cause,split),count in misses.items():
        miss_rows.append({'model':key,'missing_path':'.'.join(map(str,path)),
                          'depth':len(path),'stop_cause':cause,'split':split,'count':count})
    counts=Counter()
    for (path,cause,split),count in misses.items():
        if max(path)<=8 and path not in paths and (path[:-1] in paths or len(path)==1):
            counts[path]+=count
    for path,count in counts.most_common(10):
        for split,subset in [('all',records),('heldout',[r for r in records if r['question_id']>=84])]:
            ev=eval_tree(subset,list(paths)+[path],key,adaptive)
            base=ref['selected']['all' if split=='all' else 'heldout']['tokens_per_second']
            extension_rows.append({'model':key,'added_path':'.'.join(map(str,path)),
                                    'observed_stops':count,'split':split,
                                    'tokens_per_second':ev['tokens_per_second'],
                                    'gain_pct':100*(ev['tokens_per_second']/base-1)})
    for path in paths:
        keep=[p for p in paths if p[:len(path)]!=path]
        if not keep:
            continue
        ev=eval_tree(records,keep,key,adaptive)
        node_ablation_rows.append({'model':key,'removed_subtree':'.'.join(map(str,path)),
            'nodes_removed':len(paths)-len(keep),'tokens_per_second':ev['tokens_per_second'],
            'gain_pct':100*(ev['tokens_per_second']/ref['selected']['all']['tokens_per_second']-1)})
    # Paired per-question changes: five clusters, do not treat 1,000 rounds as independent samples.
    paired=[]
    for q in sorted({r['question_id'] for r in records}):
        vals={v:summarize([r for r in rows_by_key[key][v] if r['question_id']==q]) for v in ['chain','hybrid']}
        paired.append({'question_id':q,'chain_tps':vals['chain']['tokens_per_second'],
                       'hybrid_tps':vals['hybrid']['tokens_per_second'],
                       'gain_pct':100*(vals['hybrid']['tokens_per_second']/vals['chain']['tokens_per_second']-1)})
    summary[key]['per_question']=paired
    assert sum(r['accepted'] for r in node_rows if r['model']==key)==summary[key]['tree_mode']['accepted']
    for v in ['fixed','chain']:
        assert summary[key][v]['first_wrong']+summary[key][v]['invalidated_tail']==summary[key][v]['unused_nodes']

# Separate diverse follow-up: no top-k tree traces exist for this set.
for key in ['jack160','llama1b']:
    source=next(ROOT.glob(f'run_logs/standard_sd_search_20260908/diverse5/**/{key}*diverse5/agreement.json'))
    sources.append(source)
    recs=json.loads(source.read_text())['records']
    for variant in ['fixed','chain']:
        pol=comparison[key]['chain_controls']['best_fixed' if variant=='fixed' else 'training_selected']['policy']
        for category in ['all']+sorted({r['category'] for r in recs}):
            subset=[r for r in recs if category=='all' or r['category']==category]
            for horizon in [128,512]:
                truncated=[{**r,'target_tokens':r['target_tokens'][:horizon]} for r in subset]
                ev=chain.evaluate(truncated,pol,comparison[key]['costs'])
                diverse_rows.append({'model':key,'variant':variant,'category':category,'horizon':horizon,
                                      'tokens_per_second':ev['tokens_per_second'],
                                      'mean_accepted':ev['tokens_per_step']-1,'steps':ev['steps']})

# Figures: discrete histograms show normalized frequencies and retain guard-only zeroes.
fig, axes=plt.subplots(3,2,figsize=(15,12),gridspec_kw={'width_ratios':[1.6,1]})
for i,key in enumerate(comparison):
    ax=axes[i,0]
    for j,v in enumerate(['fixed','chain','hybrid']):
        h=summary[key][v]['histogram'];n=summary[key][v]['steps']
        xs=np.arange(33)
        ax.bar(xs+(j-1)*.25,[h.get(int(x),0)/n*100 for x in xs],width=.24,color=COLORS[v],
               label=f"{NAMES[v]}"+(f" (k={comparison[key]['chain_controls']['best_fixed']['policy']['k']})" if v=='fixed' else '')+f": mean {summary[key][v]['mean_accepted']:.2f}, n={n}")
    ax.set_title(LABELS[key],loc='left');ax.set_xlim(-.8,32.7);ax.set_xticks(range(0,33,2))
    ax.set_xlabel('Accepted draft tokens per verification (bonus/correction excluded)')
    ax.set_ylabel('% of all verification rounds');ax.legend(fontsize=8);ax.grid(axis='y',alpha=.18)
    ax=axes[i,1]
    for v in ['fixed','chain','hybrid']:
        h=summary[key][v]['histogram'];n=summary[key][v]['accepted']
        bins=[(0,0),(1,3),(4,7),(8,15),(16,32)]
        values=[sum(k*count for k,count in h.items() if lo<=k<=hi)/n*100 for lo,hi in bins]
        ax.plot(range(5),values,'o-',color=COLORS[v],label=NAMES[v])
    ax.set_xticks(range(5),['0','1–3','4–7','8–15','16–32']);ax.set_xlabel('Accepted length bucket')
    ax.set_ylabel('% of accepted tokens contributed');ax.set_title('Where accepted tokens come from',loc='left')
    ax.grid(axis='y',alpha=.18)
fig.suptitle('Accepted length frequency — matched writing traces',fontsize=18,fontweight='bold',y=1.01)
fig.text(.01,-.006,'Each model pair: 5 questions × 2 turns × 512 output tokens. Zero includes cache/end guard rounds. Orange is the selected hybrid policy.',fontsize=10)
fig.tight_layout();saved_fig(fig,'01_accepted_length_frequency')

fig,axes=plt.subplots(1,3,figsize=(16,5.7))
for ax,key in zip(axes,comparison):
    vs=VARIANTS;ys=np.arange(len(vs))
    acc=np.array([summary[key][v]['accepted']/5120*1000 for v in vs])
    wasted=np.array([summary[key][v]['unused_nodes']/5120*1000 for v in vs])
    ax.barh(ys,acc,color=COLORS['accepted'],label='Accepted draft nodes')
    ax.barh(ys,wasted,left=acc,color=COLORS['unused'],label='Unused draft nodes')
    for y,v in enumerate(vs):
        s=summary[key][v]
        ax.text(acc[y]+wasted[y]+30,y,f"{s['utilization']:.1%} used",va='center',fontsize=9)
    ax.set_yticks(ys,[NAMES[v] for v in vs]);ax.invert_yaxis();ax.set_title(SHORT[key])
    ax.set_xlabel('Proposed nodes per 1,000 output tokens');ax.grid(axis='x',alpha=.15)
    ax.set_xlim(0,max(acc+wasted)*1.34)
axes[0].legend(loc='lower left',bbox_to_anchor=(0,-.30),ncol=2)
fig.suptitle('Proposal utilization: wider trees buy alternatives, but most nodes are unused',fontsize=16,fontweight='bold')
fig.text(.02,-.04,'Unused tree nodes include legitimate alternatives; they are not independent rejection events. One extra target-supplied token is emitted each round.',fontsize=10)
fig.tight_layout();saved_fig(fig,'02_proposal_utilization')

fig,axes=plt.subplots(2,3,figsize=(15,9))
for i,key in enumerate(comparison):
    ax=axes[0,i];vs=VARIANTS;x=np.arange(4);bottom=np.zeros(4)
    for field,label,color in [('target_ms','Target verification','#2776ba'),('draft_ms','Draft incl. catch-up','#cf722c'),
                              ('gather_ms','KV gather','#745daa'),('selection_ms','Selection/controller','#229982')]:
        vals=np.array([summary[key][v][field]/5120 for v in vs]);ax.bar(x,vals,bottom=bottom,label=label,color=color);bottom+=vals
    for j,v in enumerate(vs):ax.text(j,bottom[j]+.7,f"{summary[key][v]['tokens_per_second']:.2f}\ntok/s",ha='center',fontsize=9)
    ax.set_ylim(0,max(bottom)*1.22);ax.set_xticks(x,['Fixed\nSD','Adaptive\nSD','Selected\nhybrid','Always\ntree'])
    ax.set_title(SHORT[key]);ax.set_ylabel('Modeled milliseconds / output token');ax.grid(axis='y',alpha=.15)
    ax=axes[1,i]
    vals=summary[key]['per_question'];colors=['#229982' if x['gain_pct']>=0 else '#c95345' for x in vals]
    ax.bar(range(5),[x['gain_pct'] for x in vals],color=colors)
    ax.set_xticks(range(5),[f"Q{x['question_id']}\n"+('tuning' if x['question_id']<=83 else 'held-out') for x in vals])
    ax.axhline(0,color='#444',lw=.8);ax.set_ylabel('Hybrid vs adaptive SD throughput change (%)')
    ax.set_title('Paired question-level effect');ax.grid(axis='y',alpha=.15)
fig.legend(*axes[0,0].get_legend_handles_labels(),fontsize=9,loc='upper center',bbox_to_anchor=(.5,.953),ncol=4,frameon=False)
fig.suptitle('Token gain is only useful if it outweighs verification and drafting work',fontsize=16,fontweight='bold')
fig.text(.01,-.01,'Costs reuse confirmed Sphinx anchors; excludes prefill and unmodeled runtime costs. These are throughput projections, not measured GPU or silicon speed.',fontsize=10)
fig.tight_layout(rect=(0,0,1,.94));saved_fig(fig,'03_costs_and_question_effects')

# Tree diagrams: edge rank, node acceptance/exposure, only actual tree-mode rounds.
for key in comparison:
    paths=tree.normalize(comparison[key]['selected']['paths']);stats={tuple(map(int,x['path'].split('.'))):x for x in node_rows if x['model']==key}
    children=defaultdict(list)
    for path in paths:children[path[:-1]].append(path)
    positions={};cursor=[0]
    def locate(path):
        if not children[path]:positions[path]=cursor[0];cursor[0]+=1
        else:
            for child in sorted(children[path]):locate(child)
            positions[path]=sum(positions[c] for c in children[path])/len(children[path])
    locate(())
    depth=max(map(len,paths));fig,ax=plt.subplots(figsize=(max(12,depth*1.05),max(6.5,cursor[0]*1.05)))
    cmap=plt.get_cmap('YlGnBu')
    for path in paths:
        parent=path[:-1];s=stats[path];pct=s['accept_per_exposure']
        ax.plot([len(parent),len(path)],[positions[parent],positions[path]],color='#b4bdc7',lw=1.5,zorder=1)
        ax.text(len(path)-.38,(positions[parent]+positions[path])/2-.12,f'r{path[-1]}',fontsize=8,color='#536174')
        ax.scatter([len(path)],[positions[path]],s=1600,c=[cmap(.10+.85*pct)],edgecolor='#426079',lw=.6,zorder=2)
        ax.text(len(path),positions[path],f"{s['accepted']}/{s['exposed']}\n{pct:.0%}",ha='center',va='center',fontsize=8,
                color='white' if pct>.5 else '#132332',zorder=3)
    ax.scatter([0],[positions[()]],s=1700,c='#304258');ax.text(0,positions[()],'Prefix',ha='center',va='center',color='white')
    ax.set_xlim(-.7,depth+.65);ax.set_ylim(-.9,cursor[0]-.1);ax.invert_yaxis();ax.set_yticks([])
    ax.set_xticks(range(depth+1));ax.set_xlabel('Draft depth; edge labels give token rank under that parent')
    ax.set_title(f"{LABELS[key]} — selected tree branch utilization",loc='left',fontsize=15,pad=26)
    fig.text(.02,.012,'Node = accepted / actually proposed, then utilization %. Only tree-mode rounds; hybrid chain rounds are excluded. Darker = used more often.',fontsize=10)
    for spine in ax.spines.values():spine.set_visible(False)
    fig.tight_layout(rect=(0,.04,1,1));saved_fig(fig,f'04_tree_usage_{key}')

fig,axes=plt.subplots(1,3,figsize=(16,6))
for ax,key in zip(axes,comparison):
    vals=[r for r in node_rows if r['model']==key and r['side_node']]
    vals.sort(key=lambda r:r['accepted'],reverse=True)
    y=np.arange(len(vals));ax.barh(y,[r['accepted'] for r in vals],color='#cf722c')
    for i,r in enumerate(vals):
        ax.text(r['accepted']+.7,i,f"{r['accept_per_exposure']:.1%} used; {r['accept_per_parent'] or 0:.0%} | parent",fontsize=8,va='center')
    ax.set_yticks(y,[r['path'] for r in vals]);ax.invert_yaxis();ax.set_title(SHORT[key]);ax.set_xlabel('Accepted tokens from side nodes')
    ax.set_xlim(0,max(r['accepted'] for r in vals)*2.0);ax.grid(axis='x',alpha=.15)
fig.suptitle('Which side nodes contribute? Absolute yield and conditional acceptance differ',fontsize=16,fontweight='bold')
fig.text(.01,-.02,'Path 1.2.1 = first-ranked token, then second-ranked token, then first-ranked token. “| parent” conditions on reaching the parent while this node is offered.',fontsize=10)
fig.tight_layout();saved_fig(fig,'05_side_node_contributions')

fig,axes=plt.subplots(1,3,figsize=(16,5.5))
for ax,key in zip(axes,comparison):
    base={s:next(r['tokens_per_second'] for r in ablation_rows if r['model']==key and r['ablation']=='original' and r['split']==s) for s in ['all','heldout']}
    names=list(dict.fromkeys(r['ablation'] for r in ablation_rows if r['model']==key and r['ablation']!='original'))
    y=np.arange(len(names))
    for j,split in enumerate(['all','heldout']):
        vals=[100*(next(r['tokens_per_second'] for r in ablation_rows if r['model']==key and r['ablation']==n and r['split']==split)/base[split]-1) for n in names]
        ax.barh(y+(j-.5)*.34,vals,height=.32,label='All questions' if split=='all' else 'Held-out',color='#2776ba' if split=='all' else '#cf722c')
    ax.set_yticks(y,[n.replace('remove_subtree_','Remove ').replace('spine_only','Remove all sides').replace('drop_rank3_plus','Remove rank 3+').replace('cap_tree_spine_at_4','Cap tree spine at 4') for n in names])
    ax.axvline(0,color='#444',lw=.8);ax.invert_yaxis();ax.set_xlabel('Throughput change vs original hybrid (%)')
    ax.set_title(SHORT[key]);ax.grid(axis='x',alpha=.15)
axes[0].legend(loc='lower right');fig.suptitle('Branch-removal diagnostics — full replay with controller updates',fontsize=16,fontweight='bold')
fig.text(.01,-.025,'Positive = removing the branch helps on these traces. Exploratory ablations reuse evaluation data and do not establish a newly validated policy.',fontsize=10)
fig.tight_layout();saved_fig(fig,'06_branch_removal_ablation')

fig,axes=plt.subplots(1,2,figsize=(13,5.5))
for ax,key in zip(axes,['jack160','llama1b']):
    groups=['Writing\nfirst 128','Writing\nfull 512','Diverse\nfirst 128','Diverse\nfull 512'];x=np.arange(4)
    for j,v in enumerate(['fixed','chain']):
        vals=[next(r['tokens_per_second'] for r in early_rows if r['model']==key and r['variant']==v),summary[key][v]['tokens_per_second']]
        vals += [next(r['tokens_per_second'] for r in diverse_rows if r['model']==key and r['variant']==v and r['category']=='all' and r['horizon']==h) for h in [128,512]]
        ax.bar(x+(j-.5)*.32,vals,width=.3,color=COLORS[v],label=NAMES[v])
        for xx,val in zip(x+(j-.5)*.32,vals):ax.text(xx,val+.3,f'{val:.1f}',ha='center',fontsize=9)
    ax.set_xticks(x,groups);ax.set_ylim(0,40);ax.set_ylabel('Projected tokens / second');ax.set_title(SHORT[key]);ax.grid(axis='y',alpha=.15)
axes[0].legend();fig.suptitle('Long continuations and workload choice materially change the apparent gains',fontsize=16,fontweight='bold')
fig.text(.01,-.02,'Frozen policies replayed without retuning. First-128 runs reapply the output cap; they are not slices of full-512 round histories. Diverse set has no tree rank traces.',fontsize=10)
fig.tight_layout();saved_fig(fig,'07_horizon_and_diverse_workload')

fig,axes=plt.subplots(1,3,figsize=(15,5.5))
cause_colors={'rank_not_offered':'#c95345','leaf_or_budget':'#2776ba','cache_cap':'#ccac66',
              'cache_guard':'#9c8d78','output_cap':'#71a492','end_guard':'#bad0c6'}
cause_labels={'rank_not_offered':'Next rank not offered','leaf_or_budget':'Leaf / budget exhausted',
              'cache_cap':'Cache cap stops path','cache_guard':'Cache guard: no drafts',
              'output_cap':'Output cap stops path','end_guard':'End guard: no drafts'}
for ax,key in zip(axes,comparison):
    ys=np.arange(3);left=np.zeros(3)
    for cause in cause_colors:
        vals=np.array([summary[key][v]['stop_causes'].get(cause,0)/summary[key][v]['steps']*100 for v in ['chain','hybrid','tree_mode']])
        ax.barh(ys,vals,left=left,color=cause_colors[cause],label=cause_labels[cause]);left+=vals
    ax.set_yticks(ys,['Adaptive SD','Selected hybrid','Tree-mode subset']);ax.invert_yaxis()
    ax.set_xlim(0,100);ax.set_xlabel('% of verification rounds');ax.set_title(SHORT[key])
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,-.035),fontsize=9)
fig.suptitle('Why did acceptance stop? Rejection, planned leaves and guards are different',fontsize=15,fontweight='bold')
fig.tight_layout(rect=(0,.09,1,1));saved_fig(fig,'08_stop_causes')

csv_out('rounds.csv',all_rounds)
csv_out('node_usage.csv',node_rows)
csv_out('branch_ablations.csv',ablation_rows)
csv_out('all_node_subtree_ablations.csv',node_ablation_rows)
csv_out('depth_survival.csv',depth_rows)
csv_out('target_rank_frequencies.csv',rank_rows)
csv_out('same_prefix_branch_rescue.csv',counterfactual_rows)
csv_out('diverse_followup.csv',diverse_rows)
csv_out('first128.csv',early_rows)
csv_out('tree_missing_edges.csv',miss_rows)
csv_out('exploratory_single_node_extensions.csv',extension_rows)
csv_out('repetition_diagnostics.csv',repetition_rows)
csv_out('policy_summary.csv',[{'model':key,'variant':v,**{k:val for k,val in summary[key][v].items() if not isinstance(val,dict)}} for key in comparison for v in VARIANTS])
hist=[]
for key in comparison:
    for v in VARIANTS:
        for k in range(33):
            s=summary[key][v];n=s['histogram'].get(k,0)
            hist.append({'model':key,'variant':v,'accepted_length':k,'round_count':n,'round_fraction':n/s['steps'],
                         'accepted_tokens':k*n,'accepted_token_fraction':k*n/s['accepted']})
csv_out('accepted_length_frequency.csv',hist)
(OUT/'data'/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
manifest={'source_files':[{ 'path':str(p.relative_to(ROOT)), 'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in sources],
          'validation':'All frozen fixed, adaptive chain and selected hybrid tokens, steps, modeled cost and throughput reproduce saved comparison within 1e-10 relative tolerance.',
          'scope':'Existing greedy sequential target traces and rank replay; no new model runs; projected hardware cost.',
          'definitions':{'accepted_length':'Draft tokens only. Output per round = accepted length + 1 target-supplied token.',
                         'tree_utilization':'Accepted nodes / proposed nodes; unchosen siblings are unused alternatives, not independent rejects.',
                         'node_parent_acceptance':'Node accepted / rounds where node is offered and its parent is reached.',
                         'guard_zero':'No speculative candidates offered because of cache/output boundary; excluded from nonempty zero-accept rate.'}}
(OUT/'data'/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({k:{v:{f:summary[k][v][f] for f in ['steps','mean_accepted','proposed_nodes','utilization','guard_only_rounds','tokens_per_second']} for v in VARIANTS} for k in comparison},indent=2))
print('Artifacts written to',OUT)
