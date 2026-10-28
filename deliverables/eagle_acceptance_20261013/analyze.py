"""Offline EAGLE acceptance and cost audit. Does not run any neural inference."""
import argparse
from collections import Counter,defaultdict
import copy,csv,hashlib,json,math,os,sys
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--repo',type=Path,default=Path('/Users/rli7/Desktop/specDecoding'))
p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
a=p.parse_args();ROOT,OUT=a.repo,a.out
for d in ['data','figures']: (OUT/d).mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/eagle_analysis_mpl')
sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT))
from tools.summarize_eagle3_search import load_costs,price
from tools.standard_sd_search import interpolate
from tools.eagle3_search import TRAIN,HELDOUT
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white'})
LOG=ROOT/'run_logs/eagle3_search_20260907/eagle3_search_20260907'
CROOT=ROOT/'voyager_out/eagle3_search_20260907'
SPARE=OUT/'raw_spare_rows/spare_rows_20261004'
SOURCE=[];CHECKS=[]
def read(path):
    if path not in SOURCE:SOURCE.append(path)
    return json.loads(path.read_text())
def readl(path):
    SOURCE.append(path);return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
def csvout(name,rs):
    if not rs:return
    keys=list(dict.fromkeys(k for r in rs for k in r))
    with (OUT/'data'/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rs:w.writerow({k:json.dumps(v) if isinstance(v,(list,tuple,dict)) else v for k,v in r.items()})
def save(fig,name):
    fig.savefig(OUT/'figures'/f'{name}.png',dpi=180,bbox_inches='tight')
    fig.savefig(OUT/'figures'/f'{name}.svg',bbox_inches='tight');plt.close(fig)
def check_close(x,y,context):
    for field in ['tokens','steps','tokens_per_second','total_ms']:
        assert math.isclose(x[field],y[field],rel_tol=1e-10),(context,field,x[field],y[field])
    CHECKS.append(context)

comp=read(CROOT/'comparison.json')
old=read(ROOT/'voyager_out/followups_steps1_3_ctx512_20260816/comparison.json')
latest=read(ROOT/'research2/specmquant_20260929/experiments/spare_rows/neural.json')
valid=read(CROOT/'validation.json')
isolation=read(CROOT/'mask_isolation_diagnostic.json')
COSTS={prec:load_costs(CROOT,prec) for prec in ['sphinx_mixed','bf16','target_mixed']}
for cost in COSTS.values():
    for path in cost['sources']:
        path=Path(path)
        if path not in SOURCE:SOURCE.append(path)
sparecost=copy.deepcopy(COSTS['sphinx_mixed'])
anchor=read(ROOT/latest['carry_anchor'])
sparecost['carry'][str(anchor['width'])]=anchor['latency_ms']+sparecost.get('carry_logsoftmax_delta_ms',0)

def costs_for_row(r,c,us=10):
    n,d,k,b=r['nodes'],r['depth'],r['width'],r['appended']
    carry=0 if r['initial_carry'] else r['carry_width']
    byte_count=2*b*131072+(n+b)*3*4096*2+(d*k+carry)*4096*2+(1+d*k)*32000*2+n*128256*2
    return {'target_ms':interpolate(n,c['target']),
            'draft_frontier_ms':d*interpolate(k,c['frontier']),
            'draft_carry_ms':interpolate(carry,c['carry']) if carry else 0,
            'extra_transfer_ms':byte_count/32e6,
            'controller_ms':(r['candidate_pool']+n+r.get('bound_checks',0)*(n+1))*us/1000}

def aggregate(rs):
    n=len(rs);tok=sum(r['appended'] for r in rs);acc=tok-n
    hist=Counter(r['accepted'] for r in rs);nf=[r for r in rs if not r['final']]
    out={'tokens':tok,'steps':n,'draft_accepted':acc,'mean_accepted':acc/n,'mean_output':tok/n,
         'histogram':dict(sorted(hist.items())),'zero_accept_rate':hist[0]/n,
         'nonfinal_steps':len(nf),'nonfinal_histogram':dict(sorted(Counter(r['accepted'] for r in nf).items())),
         'nonfinal_zero_accept_rate':sum(r['accepted']==0 for r in nf)/len(nf),
         'max_accepted':max(hist),'verified_draft_nodes':sum(r['nodes']-1 for r in rs),
         'verified_positions':sum(r['nodes'] for r in rs)}
    out['unused_verified_drafts']=out['verified_draft_nodes']-acc
    out['node_utilization']=acc/out['verified_draft_nodes']
    if 'candidate_pool' in rs[0]:
        out.update(candidate_pool=sum(r['candidate_pool'] for r in rs),
                   frontier_rows=sum(r['draft_speculative_slots'] for r in rs),
                   frontier_calls=sum(r['depth'] for r in rs),
                   carry_rows=sum(r['carry_width'] for r in rs if not r['initial_carry']),
                   mean_tree_max_depth=sum(r['tree_max_depth'] for r in rs)/n,
                   nonfinal_global_depth_reach=sum(r['accepted']==r['tree_max_depth'] for r in nf)/len(nf),
                   lookup_added_at_visited_prefixes=sum(r.get('lookup_added_tokens',0) for r in rs),
                   lookup_rows=sum(r['nodes']-r.get('base_nodes',r['nodes']) for r in rs))
        out['pool_not_selected']=sum(r['candidate_pool']-(r.get('base_nodes',r['nodes'])-1) for r in rs)
        for f in ['target_ms','draft_frontier_ms','draft_carry_ms','extra_transfer_ms','controller_ms']:
            out[f]=sum(r[f] for r in rs)
        out['total_ms']=sum(out[f] for f in ['target_ms','draft_frontier_ms','draft_carry_ms','extra_transfer_ms','controller_ms'])
        out['tokens_per_second']=1000*tok/out['total_ms']
    assert sum(k*v for k,v in hist.items())==acc
    return out

DATA={};ROUNDS={};SUMMARY={};roundcsv=[];turncsv=[]
def ingest(dataset,path,cost,expected=None):
    data=read(path);rs=[]
    for rec in data['records']:
        offset=0
        for i,row in enumerate(rec['steps']):
            rr={**row,'dataset':dataset,'config':data['config']['name'],'question_id':rec['question_id'],
                'category':rec['category'],'split':'tuning' if rec['question_id'] in TRAIN else 'heldout',
                'offset':offset,'accepted':row['appended']-1,'final':i==len(rec['steps'])-1}
            rr.update(costs_for_row(row,cost));rr['total_ms']=sum(v for k,v in rr.items() if k.endswith('_ms'))
            assert row['prefix']==rec['prompt_tokens']+offset
            assert row['appended']>=1
            assert row['candidate_pool']==row['width']+row['depth']*row['width']**2
            if i:assert row['carry_width']==rec['steps'][i-1]['appended']
            rs.append(rr);offset+=row['appended']
        assert offset==len(rec['tokens'])
    DATA[dataset]=data;ROUNDS[dataset]=rs;SUMMARY[dataset]=aggregate(rs)
    for split in ['tuning','heldout']:
        sub=[r for r in rs if r['split']==split]
        if sub:SUMMARY[dataset][split]=aggregate(sub)
    priced=price(data['records'],cost)
    check_close(SUMMARY[dataset],priced,dataset+': original pricing function')
    if expected:check_close(SUMMARY[dataset],expected,dataset+': saved published result')
    for rec in data['records']:
        sub=[r for r in rs if r['question_id']==rec['question_id']]
        ar=aggregate(sub)
        turncsv.append({'dataset':dataset,'question_id':rec['question_id'],'category':rec['category'],
                        **{k:v for k,v in ar.items() if not isinstance(v,dict)}})
    roundcsv.extend(rs)
    return data

for candidate in comp['stages']['quant_final']['candidates']:
    name=candidate['config']['name']
    ingest('final/'+name,LOG/'quant_final'/f'{name}.json',COSTS['sphinx_mixed'],candidate['all'])
base_tokens={r['question_id']:r['tokens'] for r in DATA['final/N24_D5_K6']['records']}
assert all({r['question_id']:r['tokens'] for r in data['records']}==base_tokens for data in DATA.values())
CHECKS.append('All three final configurations replay identical target token IDs for all 12 questions')
for candidate in latest['candidates']:
    name=candidate['config']['name'];path=SPARE/f'{name}.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==candidate['source_sha256'],name
    d=ingest('october/'+name,path,sparecost,candidate['all'])
    assert all(r['tokens']==base_tokens[r['question_id']] for r in d['records'])
control=DATA['october/N24_D5_K6_control']['records']
assert control==DATA['final/N24_D5_K6']['records'] or all(x['steps']==y['steps'] and x['tokens']==y['tokens'] for x,y in zip(control,DATA['final/N24_D5_K6']['records']))
CHECKS.append('October control reproduces every original accepted block and step field')

# Official FP16 historical traces: block lengths only, no node identities.
official={};official_rows=[]
for method,nodes in [('eagle1',26),('eagle3',60)]:
    rs=[];turns=readl(ROOT/f'run_logs/modal/followups_20260816/{method}_official_limit20/eagle_traces.jsonl')
    for rec in turns:
        assert sum(rec['appended_widths'])==rec['generated_tokens'] and len(rec['appended_widths'])==rec['steps']
        offset=0
        for i,b in enumerate(rec['appended_widths']):
            rr={'dataset':'official/'+method,'question_id':rec['question_id'],'turn_index':rec['turn_index'],
                'category':rec['category'],'offset':offset,'appended':b,'accepted':b-1,'nodes':nodes,
                'final':i==len(rec['appended_widths'])-1}
            rs.append(rr);offset+=b
    s=aggregate(rs);expected=old['runs']['official_eagle1_512' if method=='eagle1' else 'official_eagle3']
    assert s['steps']==expected['steps'] and s['tokens']==expected['tokens']
    assert s['histogram']=={int(k)-1:v for k,v in expected['width_histogram'].items()}
    official[method]=s;official_rows.extend(rs);ROUNDS['official/'+method]=rs
    CHECKS.append(method+' official counts and acceptance histogram reproduce published totals')

histrows=[];survival=[]
for name,rs in ROUNDS.items():
    s=aggregate(rs)
    for length in range(s['max_accepted']+1):
        count=s['histogram'].get(length,0)
        histrows.append({'dataset':name,'accepted_length':length,'rounds':count,'round_fraction':count/s['steps'],
            'accepted_token_fraction':count*length/s['draft_accepted'],
            'nonfinal_rounds':s['nonfinal_histogram'].get(length,0)})
    nf=[r for r in rs if not r['final']]
    for depth in range(1,s['max_accepted']+1):
        hits=sum(r['accepted']>=depth for r in nf)
        survival.append({'dataset':name,'depth':depth,'nonfinal_rounds':len(nf),'rounds_reaching_depth':hits,
                         'unconditional_prefix_survival':hits/len(nf)})

# Original early-stop experiments, paired by request and exact accepted blocks.
boundrows=[]
for candidate in comp['stages']['quant_bound']['candidates']:
    name=candidate['config']['name'];orig=name.removesuffix('_bound')
    source=next(LOG/stage/f'{orig}.json' for stage in ['quant_oracle_screen','quant_refine'] if (LOG/stage/f'{orig}.json').exists())
    original=read(source);bound=read(LOG/'quant_bound'/f'{name}.json')
    skips=checks=direct=0
    for x,y in zip(original['records'],bound['records']):
        assert x['question_id']==y['question_id'] and x['tokens']==y['tokens']
        assert [s['appended'] for s in x['steps']]==[s['appended'] for s in y['steps']]
        skips+=sum(s['configured_depth']-s['depth'] for s in y['steps'])
        checks+=sum(s['bound_checks'] for s in y['steps'])
        direct+=sum(s['bound_tree_verified'] for s in y['steps'])
    for us in [0,10,50,100]:
        p0=price(original['records'],COSTS['sphinx_mixed'],us);p1=price(bound['records'],COSTS['sphinx_mixed'],us)
        if us==10:check_close(p1,candidate['all'],name+': saved early-stop result')
        boundrows.append({'config':orig,'controller_us':us,'skipped_frontier_calls':skips,'bound_checks':checks,
            'direct_tensor_comparisons':direct,'steps':p0['steps'],'tokens':p0['tokens'],
            'original_tps':p0['tokens_per_second'],'bound_tps':p1['tokens_per_second'],
            'gain_pct':100*(p1['tokens_per_second']/p0['tokens_per_second']-1),
            **{f+'_delta':p1[f]-p0[f] for f in ['draft_frontier_ms','controller_ms','extra_transfer_ms','total_ms']}})
assert sum(r['skipped_frontier_calls'] for r in boundrows if r['controller_us']==10)==valid['bound_saved_rounds']
CHECKS.append('All 11 early-stop variants reproduce identical accepted blocks; 233 expansions skipped')

# Controlled drafter-precision comparison: same quantized target tokens/features.
precisionrows=[]
for c in comp['stages']['bf16_draft_check']['candidates']:
    name=c['config']['name'];q=next(x for x in comp['stages']['quant_oracle_screen']['candidates'] if x['config']['name']==name)
    bdata=read(LOG/'bf16_draft_check'/f'{name}.json');qdata=read(LOG/'quant_oracle_screen'/f'{name}.json')
    assert all(x['tokens']==y['tokens'] and x['question_id']==y['question_id'] for x,y in zip(bdata['records'],qdata['records']))
    for tag,ref,d,prec in [('Quantized drafter',q,qdata,'sphinx_mixed'),('BF16 drafter',c,bdata,'target_mixed')]:
        calc=price(d['records'],COSTS[prec]);check_close(calc,ref['all'],name+': '+tag)
        precisionrows.append({'config':name,'drafter':tag,'tokens':calc['tokens'],'steps':calc['steps'],
            'mean_accepted':calc['tokens_per_step']-1,'tokens_per_second':calc['tokens_per_second'],
            'target_ms':calc['target_ms'],'draft_ms':calc['draft_frontier_ms']+calc['draft_carry_ms']})

# Repetition and contextual-depth diagnostics on the common quantized target stream.
repeat=[];depthusage=[];bycategory=[]
for rec in DATA['final/N24_D5_K6']['records']:
    seen=set();repeated=0
    for i in range(3,len(rec['tokens'])):
        gram=tuple(rec['tokens'][i-3:i+1]);repeated+=gram in seen;seen.add(gram)
    repeat.append({'question_id':rec['question_id'],'category':rec['category'],'positions':len(rec['tokens'])-3,
                   'repeated_fourgram_positions':repeated,'repeat_fraction':repeated/(len(rec['tokens'])-3)})
for name,rs in ROUNDS.items():
    if name.startswith('official/'):continue
    for depth in sorted({r['tree_max_depth'] for r in rs}):
        for accept in sorted({r['accepted'] for r in rs}):
            count=sum(r['tree_max_depth']==depth and r['accepted']==accept for r in rs)
            if count:depthusage.append({'dataset':name,'global_tree_max_depth':depth,'accepted':accept,'rounds':count})
    for category in sorted({r['category'] for r in rs}):
        s=aggregate([r for r in rs if r['category']==category]);bycategory.append({'dataset':name,'category':category,
            'tokens':s['tokens'],'steps':s['steps'],'mean_accepted':s['mean_accepted'],'tokens_per_second':s['tokens_per_second']})

COL=['#2776ba','#d17732','#229982','#8b5ea3']
finalnames=['final/N60_D5_K10','final/N24_D5_K6','final/N28_D5_K6']
labels=['60 / 5 / 10','24 / 5 / 6 selected','28 / 5 / 6 alternate']
def draw_hist(ax,names,labels,token_weight=False,maxx=None):
    maxx=maxx if maxx is not None else max(max(r['accepted'] for r in ROUNDS[n]) for n in names)
    x=np.arange(maxx+1);width=.8/len(names)
    for j,(name,label) in enumerate(zip(names,labels)):
        s=aggregate(ROUNDS[name]);h=s['histogram'];den=s['draft_accepted'] if token_weight else s['steps']
        values=[100*h.get(int(k),0)*(k if token_weight else 1)/den for k in x]
        ax.bar(x+(j-(len(names)-1)/2)*width,values,width*.94,color=COL[j],label=f"{label} (n={s['steps']}, mean={s['mean_accepted']:.2f})")
    ax.set_xticks(x);ax.set_xlabel('Accepted draft tokens; target root excluded')
    ax.set_ylabel('% of accepted tokens' if token_weight else '% of verification rounds');ax.grid(axis='y',alpha=.17)

fig,axes=plt.subplots(2,2,figsize=(15,10))
for i,weighted in enumerate([False,True]):
    draw_hist(axes[i,0],['official/eagle1','official/eagle3'],['Official EAGLE-1','Official EAGLE-3'],weighted)
    draw_hist(axes[i,1],finalnames,labels,weighted)
axes[0,0].set_title('Historical FP16 runs — different target models',loc='left')
axes[0,1].set_title('Quantized EAGLE-3 — matched 1,820-token replay',loc='left')
axes[0,0].legend(fontsize=8);axes[0,1].legend(fontsize=8)
fig.suptitle('EAGLE accepted-length frequency and useful-token contribution',fontsize=17,fontweight='bold')
fig.text(.01,-.012,'All rounds shown; final blocks can be length/EOS censored. One target-supplied root is emitted per round. N / D / K = verification positions / expansion rounds / frontier width.',fontsize=10)
fig.tight_layout();save(fig,'01_accepted_length_frequency')

fig,axes=plt.subplots(1,2,figsize=(14,5.8))
fields=[('candidate_pool','Candidates scored'),('verified_draft_nodes','Draft nodes verified'),('draft_accepted','Draft tokens accepted')]
x=np.arange(3)
for j,name in enumerate(finalnames[:2]):
    s=SUMMARY[name];vals=[s[f] for f,l in fields]
    axes[0].bar(x+(j-.5)*.34,vals,width=.32,color=COL[j],label=labels[j])
    for xx,v in zip(x+(j-.5)*.34,vals):axes[0].text(xx,v*1.12,f'{v:,}',ha='center',fontsize=9)
axes[0].set_yscale('log');axes[0].set_ylim(600,450000);axes[0].set_xticks(x,[l for f,l in fields]);axes[0].set_ylabel('Counts over the same 1,820 output tokens (log scale)')
axes[0].legend();axes[0].set_title('Where proposals are discarded')
bottom=np.zeros(3);costfields=[('target_ms','Target','#2776ba'),('draft_frontier_ms','Draft expansion','#d17732'),('draft_carry_ms','Accepted-feature carry','#229982'),('controller_ms','Controller','#8b5ea3'),('extra_transfer_ms','Transfer','#8994a2')]
for f,label,color in costfields:
    vals=np.array([SUMMARY[n][f]/1820 for n in finalnames]);axes[1].bar(x,vals,bottom=bottom,label=label,color=color);bottom+=vals
for xx,n in zip(x,finalnames):axes[1].text(xx,bottom[xx]+.7,f"{SUMMARY[n]['tokens_per_second']:.2f} tok/s",ha='center',fontsize=9)
axes[1].set_xticks(x,['60/5/10','24/5/6','28/5/6']);axes[1].set_ylabel('Modeled ms / output token');axes[1].set_ylim(0,65)
axes[1].set_title('Lower node counts reduce verifier cost');axes[1].legend(fontsize=8,loc='upper right',ncol=2)
fig.suptitle('A smaller tree accepts fewer drafts, but costs less per output token',fontsize=16,fontweight='bold')
fig.text(.01,-.015,'Candidate scores, neural frontier rows and verification nodes are different units of work. No inference timing is inferred from candidate counts alone.',fontsize=10)
fig.tight_layout();save(fig,'02_candidate_work_and_cost')

fig,axes=plt.subplots(2,2,figsize=(14,10))
for j,n in enumerate(finalnames[:2]):
    rs=[r for r in ROUNDS[n] if not r['final']];x=np.arange(1,7)
    axes[0,0].plot(x,[100*sum(r['accepted']>=d for r in rs)/len(rs) for d in x],'o-',color=COL[j],label=labels[j])
axes[0,0].set_xticks(x);axes[0,0].set_xlabel('Accepted draft depth reached');axes[0,0].set_ylabel('% of nonfinal rounds');axes[0,0].set_title('Observed prefix survival');axes[0,0].legend(fontsize=9)
e1=ROUNDS['official/eagle1'];capacity=[4,8,8,3,2];x=np.arange(1,6)
axes[0,1].bar(x-.18,capacity,width=.36,color='#a8b7c7',label='Nodes offered at this depth')
used=[sum(r['accepted']>=d for r in e1)/len(e1) for d in x]
axes[0,1].bar(x+.18,used,width=.36,color=COL[0],label='Accepted nodes / round')
axes[0,1].set_xticks(x);axes[0,1].set_ylabel('Nodes / round');axes[0,1].set_xlabel('Draft depth');axes[0,1].set_title('EAGLE-1 static depth allocation');axes[0,1].legend(fontsize=8)
for ax,n,title in zip(axes[1],finalnames[:2],labels[:2]):
    rs=[r for r in ROUNDS[n] if not r['final']];m=np.zeros((4,7),int)
    for r in rs:m[r['tree_max_depth']-3,r['accepted']]+=1
    im=ax.imshow(m,cmap='Blues',aspect='auto',vmin=0)
    for yy in range(4):
        for xx in range(7):
            if m[yy,xx]:ax.text(xx,yy,str(m[yy,xx]),ha='center',va='center',color='white' if m[yy,xx]>m.max()*.6 else '#203047')
    ax.set_yticks(range(4),range(3,7));ax.set_xticks(range(7));ax.set_xlabel('Actual draft tokens accepted');ax.set_ylabel('Deepest node anywhere in selected tree');ax.set_title(title+' — nonfinal round counts')
fig.suptitle('Depth is observable; the identities of the chosen branches were not logged',fontsize=16,fontweight='bold')
fig.text(.01,-.01,'Stopping before the global maximum does not prove rejection: the chosen path may end at a shallower leaf. Exact node/rank utilization cannot be reconstructed.',fontsize=10)
fig.tight_layout();save(fig,'03_depth_usage')

fig,axes=plt.subplots(1,2,figsize=(15,5.5))
turnlookup={n:{r['question_id']:r for r in turncsv if r['dataset']==n} for n in finalnames}
qs=sorted(turnlookup[finalnames[0]])
gains=[100*(turnlookup[finalnames[1]][q]['tokens_per_second']/turnlookup[finalnames[0]][q]['tokens_per_second']-1) for q in qs]
axes[0].bar(range(len(qs)),gains,color=['#229982' if x>=0 else '#c65345' for x in gains]);axes[0].axhline(0,c='#45515f',lw=.8)
axes[0].set_xticks(range(len(qs)),[f'{q}\n'+('tune' if q in TRAIN else 'held') for q in qs],fontsize=8)
axes[0].set_ylabel('24-position vs 60-position throughput gain (%)');axes[0].set_title('Paired per-question effect')
cats=['writing','roleplay','reasoning','math','coding','extraction'];x=np.arange(6)
for j,n in enumerate(finalnames[:2]):
    vals=[next(r['mean_accepted'] for r in bycategory if r['dataset']==n and r['category']==c) for c in cats]
    axes[1].bar(x+(j-.5)*.34,vals,width=.32,label=labels[j],color=COL[j])
axes[1].set_xticks(x,cats,rotation=25,ha='right');axes[1].set_ylabel('Mean draft tokens accepted / round');axes[1].set_title('Agreement depends strongly on prompt type');axes[1].legend(fontsize=8)
fig.suptitle('The selected compact tree wins overall, with substantial prompt variation',fontsize=16,fontweight='bold')
fig.text(.01,-.025,'Only one tuning and one held-out question per category; natural end-of-sequence creates unequal output lengths. Aggregate speed is total tokens / total modeled time.',fontsize=10)
fig.tight_layout();save(fig,'04_prompt_and_category_effects')

newnames=['october/N24_D5_K6_control','october/N24_D9_K4','october/N24_D13_K4_spine','october/N24_D5_K6_longcopy60']
newlabels=['Control depth 5','Depth 9','Depth 13, reserved spine','Control + long copies']
fig,axes=plt.subplots(2,1,figsize=(14,9))
draw_hist(axes[0],newnames,newlabels,maxx=14);axes[0].legend(fontsize=8);axes[0].set_title('October matched experiments — all 1,820 output tokens')
names=['N24_D5_K6_control','N24_D9_K4','N24_D9_K4_spine','N24_D13_K4','N24_D13_K4_spine','N24_D5_K6_longcopy60']
pretty=['Control\nD5/K6','D9/K4','D9/K4\nspine','D13/K4','D13/K4\nspine','Control\n+ copy'];x=np.arange(len(names));bottom=np.zeros(len(names))
for f,label,color in costfields:
    vals=np.array([SUMMARY['october/'+n][f]/1820 for n in names]);axes[1].bar(x,vals,bottom=bottom,label=label,color=color);bottom+=vals
for i,n in enumerate(names):axes[1].text(i,bottom[i]+.6,f"{SUMMARY['october/'+n]['tokens_per_second']:.2f} tok/s",ha='center',fontsize=9)
axes[1].set_xticks(x,pretty);axes[1].set_ylim(0,max(bottom)*1.15);axes[1].set_ylabel('Modeled ms / output token');axes[1].legend(fontsize=8,ncol=3,loc='upper left')
fig.suptitle('Deeper trees produce occasional long accepts, but the extra work loses overall',fontsize=16,fontweight='bold')
fig.text(.01,-.012,'Raw October files retrieved from Modal and verified against all ten saved SHA-256 hashes. Lookup/spine-selection CPU overhead is omitted in the original cost model.',fontsize=10)
fig.tight_layout();save(fig,'05_deeper_trees_and_copying')

fig,axes=plt.subplots(1,2,figsize=(15,6))
bound10=[r for r in boundrows if r['controller_us']==10];names=[r['config'] for r in bound10];y=np.arange(len(names))
axes[0].barh(y,[r['skipped_frontier_calls'] for r in bound10],color='#2776ba');axes[0].set_yticks(y,names);axes[0].invert_yaxis();axes[0].set_xlabel('Draft frontier calls skipped');axes[0].set_title('Exact bound: accepted blocks stay identical')
for j,us in enumerate([0,10,50]):
    vals=[next(r['gain_pct'] for r in boundrows if r['config']==n and r['controller_us']==us) for n in names]
    axes[1].plot(vals,y,'o-',color=COL[j],label=f'{us} µs per controller item')
axes[1].set_yticks(y,names);axes[1].invert_yaxis();axes[1].axvline(0,c='#444',lw=.8);axes[1].set_xlabel('Throughput gain from bound stopping (%)');axes[1].set_title('Savings depend on controller overhead');axes[1].legend(fontsize=8)
fig.suptitle('Early stopping saves expansions, but selected depth 5 gains too little',fontsize=16,fontweight='bold')
fig.tight_layout();save(fig,'06_exact_early_stopping')

fig,axes=plt.subplots(1,2,figsize=(13,5.4));configs=list(dict.fromkeys(r['config'] for r in precisionrows));x=np.arange(len(configs))
for j,tag in enumerate(['Quantized drafter','BF16 drafter']):
    for ax,field in zip(axes,['mean_accepted','tokens_per_second']):
        vals=[next(r[field] for r in precisionrows if r['config']==c and r['drafter']==tag) for c in configs]
        ax.bar(x+(j-.5)*.34,vals,width=.32,color=COL[j],label=tag)
        for xx,v in zip(x+(j-.5)*.34,vals):ax.text(xx,v+.07 if field=='mean_accepted' else v+.2,f'{v:.2f}',ha='center',fontsize=9)
        ax.set_xticks(x,[c.replace('N','').replace('_D','/').replace('_K','/') for c in configs])
axes[0].set_ylabel('Mean accepted drafts / round');axes[1].set_ylabel('Projected tokens / second');axes[0].set_ylim(0,5);axes[1].set_ylim(0,24);axes[0].legend(fontsize=9)
fig.suptitle('BF16 drafting does not earn back its higher cost on matched target features',fontsize=16,fontweight='bold')
fig.text(.01,-.015,'Six tuning questions, 602 identical target tokens. Target precision and references are held fixed; only drafter precision and its cost change.',fontsize=10)
fig.tight_layout();save(fig,'07_drafter_precision')

fig,axes=plt.subplots(1,2,figsize=(14,5.5))
screen=comp['stages']['quant_oracle_screen']['candidates']+comp['stages']['quant_refine']['candidates']
static=[c for c in screen if 'adaptive' not in c['config']]
sc=axes[0].scatter([c['config']['nodes'] for c in static],[c['all']['tokens_per_second'] for c in static],
    c=[c['config']['depth'] for c in static],s=60,cmap='viridis',edgecolors='white')
fig.colorbar(sc,ax=axes[0],label='Expansion rounds D');axes[0].set_xlabel('Verification positions N (includes root)');axes[0].set_ylabel('Projected tokens / second');axes[0].set_title('Original static topology screen')
for cfg in ['N8_D6_K1','N12_D10_K1','N24_D5_K6','N60_D5_K10']:
    c=next(c for c in static if c['config']['name']==cfg)
    axes[0].annotate(cfg,(c['config']['nodes'],c['all']['tokens_per_second']),xytext=(-5,5) if cfg=='N60_D5_K10' else (4,5),textcoords='offset points',fontsize=8,ha='right' if cfg=='N60_D5_K10' else 'left')
for n,color in [('october/N24_D5_K6_control',COL[0]),('october/N24_D9_K4',COL[1]),('october/N24_D13_K4_spine',COL[2])]:
    rs=[r for r in ROUNDS[n] if not r['final']];maxd=max(r['tree_max_depth'] for r in rs);x=np.arange(1,maxd+1)
    axes[1].plot(x,[100*sum(r['accepted']>=d for r in rs)/len(rs) for d in x],'o-',c=color,label=n.split('/')[1])
axes[1].set_xlabel('Accepted draft depth reached');axes[1].set_ylabel('% of nonfinal rounds');axes[1].set_xticks(range(1,15));axes[1].legend(fontsize=8);axes[1].set_title('Long paths trade away shorter successful prefixes')
fig.suptitle('Useful depth and verification width have to be optimized together',fontsize=16,fontweight='bold')
fig.tight_layout();save(fig,'08_topology_and_depth_tradeoff')

csvout('all_rounds.csv',roundcsv+official_rows)
csvout('accepted_length_frequency.csv',histrows)
csvout('prefix_survival.csv',survival)
csvout('depth_usage.csv',depthusage)
csvout('per_question.csv',turncsv)
csvout('category_results.csv',bycategory)
csvout('early_stopping.csv',boundrows)
csvout('drafter_precision.csv',precisionrows)
csvout('target_repetition.csv',repeat)
csvout('summary.csv',[{'dataset':n,**{k:v for k,v in s.items() if not isinstance(v,dict)}} for n,s in SUMMARY.items()])
csvout('official_historical_summary.csv',[{'method':n,**{k:v for k,v in s.items() if not isinstance(v,dict)}} for n,s in official.items()])
csvout('fidelity_checks.csv',valid['full_tree'])
csvout('topology_screen.csv',[{'config':c['config']['name'],**c['config'],'tokens':c['all']['tokens'],
    'steps':c['all']['steps'],'mean_accepted':c['all']['tokens_per_step']-1,'tokens_per_second':c['all']['tokens_per_second']} for c in screen])
result={'official':official,'datasets':SUMMARY,'validation':valid,'mask_isolation':isolation,
    'heldout_bootstrap95':comp['heldout_paired_bootstrap_95_percent'],
    'repetition_fraction':sum(r['repeated_fourgram_positions'] for r in repeat)/sum(r['positions'] for r in repeat),
    'original_historical_results':[r for r in old['results'] if 'eagle' in r['method']],
    'original_historical_agreement':{k:v for k,v in old['agreement_checks'].items() if 'eagle' in k}}
(OUT/'data/summary.json').write_text(json.dumps(result,indent=2)+'\n')
for file in ['tools/eagle3_search.py','tools/summarize_eagle3_search.py','tools/eagle3_early_stop.py',
             'tools/run_official_eagle_mtbench.py','tools/spare_rows_search.py',
             'scratch/eagle3_search_20260907/EAGLE/eagle/model/choices.py']:
    SOURCE.append(ROOT/file)
manifest={'source_files':[{'path':str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p.relative_to(OUT)),
    'location':'repo' if p.is_relative_to(ROOT) else 'artifact',
    'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in SOURCE],
    'checks':CHECKS,'new_model_inference':False,
    'limits':['No node IDs or parent/rank paths were saved; no exact branch heatmap can be reconstructed.',
              'Oracle proposal replay does not validate quantized target tree execution.',
              'Historical official FP16 runs and modern mixed-precision oracle runs are different workloads/cost bases.']}
(OUT/'data/manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Reproduced',len(CHECKS),'saved totals/accounting checks. Eight PNG/SVG charts generated.')
for n in finalnames+newnames:
    s=SUMMARY[n];print(n,{k:s[k] for k in ['steps','mean_accepted','zero_accept_rate','node_utilization','tokens_per_second']})
