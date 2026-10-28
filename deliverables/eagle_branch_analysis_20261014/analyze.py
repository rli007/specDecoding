"""Branch-level audit of offline-replayed EAGLE-3 draft trees. Does not run any neural inference.

Input: tools/eagle3_tree_replay.py outputs (one record per round with the full
K + D*K^2 candidate pool, frontier rows, selected tree and accepted path), plus
the original oracle traces and compiler cost anchors used by the Oct 13 audit.
"""
import argparse,bisect,csv,hashlib,json,os,random,struct,sys
from collections import Counter,defaultdict
from pathlib import Path

p=argparse.ArgumentParser()
p.add_argument('--repo',type=Path,default=Path('/Users/rli7/Desktop/specDecoding'))
p.add_argument('--out',type=Path,default=Path(__file__).resolve().parent)
a=p.parse_args();ROOT,OUT=a.repo,a.out
for d in ['data','figures']:(OUT/d).mkdir(parents=True,exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/eagle_analysis_mpl')
sys.dont_write_bytecode=True;sys.path.insert(0,str(ROOT))
from tools.summarize_eagle3_search import load_costs
from tools.standard_sd_search import interpolate
from tools.eagle3_search import TRAIN
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,
    'axes.spines.right':False,'axes.titleweight':'bold','figure.facecolor':'white','savefig.facecolor':'white'})
REPLAY=ROOT/'run_logs/eagle3_tree_replay_20261014'
TRACE=ROOT/'run_logs/eagle3_search_20260907/eagle3_search_20260907/quant_final'
CROOT=ROOT/'voyager_out/eagle3_search_20260907'
CONFIGS=['N60_D5_K10','N24_D5_K6','N28_D5_K6']
LABEL={'N60_D5_K10':'60 / 5 / 10','N24_D5_K6':'24 / 5 / 6 selected','N28_D5_K6':'28 / 5 / 6 alternate'}
COLOR={'N60_D5_K10':'#2776ba','N24_D5_K6':'#d17732','N28_D5_K6':'#229982'}
CATS=['writing','roleplay','reasoning','math','coding','extraction']
FATES=['accepted','sibling_of_accepted','at_stop_position','under_rejected_parent','beyond_reference']
ROWFATES=['produced_accepted_child','children_verified_none_accepted','in_tree_zero_yield','outside_tree']
STOPS=['full_depth','budget_cut','beam_cut','drafter_miss','reference_end']
NEAR=2  # BF16 ULPs counted as a numerically fragile decision
SOURCE=[];CHECKS=[]

def read(path):
    if path not in SOURCE:SOURCE.append(path)
    return json.loads(path.read_text())
def csvout(name,rs):
    keys=list(dict.fromkeys(k for r in rs for k in r))
    with (OUT/'data'/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader()
        for r in rs:w.writerow({k:json.dumps(v) if isinstance(v,(list,tuple,dict)) else v for k,v in r.items()})
def save(fig,name):
    fig.savefig(OUT/'figures'/f'{name}.png',dpi=180,bbox_inches='tight')
    fig.savefig(OUT/'figures'/f'{name}.svg',bbox_inches='tight');plt.close(fig)

def bf16(v):
    """Ordinal of the nearest BF16 value: adjacent BF16 numbers differ by exactly 1 (one ULP)."""
    b=struct.unpack('<I',struct.pack('<f',v))[0]
    b=(b+0x7fff+((b>>16)&1))>>16
    return -(b&0x7fff) if b&0x8000 else b
def bf16_value(o):
    return struct.unpack('<f',struct.pack('<I',((-o)|0x8000 if o<0 else o)<<16))[0]

def build_tree(sel,parent):
    """Official EAGLE parent mapping (cnets.topK_genrate): searchsorted over the sorted selected
    pool indices. A child selected without its parent (a BF16 score tie) is grafted onto the
    next selected index, exactly as the official verifier would see it."""
    s=sorted(sel);eff={j:-1 if parent[j]<0 else s[bisect.bisect_left(s,parent[j])] for j in s}
    kids=defaultdict(list)
    for j in s:kids[eff[j]].append(j)
    return eff,kids

def longest_match(kids,tok,ref):
    """Accepted pool-index path: the longest root path whose tokens follow the reference stream."""
    best=[]
    def walk(node,path):
        nonlocal best
        if len(path)>len(best):best=path
        d=len(path)+1
        if d<len(ref):
            for c in kids.get(node,()):
                if tok[c]==ref[d]:walk(c,path+[c])
    walk(-1,[]);return best

def round_ms(n,d,k,b,carry,pool,c,us=10):
    """Same per-round decode model as the Oct 13 audit (tools/summarize_eagle3_search.price)."""
    byte_count=2*b*131072+(n+b)*3*4096*2+(d*k+carry)*4096*2+(1+d*k)*32000*2+n*128256*2
    return (interpolate(n,c['target'])+d*interpolate(k,c['frontier'])+(interpolate(carry,c['carry']) if carry else 0)
            +byte_count/32e6+(pool+n)*us/1000)

def analyse(r,K,D,N):
    tok,lp,par,ref=r['pool_tokens'],r['pool_logp'],r['pool_parent'],r['reference_next']
    P=len(lp);sel=r['selected'];S=set(sel)
    depth=lambda j:1 if j<K else 2+(j-K)//(K*K)
    assert P==K+D*K*K and len(sel)==N-1
    poolkids=defaultdict(list)
    for j in range(P):poolkids[par[j]].append(j)
    for ch in poolkids.values():
        assert len(ch)==K and len({tok[c] for c in ch})==K
        assert all(lp[x]>=lp[y] for x,y in zip(ch,ch[1:]))  # siblings are stored in drafter rank order
    eff,kids=build_tree(sel,par)
    acc=longest_match(kids,tok,ref);L=len(acc);path=[-1]+acc;onpath=set(path)
    expanded={-1}|{j for f in r['frontiers'] for j in f}
    out={'L':L,'accepted_path':acc,'orphans':sum(par[j]>=0 and par[j] not in S for j in sel),
         'grafted_accepts':sum(par[j]!=path[i] for i,j in enumerate(acc))}
    # Q1: per-depth funnel and sibling rank of each accepted node (0 = drafter's top-1).
    levels=[]
    for d in range(1,min(L+1,D+1)+1):
        if d>=len(ref):break
        parent=path[d-1];ch=poolkids[parent] if parent in expanded else []
        toks=[tok[c] for c in ch]
        levels.append({'depth':d,'expanded':bool(ch),'top1':bool(ch) and toks[0]==ref[d],'in_topk':ref[d] in toks,
                       'accepted':d<=L,'rank':acc[d-1]%K if d<=L else None})
    out['levels']=levels
    out['ranks']=[j%K for j in acc]
    out['spine']=next((i for i,j in enumerate(acc) if j%K),L)
    # Q2: fate of every verified node and every frontier row.
    fate=Counter()
    for j in sel:
        if j in onpath:fate['accepted']+=1;continue
        if eff[j] in onpath:
            dj=path.index(eff[j])+1
            fate['beyond_reference' if dj>=len(ref) else 'sibling_of_accepted' if dj<=L else 'at_stop_position']+=1
        else:fate['under_rejected_parent']+=1
    assert fate['accepted']==L and sum(fate.values())==N-1
    out['fate']=fate
    rows=Counter()
    for f in r['frontiers']:
        for row in f:
            ch=poolkids[row]
            rows['produced_accepted_child' if any(c in onpath for c in ch) else 'outside_tree' if row not in S
                 else 'children_verified_none_accepted' if any(c in S for c in ch) else 'in_tree_zero_yield']+=1
    out['rows']=rows
    out['calls_productive']=sum(L>=i+2 for i in range(D))
    out['calls_zero_feed']=sum(not any(depth(j)==i+2 for j in S) for i in range(D))
    # Stop reason: why the accepted path ended where it did.
    missing=None
    if L==D+1:stop='full_depth'
    elif L+1>=len(ref):stop='reference_end'
    elif path[L] not in expanded:stop='beam_cut'
    else:
        hit=[c for c in poolkids[path[L]] if tok[c]==ref[L+1]]
        stop='budget_cut' if hit else 'drafter_miss'
        if hit:missing=hit[0];assert missing not in S
    out['stop']=stop
    # Q3: margins in BF16 ULPs. Cumulative scores are BF16 sums, so equal ordinals are exact ties.
    order=sorted(range(P),key=lambda j:(-lp[j],j));pos={j:i for i,j in enumerate(order)}
    cut=bf16(min(lp[j] for j in S));best_out=bf16(max(lp[j] for j in range(P) if j not in S))
    out['cutoff_logp'],out['cutoff_tie']=bf16_value(cut),cut==best_out
    out['leaf_margin_ulp']=bf16(lp[acc[-1]])-best_out if L else None
    out['leaf_margin_nats']=lp[acc[-1]]-bf16_value(best_out) if L else None
    ranked=sorted(sel,key=lambda j:(-lp[j],j))
    out['leaf_nodes_below']=len(sel)-1-ranked.index(acc[-1]) if L else None
    out['budget_gap_ulp']=cut-bf16(lp[missing]) if missing is not None else None
    out['needed_nodes']=pos[missing]+2 if missing is not None else None  # N incl. root that admits the next token
    def beam_margin(node):
        d=depth(node);block=range(K+(d-2)*K*K,K+(d-1)*K*K);front=set(r['frontiers'][d-1])
        return bf16(lp[node])-bf16(max(lp[j] for j in block if j not in front))
    out['beam_gap_ulp']=(bf16(min(lp[j] for j in r['frontiers'][L-1]))-bf16(lp[path[L]])) if stop=='beam_cut' else None
    path_beam=[beam_margin(j) for j in acc[:-1] if 2<=depth(j)<=D]
    out['path_beam_margin_ulp']=min(path_beam) if path_beam else None
    decisions=[x for x in [out['leaf_margin_ulp'],out['budget_gap_ulp'],out['beam_gap_ulp'],out['path_beam_margin_ulp']] if x is not None]
    out['fragile']=bool(decisions) and min(decisions)<=NEAR
    for x in [lp[j] for j in sel]+[bf16_value(best_out)]:assert abs(bf16_value(bf16(x))-x)<=6e-6,x
    # Q4: re-select the top N'-1 of the same pool. Rank the replayed selection by (score, index),
    # so N'=N reproduces it exactly and every smaller budget is nested inside it.
    out['whatif']={}
    for n in range(12,N+1,4):
        e,k=build_tree(ranked[:n-1],par);out['whatif'][n]=len(longest_match(k,tok,ref))
    assert out['whatif'][N]==L
    return out

comp=read(CROOT/'comparison.json');saved={c['config']['name']:c['all'] for c in comp['stages']['quant_final']['candidates']}
COST=load_costs(CROOT,'sphinx_mixed')
for path in COST['sources']:
    path=Path(path)
    if path not in SOURCE:SOURCE.append(path)
ROUNDS={};POOLS={}
for cfg in CONFIGS:
    trace=read(TRACE/f'{cfg}.json');summary=read(REPLAY/f'quant_final_{cfg}'/'summary.json')
    K,D,N=trace['config']['width'],trace['config']['depth'],trace['config']['nodes']
    rs=[];recorded_tokens=recorded_ms=0
    for rec in trace['records']:
        q=rec['question_id'];rep=read(REPLAY/f'quant_final_{cfg}'/f'q{q}.json')
        assert rep['config']==trace['config'] and not rep['free_run'] and len(rep['rounds_detail'])==len(rec['steps'])
        offset=0
        for i,(r,step) in enumerate(zip(rep['rounds_detail'],rec['steps'])):
            assert r['prefix']==step['prefix']==rec['prompt_tokens']+offset and r['recorded_appended']==step['appended']
            assert r['reference_next']==rec['tokens'][offset:offset+D+2] and step['bound_checks']==0
            assert r['accepted']==[] or len(r['accepted'])==r['appended']-1
            x=analyse(r,K,D,N)
            assert x['L']==r['appended']-1 and x['accepted_path']==r['accepted'],(cfg,q,i)
            carry=0 if step['initial_carry'] else step['carry_width']
            recorded_tokens+=step['appended'];recorded_ms+=round_ms(N,D,K,step['appended'],carry,step['candidate_pool'],COST)
            x.update(config=cfg,question_id=q,category=rec['category'],split='tuning' if q in TRAIN else 'heldout',
                     round=r['round'],prefix=r['prefix'],final=i==len(rec['steps'])-1,recorded_L=step['appended']-1,
                     exact=r['appended']==step['appended'],K=K,D=D,N=N,carry=carry,pool=step['candidate_pool'],
                     ms={n:round_ms(n,D,K,L+1,carry,step['candidate_pool'],COST) for n,L in x['whatif'].items()})
            rs.append(x);POOLS[(cfg,q,r['prefix'])]=r;offset+=step['appended']
        assert offset==len(rec['tokens'])
    assert sum(x['L']+1 for x in rs)==summary['totals']['appended'] and sum(x['exact'] for x in rs)==summary['totals']['appended_match']
    assert abs(1000*recorded_tokens/recorded_ms-saved[cfg]['tokens_per_second'])<1e-9
    ROUNDS[cfg]=rs
    CHECKS.append(f'{cfg}: {len(rs)} replay rounds align with recorded prefixes/reference tokens; recomputed accepted paths '
                  f'(official searchsorted parents) equal the replay for every round; N\'=N re-selection reproduces every round; '
                  f'pricing recorded rounds reproduces the saved {saved[cfg]["tokens_per_second"]:.4f} tok/s')
CHECKS.append('Every sibling group holds K distinct tokens stored in descending drafter log-prob; every stored score round-trips to one BF16 value')

# Same D/K pools at the same prefix must be identical across tree budgets (selection is the only N-dependent step).
shared=[k for k in POOLS if k[0]=='N24_D5_K6' and ('N28_D5_K6',)+k[1:] in POOLS]
assert all(POOLS[k]['pool_logp']==POOLS[('N28_D5_K6',)+k[1:]]['pool_logp'] and POOLS[k]['pool_tokens']==POOLS[('N28_D5_K6',)+k[1:]]['pool_tokens'] for k in shared)
CHECKS.append(f'{len(shared)} prefixes shared by the 24- and 28-position replays have identical candidate pools')
by24={(x['question_id'],x['prefix']):x for x in ROUNDS['N24_D5_K6']}
crossrows=[(by24[(x['question_id'],x['prefix'])],x) for x in ROUNDS['N28_D5_K6'] if (x['question_id'],x['prefix']) in by24]
cross={'shared_prefixes':len(crossrows),'same_accepted_length':sum(a['L']==b['whatif'][24] for a,b in crossrows),
       'n24_actual_mean':np.mean([a['L'] for a,b in crossrows]),'n28_reselected_24_mean':np.mean([b['whatif'][24] for a,b in crossrows]),
       'n24_all_rounds_mean':np.mean([x['L'] for x in ROUNDS['N24_D5_K6']]),
       'n28_all_rounds_reselected_24_mean':np.mean([x['whatif'][24] for x in ROUNDS['N28_D5_K6']])}

def aggregate(rs):
    n=len(rs);acc=sum(x['L'] for x in rs);K,D,N=rs[0]['K'],rs[0]['D'],rs[0]['N']
    out={'rounds':n,'accepted':acc,'mean_accepted':acc/n,'exact_rounds':sum(x['exact'] for x in rs)}
    ranks=Counter(k for x in rs for k in x['ranks'])
    out['top1_token_share']=ranks[0]/acc if acc else None
    out['spine_tokens']=sum(x['spine'] for x in rs);out['off_spine_tokens']=acc-out['spine_tokens']
    out['off_spine_share']=out['off_spine_tokens']/acc if acc else None
    out['own_rank_not_top1_share']=1-out['top1_token_share'] if acc else None
    out['rounds_first_token_not_top1']=sum(x['L']>0 and x['ranks'][0]>0 for x in rs)
    for f in FATES:out['nodes_'+f]=sum(x['fate'][f] for x in rs)
    out['verified_nodes']=n*(N-1);out['unused_nodes']=out['verified_nodes']-acc
    for f in ROWFATES:out['rows_'+f]=sum(x['rows'][f] for x in rs)
    out['frontier_rows']=n*D*K;out['frontier_calls']=n*D
    out['calls_productive']=sum(x['calls_productive'] for x in rs);out['calls_zero_feed']=sum(x['calls_zero_feed'] for x in rs)
    for s in STOPS:out['stop_'+s]=sum(x['stop']==s for x in rs)
    m=[x['leaf_margin_ulp'] for x in rs if x['leaf_margin_ulp'] is not None]
    out['rounds_with_leaf']=len(m)
    for t in [0,1,2]:out[f'leaf_margin_le{t}']=sum(v<=t for v in m)
    out['leaf_margin_median_ulp']=float(np.median(m)) if m else None
    out['leaf_margin_median_nats']=float(np.median([x['leaf_margin_nats'] for x in rs if x['leaf_margin_nats'] is not None])) if m else None
    out['cutoff_logp_median']=float(np.median([x['cutoff_logp'] for x in rs]))
    out['cutoff_ties']=sum(x['cutoff_tie'] for x in rs);out['orphans']=sum(x['orphans'] for x in rs)
    out['grafted_accepts']=sum(x['grafted_accepts'] for x in rs)
    g=[x['budget_gap_ulp'] for x in rs if x['budget_gap_ulp'] is not None]
    out['budget_cut_le2']=sum(v<=NEAR for v in g)
    out['fragile_rounds']=sum(x['fragile'] for x in rs)
    out['fragile_inexact']=sum(x['fragile'] and not x['exact'] for x in rs)
    out['robust_inexact']=sum(not x['fragile'] and not x['exact'] for x in rs)
    out['whatif']={}
    for nn in rs[0]['whatif']:
        tok=sum(x['whatif'][nn]+1 for x in rs);ms=sum(x['ms'][nn] for x in rs)
        out['whatif'][nn]={'mean_accepted':(tok-n)/n,'tokens':tok,'ms':ms,'tokens_per_second':1000*tok/ms,
                           'exact_rounds_mean_accepted':np.mean([x['whatif'][nn] for x in rs if x['exact']])}
    return out

def depth_rows(cfg,cat,rs):
    out=[]
    for d in range(1,rs[0]['D']+2):
        lv=[l for x in rs for l in x['levels'] if l['depth']==d];ex=[l for l in lv if l['expanded']]
        ranks=Counter(l['rank'] for l in lv if l['accepted'])
        out.append({'config':cfg,'category':cat,'depth':d,'rounds_reaching_parent':len(lv),'parent_expanded':len(ex),
            'top1_correct':sum(l['top1'] for l in ex),'reference_in_topk':sum(l['in_topk'] for l in ex),
            'accepted':sum(l['accepted'] for l in lv),**{f'accepted_rank{k+1}':ranks[k] for k in range(rs[0]['K'])}})
    return out

def bootstrap(rs,n,N,reps=4000,seed=20261014):
    """Paired question-level bootstrap of the per-round tok/s estimate at N' versus N'=N."""
    qs=sorted({x['question_id'] for x in rs});agg={q:[0,0,0,0] for q in qs}
    for x in rs:
        v=agg[x['question_id']];v[0]+=x['whatif'][n]+1;v[1]+=x['ms'][n];v[2]+=x['whatif'][N]+1;v[3]+=x['ms'][N]
    rng=random.Random(seed);vals=[]
    for _ in range(reps):
        s=[agg[rng.choice(qs)] for _ in qs];t=[sum(c) for c in zip(*s)]
        vals.append(100*((t[0]/t[1])/(t[2]/t[3])-1))
    return [float(np.percentile(vals,2.5)),float(np.percentile(vals,97.5))]

SUMMARY={};catrows=[];deptharr=[];whatifrows=[]
for cfg in CONFIGS:
    rs=ROUNDS[cfg];N=rs[0]['N'];SUMMARY[cfg]={'all':aggregate(rs)}
    for split in ['tuning','heldout']:SUMMARY[cfg][split]=aggregate([x for x in rs if x['split']==split])
    SUMMARY[cfg]['nonfinal']=aggregate([x for x in rs if not x['final']])
    SUMMARY[cfg]['category']={c:aggregate([x for x in rs if x['category']==c]) for c in CATS}
    deptharr+=depth_rows(cfg,'all',rs)
    for c in CATS:deptharr+=depth_rows(cfg,c,[x for x in rs if x['category']==c])
    for cat,s in [('all',SUMMARY[cfg]['all'])]+list(SUMMARY[cfg]['category'].items()):
        catrows.append({'config':cfg,'category':cat,**{k:v for k,v in s.items() if not isinstance(v,dict)}})
        base=s['whatif'][N]
        for n,w in s['whatif'].items():
            row={'config':cfg,'category':cat,'n_prime':n,'rounds':s['rounds'],**w,
                 'delta_accepted_vs_N':w['mean_accepted']-base['mean_accepted'],
                 'delta_tps_pct_vs_N':100*(w['tokens_per_second']/base['tokens_per_second']-1)}
            if cat=='all':row['delta_tps_pct_ci95']=bootstrap(rs,n,N) if n!=N else [0.0,0.0]
            whatifrows.append(row)
    SUMMARY[cfg]['depth']=[r for r in deptharr if r['config']==cfg and r['category']=='all']
CHECKS.append('Per-round what-if cost uses the Oct 13 decode model; target costs between compiler anchors are linearly interpolated')

# Worked example cited in the report: q111 round 7 of the selected tree.
ex=next(x for x in ROUNDS['N24_D5_K6'] if x['question_id']==111 and x['round']==7)
exr=POOLS[('N24_D5_K6',111,ex['prefix'])]
example={'question_id':111,'round':7,'accepted':ex['L'],'ranks':[k+1 for k in ex['ranks']],
         'first_node_prob':float(np.exp(exr['pool_logp'][ex['accepted_path'][0]])),
         'top1_prob':float(np.exp(exr['pool_logp'][0])),'leaf_margin_ulp':ex['leaf_margin_ulp']}

# ---------- Figures ----------
names=CONFIGS;short={'N60_D5_K10':'60/5/10','N24_D5_K6':'24/5/6','N28_D5_K6':'28/5/6'}
RANKCOL=['#183044','#3f6f96','#86aac6','#c9dae6']  # one hue, dark = drafter's top choice

fig,axes=plt.subplots(1,3,figsize=(16,5.4))
x=np.arange(1,7)
for cfg in names:
    dr=SUMMARY[cfg]['depth']
    axes[0].plot(x,[100*r['top1_correct']/r['parent_expanded'] for r in dr],'o-',color=COLOR[cfg],label=LABEL[cfg]+' — top-1')
    axes[0].plot(x,[100*r['reference_in_topk']/r['parent_expanded'] for r in dr],'s--',color=COLOR[cfg],alpha=.75,mfc='white',label=LABEL[cfg]+' — any of top-K')
axes[0].set_xticks(x);axes[0].set_ylim(0,100);axes[0].set_xlabel('Draft depth');axes[0].set_ylabel('% of reached positions with an expanded parent')
axes[0].set_title('Was the reference token ranked?',loc='left');axes[0].legend(fontsize=7.5,loc='lower left');axes[0].grid(axis='y',alpha=.17)
dr=SUMMARY['N24_D5_K6']['depth'];n=SUMMARY['N24_D5_K6']['all']['rounds'];bottom=np.zeros(6)
for k,lab in enumerate(['rank 1 (top-1)','rank 2','rank 3','rank 4–6']):
    vals=np.array([100*(r[f'accepted_rank{k+1}'] if k<3 else sum(r[f'accepted_rank{j}'] for j in range(4,7)))/n for r in dr])
    axes[1].bar(x,vals,bottom=bottom,color=RANKCOL[k],label=lab,width=.72,edgecolor='white',linewidth=1.5);bottom+=vals
for xx,v in zip(x,bottom):axes[1].text(xx,v+1,f'{v:.0f}%',ha='center',fontsize=9)
axes[1].set_xticks(x);axes[1].set_xlabel('Draft depth');axes[1].set_ylabel('% of rounds accepting a token at this depth')
axes[1].set_title('24/5/6: rank of each accepted node',loc='left');axes[1].legend(fontsize=8);axes[1].set_ylim(0,100)
segs=[('spine','Top-1 node on an all-top-1 path'),('top1_offspine','Top-1 node under a non-top-1 ancestor'),('not_top1','Non-top-1 node')]
xx=np.arange(3);bottom=np.zeros(3)
for k,(key,lab) in enumerate(segs):
    vals=[]
    for cfg in names:
        s=SUMMARY[cfg]['all'];own=s['accepted']-round(s['top1_token_share']*s['accepted'])
        v={'spine':s['spine_tokens'],'not_top1':own,'top1_offspine':s['off_spine_tokens']-own}[key];vals.append(100*v/s['accepted'])
    axes[2].bar(xx,vals,bottom=bottom,color=RANKCOL[[0,1,2][k]],label=lab,width=.6,edgecolor='white',linewidth=1.5)
    for i,v in enumerate(vals):axes[2].text(i,bottom[i]+v/2,f'{v:.0f}%',ha='center',va='center',fontsize=9,color='white' if k<2 else '#183044')
    bottom+=vals
axes[2].set_xticks(xx,[short[c] for c in names]);axes[2].set_ylabel('% of accepted draft tokens');axes[2].set_ylim(0,100)
axes[2].set_title('Tokens that needed a side branch',loc='left');axes[2].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.1))
fig.suptitle('Most accepted tokens are the drafter’s top-1, but over a third sit on a side branch',fontsize=16,fontweight='bold')
fig.text(.01,-.07,'Rank = position among the K children of the same parent, by drafter log-prob. “Reached” = the accepted path matched through depth d−1. CPU replay; aggregates only.',fontsize=10)
fig.tight_layout();save(fig,'01_rank_attribution')

FATECOL={'accepted':'#183044','sibling_of_accepted':'#d17732','at_stop_position':'#229982','under_rejected_parent':'#8b5ea3','beyond_reference':'#a8b7c7'}
FATELAB={'accepted':'Accepted (emitted)','sibling_of_accepted':'Sibling of an accepted node','at_stop_position':'At the stopping position (all wrong)',
         'under_rejected_parent':'Under an already-rejected parent','beyond_reference':'Past end of reference'}
ROWLAB={'produced_accepted_child':'Produced an accepted child','children_verified_none_accepted':'Children verified, none accepted',
        'in_tree_zero_yield':'In tree, no child verified','outside_tree':'Row never entered the tree'}
ROWCOL=dict(zip(ROWFATES,['#183044','#d17732','#229982','#8b5ea3']))
STOPLAB={'full_depth':'Matched to maximum depth','budget_cut':'Next token drafted, cut by N','beam_cut':'Leaf not in beam (never expanded)',
         'drafter_miss':'Next token not in leaf’s top-K','reference_end':'Reference ended (EOS/cap)'}
STOPCOL=dict(zip(STOPS,['#183044','#d17732','#8b5ea3','#229982','#a8b7c7']))
fig,axes=plt.subplots(1,3,figsize=(17,5.6));xx=np.arange(3)
for ax,keys,lab,col,prefix,unit in [(axes[0],FATES,FATELAB,FATECOL,'nodes_','Verified draft nodes / round'),
                                    (axes[1],ROWFATES,ROWLAB,ROWCOL,'rows_','Neural frontier rows / round'),
                                    (axes[2],STOPS,STOPLAB,STOPCOL,'stop_','% of rounds')]:
    bottom=np.zeros(3)
    for key in keys:
        vals=np.array([SUMMARY[c]['all'][prefix+key]/SUMMARY[c]['all']['rounds']*(100 if prefix=='stop_' else 1) for c in names])
        ax.bar(xx,vals,bottom=bottom,color=col[key],label=lab[key],width=.6,edgecolor='white',linewidth=1.5)
        for i,v in enumerate(vals):
            if v>(4 if prefix!='stop_' else 6) or (prefix=='nodes_' and key=='accepted'):
                ax.text(i,bottom[i]+v/2,f'{v:.1f}' if prefix!='stop_' else f'{v:.0f}%',ha='center',va='center',fontsize=8.5,
                        color='white' if key in ('accepted','produced_accepted_child','full_depth','under_rejected_parent','outside_tree','beam_cut') else '#183044')
        bottom+=vals
    ax.set_xticks(xx,[short[c] for c in names]);ax.set_ylabel(unit);ax.legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.08))
axes[0].set_title('Fate of verified draft nodes',loc='left');axes[1].set_title('Fate of drafter frontier rows',loc='left');axes[2].set_title('Why the accepted path stopped',loc='left')
fig.suptitle('Most verification waste is under parents that were already wrong',fontsize=16,fontweight='bold')
fig.tight_layout();save(fig,'02_waste_and_stop_reasons')

fig,axes=plt.subplots(1,3,figsize=(17,5.2))
width=.27;grid=np.arange(0,33)
for j,cfg in enumerate(names):
    m=[x['leaf_margin_ulp'] for x in ROUNDS[cfg] if x['leaf_margin_ulp'] is not None]
    axes[0].step(grid,[100*sum(v<=g for v in m)/len(m) for g in grid],where='post',color=COLOR[cfg],lw=2,label=LABEL[cfg])
axes[0].axvspan(-.5,NEAR+.5,color='#a8b7c7',alpha=.25,lw=0);axes[0].text(NEAR+.8,15.5,f'≤{NEAR} ULPs',fontsize=8.5,color='#526675')
axes[0].set_xlim(-.5,32);axes[0].set_ylim(0,17);axes[0].grid(alpha=.17)
axes[0].set_xlabel('Accepted leaf above best excluded candidate (BF16 ULPs)')
axes[0].set_ylabel('% of accepting rounds at or below this margin');axes[0].legend(fontsize=8,loc='upper left');axes[0].set_title('How close the accepted leaf came to being dropped',loc='left')
for cfg in names:
    rs=ROUNDS[cfg];N=rs[0]['N'];need=sorted(x['needed_nodes']-N for x in rs if x['needed_nodes'] is not None)
    grid=np.arange(0,41);axes[1].step(grid,[100*sum(v<=g for v in need)/len(rs) for g in grid],where='post',color=COLOR[cfg],lw=2,label=LABEL[cfg])
axes[1].set_xlabel('Extra verified positions beyond N');axes[1].set_ylabel('% of all rounds that would gain ≥1 token');axes[1].set_xlim(0,40)
axes[1].set_title('Extra nodes that would add one more token',loc='left');axes[1].legend(fontsize=8);axes[1].grid(alpha=.17)
for j,cfg in enumerate(names):
    s=SUMMARY[cfg]['all'];fr=s['fragile_rounds'];ro=s['rounds']-fr
    vals=[100*s['fragile_inexact']/fr,100*s['robust_inexact']/ro]
    axes[2].bar(np.arange(2)+(j-1)*width,vals,width*.92,color=COLOR[cfg],label=LABEL[cfg])
    for i,(v,k,m) in enumerate(zip(vals,[s['fragile_inexact'],s['robust_inexact']],[fr,ro])):axes[2].text(i+(j-1)*width,v+.6,f'{v:.0f}%\n{k}/{m}',ha='center',fontsize=8)
axes[2].set_xticks(np.arange(2),[f'Some decision within ≤{NEAR} ULPs','All decisions >2 ULPs apart'])
axes[2].set_ylabel('% of rounds whose CPU replay ≠ recorded length');axes[2].legend(fontsize=8);axes[2].set_title('Fragile rounds mismatch far more often',loc='left');axes[2].set_ylim(0,88)
fig.suptitle('BF16 score resolution decides a visible share of tree boundaries',fontsize=16,fontweight='bold')
fig.text(.01,-.03,'Scores are cumulative BF16 log-probs; below −4 nats one ULP is 1/32 nat. Decisions = accepted leaf vs best excluded, missing next token vs cutoff, and beam membership on the path.',fontsize=10)
fig.tight_layout();save(fig,'03_bf16_margins')

fig,axes=plt.subplots(1,2,figsize=(14,5.4))
for cfg in names:
    w=SUMMARY[cfg]['all']['whatif'];ns=sorted(w)
    axes[0].plot(ns,[w[n]['mean_accepted'] for n in ns],'o-',color=COLOR[cfg],label=LABEL[cfg])
    axes[1].plot(ns,[w[n]['tokens_per_second'] for n in ns],'o-',color=COLOR[cfg],label=LABEL[cfg]+' (re-selected)')
    axes[1].plot([ns[-1]],[saved[cfg]['tokens_per_second']],'*',ms=14,color=COLOR[cfg],mec='#183044',mew=.8)
axes[1].plot([],[],'*',ms=12,color='#a8b7c7',mec='#183044',mew=.8,label='Oct 13 recorded result (all boundaries)')
axes[0].set_xlabel('Verified positions N′ (includes root)');axes[0].set_ylabel('Mean accepted draft tokens / round');axes[0].legend(fontsize=8);axes[0].grid(alpha=.17)
axes[0].set_title('Acceptance from the same pools at smaller budgets',loc='left')
axes[1].set_xlabel('Verified positions N′ (includes root)');axes[1].set_ylabel('Modeled tokens / second (per-round estimate)');axes[1].legend(fontsize=8);axes[1].grid(alpha=.17)
axes[1].set_title('Modeled throughput, holding each round’s prefix fixed',loc='left')
fig.suptitle('Acceptance falls steadily below 24 positions; the modeled optimum is 24–32',fontsize=16,fontweight='bold')
fig.text(.01,-.06,'Per-round estimate: each recorded round is re-scored at N′ with its own prefix; later boundary shifts are ignored. Target costs between compiler anchors (1, 8, 16, 20, 24, 28, 32, 60) are interpolated.\nCurve levels inherit each replay’s total-acceptance error (24: −0.05%, 28: +1.0%, 60: −0.5% vs recorded); compare N′ within a curve, not between curves.',fontsize=10)
fig.tight_layout();save(fig,'04_budget_whatif')

fig,axes=plt.subplots(2,3,figsize=(15,8.4),sharex=True)
for ax,cat in zip(axes.flat,CATS):
    for cfg in names:
        w=SUMMARY[cfg]['category'][cat]['whatif'];ns=sorted(w)
        ax.plot(ns,[w[n]['mean_accepted'] for n in ns],'o-',ms=4,color=COLOR[cfg],label=LABEL[cfg])
    ax.set_title(f"{cat} ({SUMMARY['N24_D5_K6']['category'][cat]['rounds']} rounds at 24/5/6)",loc='left');ax.grid(alpha=.17)
for ax in axes[:,0]:ax.set_ylabel('Mean accepted drafts / round')
for ax in axes[1]:ax.set_xlabel('Verified positions N′')
axes[0,0].legend(fontsize=8)
fig.suptitle('Budget sensitivity by prompt category (two questions each; y-axes differ)',fontsize=16,fontweight='bold')
fig.tight_layout();save(fig,'05_category_budget_whatif')

# ---------- Data ----------
roundcsv=[]
for cfg in CONFIGS:
    for x in ROUNDS[cfg]:
        roundcsv.append({k:x[k] for k in ['config','question_id','category','split','round','prefix','final','exact','L','recorded_L',
            'stop','spine','orphans','grafted_accepts','cutoff_logp','cutoff_tie','leaf_margin_ulp','leaf_margin_nats','leaf_nodes_below','budget_gap_ulp',
            'needed_nodes','beam_gap_ulp','path_beam_margin_ulp','fragile','calls_productive','calls_zero_feed']}
            |{'ranks':[k+1 for k in x['ranks']],**{'nodes_'+f:x['fate'][f] for f in FATES},**{'rows_'+f:x['rows'][f] for f in ROWFATES},
              **{f'whatif_L_N{n}':v for n,v in x['whatif'].items()}})
csvout('rounds.csv',roundcsv)
csvout('depth_rank.csv',deptharr)
csvout('category_summary.csv',catrows)
csvout('budget_whatif.csv',whatifrows)
result={'configs':{c:{k:v for k,v in SUMMARY[c].items()} for c in CONFIGS},'saved_oct13':{c:saved[c] for c in CONFIGS},
        'cross_check_n28_reselected_at_24':cross,'example_q111_round7':example,'near_ulps':NEAR}
(OUT/'data/summary.json').write_text(json.dumps(result,indent=2,default=float)+'\n')
for file in ['tools/eagle3_tree_replay.py','tools/eagle3_search.py','tools/summarize_eagle3_search.py','tools/standard_sd_search.py',
             'scratch/eagle3_search_20260907/EAGLE/eagle/model/cnets.py']:
    if ROOT/file not in SOURCE:SOURCE.append(ROOT/file)
manifest={'source_files':[{'path':str(p.relative_to(ROOT)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in SOURCE],
    'checks':CHECKS,'new_model_inference':False,
    'limits':['Oracle acceptance against a saved sequential quantized-target stream; not actual tree verification.',
              'CPU BF16 replay of an A100 run: 87.5% of rounds reproduce the recorded accepted length; node scores are approximate.',
              'Quantized (NF4/INT6) drafter only.',
              'Budget what-ifs hold each recorded prefix fixed; boundary shifts are ignored.']}
(OUT/'data/manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Checks:',len(CHECKS));print('cross',cross);print('example',example)
for cfg in CONFIGS:
    s=SUMMARY[cfg]['all']
    print(cfg,{k:s[k] for k in ['rounds','mean_accepted','top1_token_share','off_spine_share','unused_nodes','cutoff_ties','orphans','grafted_accepts',
        'fragile_rounds','fragile_inexact','robust_inexact','calls_zero_feed','calls_productive']})
    print('  fates',{f:s['nodes_'+f] for f in FATES},'rows',{f:s['rows_'+f] for f in ROWFATES},'stops',{t:s['stop_'+t] for t in STOPS})
    print('  margins',{k:s[k] for k in ['rounds_with_leaf','leaf_margin_le0','leaf_margin_le1','leaf_margin_le2','leaf_margin_median_ulp','budget_cut_le2']})
    print('  whatif',{n:(round(w['mean_accepted'],3),round(w['tokens_per_second'],3)) for n,w in s['whatif'].items()})
