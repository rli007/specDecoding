import json,glob,torch,math
torch.set_num_threads(1)
from pathlib import Path
HERE=Path(__file__).resolve().parent
R=str(HERE.parents[1])+'/'
rows=[]
for p in sorted(glob.glob(R+'research/target_input_bits_20261201/runs_gpu/q*.json')):
    js=json.load(open(p)); q=js['question_id']; z=torch.load(R+f'run_logs/target_input_bits_20261201/lists/q{q}.pt',weights_only=True)
    for arm in ('T0',):
        r=js['arms'][arm]; tok=r['tokens']; ids=z[f'{arm}/D0']['ids'].tolist(); lp=z[f'{arm}/D0']['lp'].float().tolist()
        for d in (0,):
          for j in range(1+d,len(tok)):
            o=j-1-d
            L=ids[o][d]; P=dict(zip(L,lp[o][d])); t1,t2=r['top_two'][j]
            floor=lp[o][d][-1]
            rows.append(dict(q=q,same=r['bf16']['same_choice'][j]=='1',m=r['margins'][j],d1=L[0],t1=tok[j],t2=t2,
                 g=P.get(t2,floor)-P.get(tok[j],floor)))   # drafter preference for runner-up
n=len(rows); base=sum(x['same'] for x in rows)/n
print('decisions',n,'NF4=BF16',round(100*base,2))
D=[x for x in rows if not x['same']]
print('at departures: drafter=NF4 choice',sum(x['d1']==x['t1'] for x in D)/len(D),'drafter=runner-up',sum(x['d1']==x['t2'] for x in D)/len(D),'other',sum(x['d1'] not in(x['t1'],x['t2']) for x in D)/len(D))
S=[x for x in rows if x['same'] and x['m']<.5]; Dn=[x for x in D if x['m']<.5]
for nm,X in(('agree&<.5',S),('differ&<.5',Dn)): print(nm,len(X),'d=NF4',round(sum(x['d1']==x['t1'] for x in X)/len(X),3),'d=runner',round(sum(x['d1']==x['t2'] for x in X)/len(X),3))
print('rule A: swap to runner-up if drafter top-1 is the runner-up and margin<delta')
for dl in (.125,.25,.5,.75,1,1.5,2):
    X=[x for x in rows if x['m']<dl and x['d1']==x['t2']]; lose=sum(x['same'] for x in X); win=len(X)-lose
    print(dl,'swaps %.2f%%'%(100*len(X)/n),'sure loss',lose,'max win',win,'fidelity change upper bound %+.2f pts'%(100*(win-lose)/n))
print('rule B: swap when margin < a * drafter preference for runner-up')
for a in (.05,.1,.2,.3,.5,.75,1):
    X=[x for x in rows if x['g']>0 and x['m']<a*x['g']]; lose=sum(x['same'] for x in X); win=len(X)-lose
    print(a,'swaps %.2f%%'%(100*len(X)/n),'loss',lose,'max win',win,'upper bound %+.2f pts'%(100*(win-lose)/n))
rules=[]
for a in (.05,.1,.2,.3,.5,.75,1):
    X=[x for x in rows if x['g']>0 and x['m']<a*x['g']]; lose=sum(x['same'] for x in X)
    rules.append(100*(len(X)-2*lose)/n)
json.dump({'decisions':n,'targets_agree_pct':round(100*base,2),'drafter_is_quantized_choice_at_departures_pct':round(100*sum(x['d1']==x['t1'] for x in D)/len(D),2),
 'drafter_is_runner_up_at_departures_pct':round(100*sum(x['d1']==x['t2'] for x in D)/len(D),2),'best_fidelity_upper_bound_points':round(max(rules),2)},open(HERE/'summary.json','w'),indent=1)
